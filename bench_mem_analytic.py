#!/usr/bin/env python3
"""
bench_mem_analytic.py — 把"显存与批量"从"测不准的仪表"改成"算得准的账"。

为什么需要它（两次探针都失效的复盘）：
  · 第一次：torch.mps.current_allocated_memory() 在 forward 返回后采样 → 恒为 72.8MB。
    它量的是"此刻还活着的 tensor"，而激活早已释放。
  · 第二次：改成 forward hook 里采 torch.mps.driver_allocated_memory() →
    bs=1/8/64 全是 1034.8MB，bs=32 是 1042.8MB。它量的是"驱动内存池的高水位"，
    池子里有约 1GB 与我们的数据无关的常驻（Metal 运行时 + MPS backend 预留），
    真实激活在池子的富余量里，看不见。只有在训练且 bs=64 时（2346MB）才捅破池子。
  · 结论：MPS 没有 torch.cuda.max_memory_allocated() 的等价物。
    继续"测"只会得到假斜率。改成"算"。

本脚本做两件事，不依赖任何平台计数器：
  1) 解析法：用 saved_tensors_hooks 精确拦下"反传需要的每张激活"，
     按 storage 去重后求和 = 单图激活字节（这是唯一的真相，不是采样估计）。
     于是 mem(bs) ≈ 参数 + bs × 单图激活 + 常数，8/16/24/40GB 的上限 bs 可直接解出。
  2) 交叉验证：--rss-bs N 在**独立进程**里测 ru_maxrss 峰值，
     与解析预测对比。ru_maxrss 是真正的历史最高水位（不会回落），
     所以必须一个 bs 一个进程，不能让前一个配置污染后一个。

用法：
  # 解析：单图激活 + 各卡上限表（秒级，CPU 即可）
  ./.venv/bin/python bench_mem_analytic.py --bs 1,8,16,32,64

  # 交叉验证：每个 bs 单独起进程
  for b in 1 8 32 64; do ./.venv/bin/python bench_mem_analytic.py --rss-bs $b; done
"""

import argparse
import json
import resource
import sys
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms
from torchvision.models import mobilenet_v3_small

IMG_H, IMG_W = 384, 224
TF = transforms.Compose([
    transforms.Resize((IMG_H, IMG_W)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def peak_rss_bytes() -> int:
    """进程历史最高 RSS。macOS 返回字节，Linux 返回 KB —— 单位不同，必须分开。"""
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(r) if sys.platform == "darwin" else int(r) * 1024


def load_images(data: Path, n: int) -> list[Path]:
    man = data / "manifest.tsv"
    if not man.exists():
        raise SystemExit(f"缺 {man}")
    files = []
    for line in man.read_text(encoding="utf-8").splitlines()[1:]:
        p = data / "images" / line.split("\t")[0]
        if p.exists():
            files.append(p)
        if len(files) >= n:
            break
    if not files:
        raise SystemExit("一张图都没找到")
    return files


def measure_single_image_activation(model, x: torch.Tensor) -> dict:
    """单图（bs=1）反传到底要留住多少激活字节。pack 会被每个被保存的张量调用一次。"""
    total = {"bytes": 0, "count": 0}
    seen = set()

    def pack(t):
        # 同一块 storage 可能被多层重复保存，按 (指针, 形状, 元素大小) 去重，避免重复计数
        key = (t.data_ptr(), t.shape, t.element_size())
        if key not in seen:
            seen.add(key)
            total["bytes"] += t.numel() * t.element_size()
            total["count"] += 1
        return t

    crit = nn.CrossEntropyLoss()
    y = torch.zeros(x.shape[0], dtype=torch.long)
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        loss = crit(model(x), y)
    loss.backward()
    model.zero_grad(set_to_none=True)
    return total


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--bs", default="1,8,16,32,64")
    ap.add_argument("--rss-bs", type=int, default=None,
                    help="测这一个 bs 的进程峰值 RSS（须独立进程，ru_maxrss 不会回落）")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    files = load_images(Path(args.data), args.n)

    model = mobilenet_v3_small(weights=None)
    model.train()

    # ---- 模式二：单 bs 的峰值 RSS 实测（独立进程，作为交叉验证）----
    if args.rss_bs is not None:
        base = peak_rss_bytes()
        tensors = torch.stack([TF(Image.open(f).convert("RGB"))
                               for f in files[:args.rss_bs]])
        data_mb = tensors.numel() * 4 / 1048576
        crit = nn.CrossEntropyLoss()
        for _ in range(2):                      # 预热一次，避免一次性初始化算进来
            loss = crit(model(tensors), torch.zeros(args.rss_bs, dtype=torch.long))
            loss.backward()
            model.zero_grad(set_to_none=True)
        peak = peak_rss_bytes()
        print(f"bs={args.rss_bs:<4} 峰值RSS增量={(peak - base) / 1048576:8.1f} MB  "
              f"（含输入 {data_mb:.1f} MB，减去它才是激活+参数）")
        return

    # ---- 模式一：解析法 ----
    x1 = torch.stack([TF(Image.open(f).convert("RGB")) for f in files[:1]])
    r = measure_single_image_activation(model, x1)
    act_mb = r["bytes"] / 1048576
    n_param = sum(p.numel() for p in model.parameters())
    param_mb = n_param * 4 / 1048576
    in_mb = x1.numel() * 4 / 1048576

    print(f"模型参数 {n_param:,} 个 = {param_mb:.1f} MB(fp32)")
    print(f"单图输入 {in_mb:.1f} MB（3×{IMG_H}×{IMG_W}）")
    print(f"单图反传需保存的激活：{r['count']} 块，合计 {act_mb:.1f} MB  ← 解析值，非采样")
    print(f"\n训练一步的显存账：mem(bs) ≈ {param_mb:.1f} + {in_mb + act_mb:.1f} × bs  (MB)")

    rows = []
    for bs in [int(v) for v in args.bs.split(",")]:
        pred = param_mb + (in_mb + act_mb) * bs
        rows.append({"bs": bs, "pred_MB": round(pred, 1)})
        print(f"  bs={bs:<4} 预测 {pred:8.1f} MB")

    print("\n各卡的批量上限（只用本模型的账，不含碎片与 kernel workspace）：")
    per = in_mb + act_mb
    for cap in (8, 16, 24, 40, 80):
        room_gb = cap * 1024
        print(f"  {cap:>2}GB → 理论最大 bs ≈ {(room_gb - param_mb) / per:6.0f}"
              f"；留 30% 余量 ≈ {(room_gb * 0.7 - param_mb) / per:6.0f}")

    print("\n判据：拿 --rss-bs 的实测增量减去输入体积，若与上面的预测同量级"
          "（误差 20% 内），解析法才算过关。")

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(
            {"param_MB": round(param_mb, 1), "input_MB": round(in_mb, 1),
             "act_per_image_MB": round(act_mb, 1), "saved_blocks": r["count"],
             "rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"out={args.out}")


if __name__ == "__main__":
    main()
