#!/usr/bin/env python3
"""
bench_mem_probe.py — 探针校准：MPS 上到底哪个 API 能测到"峰值显存"。

背景：bench_batch.py 用 torch.mps.current_allocated_memory() 在 forward 返回后采样，
拿到的是 72.8MB 的常数（bs=1 与 bs=64 一模一样，推理与训练也一模一样）。
这说明它测的不是"这一批激活占了多少"，而是"此刻还活着多少 tensor"——
forward 结束后中间激活已被释放，只剩模型参数与 allocator 缓存，所以是常数。

本脚本不改模型、不训练，只做一件事：对同一个 bs 在三个时刻各采一次，
并注册 forward hook 在 forward **过程中** 逐模块采样取最大值。
四个数一对照，就能确定哪个才是峰值、斜率是多少。

用法：
  ./.venv/bin/python bench_mem_probe.py --device mps --bs 1,8,32,64 --n 64
  ./.venv/bin/python bench_mem_probe.py --device mps --bs 1,8,32,64 --n 64 --backward
"""

import argparse
import json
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

# MPS 有这几个读数，语义各不相同，不能混用：
#   current_allocated_memory : 当前活着的 tensor 字节数（峰值之后会掉下来）
#   driver_allocated_memory  : 驱动已向系统申请的字节数（含 allocator 缓存，不 empty_cache 不会退）
#   recommended_max_memory   : 系统建议上限（约为可用内存的 ~2/3）
# 只有 driver_allocated_memory 会"记住"峰值，因为它只在 empty_cache 时才退还。
def snap(device: str) -> dict:
    if device != "mps":
        return {}
    d = {}
    for name, fn in (
        ("current_allocated", "current_allocated_memory"),
        ("driver_allocated", "driver_allocated_memory"),
        ("recommended_max", "recommended_max_memory"),
    ):
        f = getattr(torch.mps, fn, None)
        d[name] = int(f()) if callable(f) else None
    return d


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


def probe(model, tensors, bs: int, device: str, backward: bool) -> dict:
    """对固定 bs：量 forward 过程中经 hook 采到的峰值，与三个时刻的快照。"""
    lossf = nn.CrossEntropyLoss()
    batch = tensors[:bs]

    box = {"hook_peak": 0}
    hooks = []

    def mk():
        def h(mod, inp, out):
            m = snap(device).get("driver_allocated")
            if m and m > box["hook_peak"]:
                box["hook_peak"] = m
        return h

    if device == "mps":
        for mod in model.modules():
            hooks.append(mod.register_forward_hook(mk()))

    if device == "mps" and hasattr(torch.mps, "empty_cache"):
        torch.mps.empty_cache()

    before = snap(device)
    if backward:
        out = model(batch)
        y = torch.zeros(batch.shape[0], dtype=torch.long, device=device)
        lossf(out, y).backward()
        model.zero_grad(set_to_none=True)
        del out
    else:
        with torch.no_grad():
            out = model(batch)
        del out
    after = snap(device)          # forward 已返回、激活已释放：这就是 bench_batch 采的那个时刻
    del batch

    for h in hooks:
        h.remove()

    peak = box["hook_peak"] or None
    return {
        "bs": bs,
        "hook_peak_MB": round(peak / 1048576, 1) if peak else None,
        "current_after_MB": round(after["current_allocated"] / 1048576, 1) if after else None,
        "driver_after_MB": round(after["driver_allocated"] / 1048576, 1) if after else None,
        "driver_before_MB": round(before["driver_allocated"] / 1048576, 1) if before else None,
        "recommended_max_MB": round(after["recommended_max"] / 1048576, 1) if after else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--device", choices=["cpu", "mps"], default="mps")
    ap.add_argument("--bs", default="1,8,32,64")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--backward", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if args.device == "mps" and not torch.backends.mps.is_available():
        raise SystemExit("MPS 不可用")

    files = load_images(Path(args.data), args.n)
    tensors = torch.stack([TF(Image.open(f).convert("RGB")) for f in files]).to(args.device)

    model = mobilenet_v3_small(weights=None).to(args.device)
    model.eval() if not args.backward else model.train()
    for p in model.parameters():
        p.requires_grad = bool(args.backward)

    # 参数量与它应占的字节数，用来解释 "a" 这个截距从哪来
    n_param = sum(p.numel() for p in model.parameters())
    print(f"参数 {n_param:,} 个 ≈ {n_param * 4 / 1048576:.1f} MB(fp32)；"
          f"输入张量 {tensors.numel() * 4 / 1048576:.1f} MB；n={len(files)}")

    rows = []
    for bs in [int(x) for x in args.bs.split(",")]:
        if bs > len(files):
            print(f"{bs:>4} 跳过（只有 {len(files)} 张）")
            continue
        r = probe(model, tensors, bs, args.device, args.backward)
        rows.append(r)
        print(f"bs={r['bs']:<4} hook峰值={r['hook_peak_MB']} MB  "
              f"forward后 current={r['current_after_MB']} driver={r['driver_after_MB']}  "
              f"forward前 driver={r['driver_before_MB']}  建议上限={r['recommended_max_MB']}")

    valid = [r for r in rows if r["hook_peak_MB"]]
    if len(valid) >= 2:
        xs = [r["bs"] for r in valid]
        ys = [r["hook_peak_MB"] for r in valid]
        mx = sum(xs) / len(xs)
        my = sum(ys) / len(ys)
        b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
        a = my - b * mx
        print(f"\n以 hook 峰值为准的拟合：mem_MB ≈ {a:.1f} + {b:.2f} × bs")
        if b > 0:
            for cap in (8, 16, 24, 40, 80):
                print(f"  {cap:>2}GB 卡（全部给本任务）→ 理论最大 bs ≈ {(cap * 1024 - a) / b:.0f}")
        print("注意：这是 unmified 内存的粗略上界，CUDA 上还受碎片与 kernel workspace 影响。")

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"out={args.out}")


if __name__ == "__main__":
    main()
