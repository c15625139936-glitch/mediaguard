#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
M7 批量扫描：显存 / 内存 与批量的关系

考纲里"显存与批量的关系"是个**曲线**问题，不是一条结论。这条曲线只能自己量：

    memory(bs) ≈ a + b × bs          a = 模型与运行时固定开销，b = 每张样本的激活开销
    throughput(bs) 先升后平（撞到算力墙）或先升后降（撞到内存墙）

用法：
    ./.venv/bin/python bench_batch.py                    # 推理，CPU，bs 1..64
    ./.venv/bin/python bench_batch.py --device mps        # 推理，Apple GPU（有内存数字）
    ./.venv/bin/python bench_batch.py --backward          # 训练一步（含梯度与激活）
    ./.venv/bin/python bench_batch.py --bs 1,8,32,64 --n 64

关于"显存"这个词的诚实说明（必须写进报告）：
    Mac 是统一内存，没有独立显存。MPS 上量的是 torch 的 MPS allocator 字节数
    （current_allocated_memory），它反映的是"这张卡上为张量分配了多少"，
    不等于真实显存占用（还有驱动与碎片）。CPU 上根本不暴露等价指标，所以列空着。
    Windows/Linux + CUDA 上应换成 torch.cuda.max_memory_allocated()，语义一致。
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import time
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

IMG_H, IMG_W = 384, 224
NORM = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
TF = transforms.Compose([transforms.Resize((IMG_H, IMG_W)), transforms.ToTensor(), NORM])


def load_images(data: Path, n: int) -> list[Path]:
    man = data / "manifest.tsv"
    if not man.exists():
        raise SystemExit(f"缺 {man}，先跑 gen_images.py")
    files = []
    for line in man.read_text(encoding="utf-8").splitlines()[1:]:
        fn = line.split("\t")[0]
        p = data / "images" / fn
        if p.exists():
            files.append(p)
        if len(files) >= n:
            break
    if not files:
        raise SystemExit("一张图都没找到")
    return files


def mem_bytes(device: str) -> int | None:
    """当前分配量。CPU 上没有等价指标，返回 None 而不是编一个数。"""
    if device != "mps":
        return None
    if hasattr(torch.mps, "current_allocated_memory"):
        return int(torch.mps.current_allocated_memory())
    return None


def sync(device: str) -> None:
    """MPS 是异步的：不同步就只量到"入队耗时"，不是"算完耗时"（MD-29）。"""
    if device == "mps" and hasattr(torch.mps, "synchronize"):
        torch.mps.synchronize()


def reset_mem(device: str) -> None:
    if device == "mps" and hasattr(torch.mps, "empty_cache"):
        torch.mps.empty_cache()


def run_config(model, tensors, bs: int, device: str, backward: bool,
               warmup: int = 2, reps: int = 5) -> dict:
    """对给定 bs 跑完整批次，返回单张耗时与吞吐（多轮取中位数）。

    计时区里**只放模型调用**。两个已登记的教训：
      MD-27：早先版本在循环里调 mem_bytes()，每次读计数器触发后端同步，
             给每个 batch 灌进约 4.3ms 假成本。
      MD-28：同一配置单次测量在 MPS 上散布可达 3 倍（3.9 / 5.0 / 12.0 ms/张），
             单点不可用。故 --reps 多轮取中位数，并把 max/min 一并报出来当稳定性证据。
      MD-29：MPS 异步。不同步时 t 只反映"入队"，会得出 0.8ms/张、1322 img/s 这种
             物理上不可能的数（spread 高达 32.9x）。每次开表前、停表后都要 sync。
    """
    lossf = nn.CrossEntropyLoss()
    batches = [tensors[i:i + bs] for i in range(0, len(tensors), bs)]
    if not batches:
        return {}

    y_full = torch.zeros(batches[0].shape[0], dtype=torch.long, device=device)  # 预分配，不进计时

    def one(batch):
        out = model(batch)
        if backward:
            loss = lossf(out, y_full[:batch.shape[0]])
            loss.backward()
            model.zero_grad(set_to_none=True)
        return out

    reset_mem(device)
    for b in batches[:warmup]:              # 预热：把 allocator / 线程池 / 算子缓存都激活
        one(b)
    reset_mem(device)

    dts = []
    for _ in range(max(1, reps)):
        sync(device)                        # 开表前先等上一轮真的算完
        t0 = time.perf_counter()
        for b in batches:
            one(b)
        sync(device)                        # 停表前必须等 GPU 算完，否则量的是入队时间
        dts.append(time.perf_counter() - t0)

    # 显存读数放在计时之后。它是"批量跑完后的水位"，不是峰值，
    # 峰值请用 bench_mem_analytic.py 的解析法（saved_tensors_hooks），别用采样。
    mem_after = mem_bytes(device)

    dt = st.median(dts)                     # 中位数：不被某一轮的时钟抖动或降频拖走
    n = sum(b.shape[0] for b in batches)
    return {
        "bs": bs, "n": n, "total_ms": dt * 1000.0, "per_img_ms": dt * 1000.0 / n,
        "throughput": n / dt if dt else 0.0, "mem_after": mem_after,
        "reps": len(dts),
        "spread": (max(dts) / min(dts)) if min(dts) > 0 else None,
        "best_ms": min(dts) * 1000.0, "worst_ms": max(dts) * 1000.0,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    ap.add_argument("--bs", default="1,4,8,16,32,64")
    ap.add_argument("--n", type=int, default=64, help="每个配置用多少张（不是越大越好，热降频会污染后面的配置）")
    ap.add_argument("--backward", action="store_true", help="训练一步：含反传，内存约为推理的 3-5 倍")
    ap.add_argument("--reps", type=int, default=5, help="每个配置重复几轮取中位数（MPS 单点散布可达 3 倍）")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if args.device == "mps" and not torch.backends.mps.is_available():
        print("MPS 不可用，退回 cpu")
        args.device = "cpu"

    files = load_images(Path(args.data), args.n)
    model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1)
    if args.backward:
        for p in model.parameters():
            p.requires_grad = True
    else:
        model.eval()
        for p in model.parameters():
            p.requires_grad = False
    model.to(args.device)

    print(f"device={args.device} n={len(files)} phase={'train-step' if args.backward else 'inference'} "
          f"threads={torch.get_num_threads()}")
    print(f"{'bs':>4} {'per_img_ms':>11} {'img/s':>8} {'spread':>7} {'mem_after':>9}   (中位数, reps=%d)" % args.reps)

    rows = []
    for bs in [int(x) for x in args.bs.split(",")]:
        # 每配置现解码：解码不在计时区内，这里只是重新备料
        tensors = torch.stack([TF(Image.open(f).convert("RGB")) for f in files]).to(args.device)
        try:
            r = run_config(model, tensors, bs, args.device, args.backward, reps=args.reps)
        except RuntimeError as e:
            # 内存不足不是失败，是数据点：它就是这个 bs 在这台机器上的上界
            print(f"{bs:>4} OOM / RuntimeError：{str(e)[:80]}")
            del tensors
            reset_mem(args.device)
            continue
        del tensors
        m = f"{r['mem_after']/1048576:.1f}" if r["mem_after"] else "n/a"
        sp = f"{r['spread']:.2f}x" if r["spread"] else "n/a"
        print(f"{r['bs']:>4} {r['per_img_ms']:>11.1f} {r['throughput']:>8.1f} "
              f"{sp:>7} {m:>9}")
        rows.append(r)

    if rows:
        best = max(rows, key=lambda r: r["throughput"])
        print(f"\n吞吐最优 bs={best['bs']}（{best['throughput']:.1f} img/s, "
              f"{best['per_img_ms']:.1f}ms/张）；最小 bs={rows[0]['bs']} 是 "
              f"{rows[0]['per_img_ms']:.1f}ms/张")
        print("spread = 该配置最快轮/最慢轮；> 1.3x 说明这台机器此刻不适合下结论，重跑。")
        print("mem_after 只是跑完后的水位，不是峰值；峰值请用 bench_mem_analytic.py 解析法。")

    if args.out:
        Path(args.out).write_text(json.dumps(
            {"device": args.device, "phase": "train" if args.backward else "inference",
             "n": len(files), "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"out={args.out}")


if __name__ == "__main__":
    main()
