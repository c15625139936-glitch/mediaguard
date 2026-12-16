#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
M5 视觉对照组：图片 → CNN 直接分类，跳过 OCR 与文字判定

M2/M3 建立的链路是「图片 → OCR → 文字 → 规则/NB」。这条链路的前提是**必须先拿到字**。
M5 问一个相反的问题：**如果不上 OCR，直接让 CNN 看图，会不会更好？**

三条臂（同一批 300 张、同一划分，可与 M3/M4 的九条臂直接相减）：

  cnn_head   ImageNet 主干冻结 → 只训线性头（特征缓存，CPU 友好）  ← 默认
  cnn_ft     主干冻结 + 在线增强，训线性头
  cnn_full   主干解冻，整网微调（300 张，最容易过拟合，作对照）

为什么默认是 head 而不是 full：
  300 张图 × 2 类，全模型微调在样本量上必过拟合；而且**冻结主干等于图像特征只算一次**，
  5 折训练成本 ≈ 5 次线性回归，CPU 也能跑完，划分与 M3/M4 完全同构，数字可直接相减。

不做水平翻转：
  文本截图左右镜像后是"不存在的世界"，属于破坏语义的增强，不是增加泛化。

输入尺寸 224×384 而不是 224×224：
  原图 600×1000，长宽比 0.600；224/384 = 0.583，几乎无损。硬拉成方形会把字压变形。

产出：
  data/report_m5.json   三臂指标 + OOF 预测 + 计时 + 权重 digest

用法：
    ./.venv/bin/python train_cnn.py                       # cnn_head，CPU
    ./.venv/bin/python train_cnn.py --mode ft             # 在线增强
    ./.venv/bin/python train_cnn.py --mode full --epochs 8
    ./.venv/bin/python train_cnn.py --device mps --mode head
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics as st
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

from pipeline import group_key, make_folds, prf
from text_clf import LABELS

IMG_H, IMG_W = 384, 224          # 长宽比 0.583 ≈ 原图 0.600
NORM = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
LBL2I = {l: i for i, l in enumerate(LABELS)}


def base_tf() -> transforms.Compose:
    return transforms.Compose([transforms.Resize((IMG_H, IMG_W)), transforms.ToTensor(), NORM])


def aug_tf() -> transforms.Compose:
    """轻增强：小幅仿射 + 亮度/对比度。不翻转（镜像文字不存在）。"""
    return transforms.Compose([
        transforms.Resize((IMG_H, IMG_W)),
        transforms.RandomAffine(degrees=2, translate=(0.02, 0.02), scale=(0.95, 1.05)),
        transforms.ColorJitter(brightness=0.12, contrast=0.12),
        transforms.ToTensor(),
        NORM,
    ])


def build_backbone(kind: str):
    """返回 (特征提取器, 特征维度)。ImageNet 权重，全冻结。"""
    w = MobileNet_V3_Small_Weights.IMAGENET1K_V1
    net = mobilenet_v3_small(weights=w)
    feats = net.features
    for p in feats.parameters():
        p.requires_grad = False
    return feats, 576 * 2      # features 输出通道 576，avg‖max 双池化后 1152


def forward_feats(backbone: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """features → (avg ‖ max) 双池化 → (B,1152)。

    为什么不用单一平均池化：审核任务是"画面上有没有出现某类元素"（违规红条、聊天气泡…）。
    平均池化会把只在底部占一行的元素摊薄进 12×7 的网格里，信号被稀释；
    最大池化保留"某处出现过"的响应。两者拼起来 = 既有整体色调又有局部存在性。
    """
    f = backbone(x)
    a = torch.nn.functional.adaptive_avg_pool2d(f, 1).flatten(1)
    m = torch.nn.functional.adaptive_max_pool2d(f, 1).flatten(1)
    return torch.cat([a, m], dim=1)


def load_rows(manifest: Path, limit: int):
    rows = []
    for line in manifest.read_text(encoding="utf-8").splitlines()[1:]:
        p = line.split("\t")
        if len(p) < 4:
            raise SystemExit("manifest 不是 4 列格式，先跑 gen_images.py")
        rows.append((p[0], p[1], p[3]))
    return rows[:limit] if limit else rows


@torch.no_grad()
def extract(backbone, files, tf_list, device, tag: str):
    """把每张图的 K 个增强副本都过一遍主干，堆成 (N*K, 576)。"""
    out = []
    t0 = time.perf_counter()
    for i, f in enumerate(files, 1):
        img = Image.open(f).convert("RGB")
        for t in tf_list:
            out.append(forward_feats(backbone, t(img).unsqueeze(0).to(device)).cpu().numpy()[0])
        if i % 50 == 0:
            print(f"  ... {tag} {i}/{len(files)}", flush=True)
    ms = (time.perf_counter() - t0) * 1000.0
    return np.asarray(out, dtype=np.float32), ms


def fit_head(Xtr, ytr, Xte, seed: int, epochs: int, lr: float, wd: float):
    """全批量逻辑回归（确定性）。Xtr 已含增强副本。"""
    torch.manual_seed(seed)
    head = nn.Linear(Xtr.shape[1], 2)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=wd)
    lossf = nn.CrossEntropyLoss()
    Xtr_t = torch.from_numpy(Xtr)
    ytr_t = torch.from_numpy(ytr)
    for _ in range(epochs):
        opt.zero_grad()
        loss = lossf(head(Xtr_t), ytr_t)
        loss.backward()
        opt.step()
    with torch.no_grad():
        logits = head(torch.from_numpy(Xte))
        prob = torch.softmax(logits, -1)[:, 1].numpy()
    return [LABELS[1] if p >= 0.5 else LABELS[0] for p in prob], prob, head


def train_head_mode(backbone, files, y, folds, k_aug, args, device):
    """cnn_head：特征缓存 + 5 折线性头。"""
    print(f"特征提取：{len(files)} 张 × {k_aug} 个副本，device={args.device}")
    # 增强是随机的，必须先把 RNG 固定住，否则两次跑出来的特征不同、权重 digest 也就对不上。
    # （实战踩过：只固定线性头的 seed 不够，digest 会漂，见 §缺陷 MD-15）
    torch.manual_seed(args.seed)
    X, ms_ex = extract(backbone, files, [aug_tf()] * k_aug, device, "aug")
    Xc, _ = extract(backbone, files, [base_tf()], device, "clean")
    print(f"特征：aug={X.shape} clean={Xc.shape} 提取耗时={ms_ex/1000:.1f}s")

    n = len(files)
    pred = ["?"] * n
    prob = [0.0] * n
    fold_ms = []
    dg = []
    for f in range(args.folds):
        te = [i for i, x in enumerate(folds) if x == f]
        tr = [i for i, x in enumerate(folds) if x != f]
        if not te:
            continue
        # 训练集用 K 个增强副本，测试集只用干净的那一份（部署时也是这样）
        # X 的行序是 i*K + j，所以这里必须按行号取，不能直接拿图片下标去索引
        idx_tr = [i * k_aug + j for i in tr for j in range(k_aug)]
        Xtr = X[idx_tr]
        ytr = np.array([LBL2I[y[i]] for i in tr for _ in range(k_aug)], dtype=np.int64)
        Xte = Xc[te]
        t0 = time.perf_counter()
        p, pr, hd = fit_head(Xtr, ytr, Xte, args.seed + f, args.epochs, args.lr, args.wd)
        fold_ms.append((time.perf_counter() - t0) * 1000.0)
        dg.append(digest_head(hd))
        for i, a, b in zip(te, p, pr):
            pred[i], prob[i] = a, float(b)
    return pred, prob, {"extract_ms": ms_ex, "head_ms_median": st.median(fold_ms),
                        "head_digests": dg}


def train_online(backbone, files, y, folds, args, device, unfreeze: bool):
    """cnn_ft / cnn_full：在线增强 + 端到端训练 5 折。"""
    n = len(files)
    pred, prob = ["?"] * n, [0.0] * n
    ep_ms = []
    for f in range(args.folds):
        te = [i for i, x in enumerate(folds) if x == f]
        tr = [i for i, x in enumerate(folds) if x != f]
        if not te:
            continue
        torch.manual_seed(args.seed + f)
        model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1)
        if not unfreeze:
            for p in model.features.parameters():
                p.requires_grad = False
        else:
            for p in model.features.parameters():
                p.requires_grad = True
        head = model.classifier
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.wd)
        lossf = nn.CrossEntropyLoss()
        t_aug, t_clean = aug_tf(), base_tf()
        model.to(device)
        for ep in range(args.epochs):
            model.train()
            order = torch.randperm(len(tr)).tolist()
            t0 = time.perf_counter()
            for j in range(0, len(order), args.bs):
                batch = [tr[k] for k in order[j:j + args.bs]]
                xs = torch.stack([t_aug(Image.open(files[i]).convert("RGB")) for i in batch]).to(device)
                ys = torch.tensor([LBL2I[y[i]] for i in batch], device=device)
                opt.zero_grad()
                lossf(model(xs), ys).backward()
                opt.step()
            ep_ms.append((time.perf_counter() - t0) * 1000.0)
            if args.verbose:
                print(f"  fold{f} ep{ep+1}/{args.epochs} {ep_ms[-1]:.0f}ms", flush=True)
        model.eval()
        with torch.no_grad():
            for i in te:
                x = t_clean(Image.open(files[i]).convert("RGB")).unsqueeze(0).to(device)
                p = torch.softmax(model(x), -1)[0, 1].item()
                pred[i], prob[i] = (LABELS[1] if p >= 0.5 else LABELS[0]), p
        if args.device == "mps":
            torch.mps.empty_cache()
    return pred, prob, {"epoch_ms_median": st.median(ep_ms) if ep_ms else 0.0}


def digest_head(head: nn.Linear) -> str:
    h = hashlib.sha256()
    for t in (head.weight, head.bias):
        h.update(t.detach().cpu().numpy().astype(np.float32).tobytes())
    return h.hexdigest()[:16]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--mode", choices=["head", "ft", "full"], default="head")
    ap.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=20261216)
    ap.add_argument("--epochs", type=int, default=300, help="head 模式是全批量步数；ft/full 是 epoch 数")
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--wd", type=float, default=1e-3)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--aug", type=int, default=4, help="head 模式下每张图缓存几个增强副本")
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 张（调试用，注意不是随机抽样）")
    ap.add_argument("--allow-single-class", action="store_true",
                    help="允许单类样本出分（此时 macro-F1 恒 0.5、acc 恒 1.0，没有解释力）")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--out", default="data/report_m5.json")
    args = ap.parse_args()

    if args.mode in ("ft", "full") and args.epochs == 300:
        args.epochs = 8          # 默认值对在线训练不合适，自动下调
    if args.device == "mps":
        if not torch.backends.mps.is_available():
            print("MPS 不可用，退回 cpu", flush=True)
            args.device = "cpu"

    data = Path(args.data)
    manifest = data / "manifest.tsv"
    if not manifest.exists():
        raise SystemExit(f"找不到 {manifest}，先跑 gen_images.py")
    rows = load_rows(manifest, args.limit)
    files = [str(data / "images" / r[0]) for r in rows]
    missing = [f for f in files if not Path(f).exists()]
    if missing:
        raise SystemExit(f"缺 {len(missing)} 张图，例如 {missing[0]}；先跑 gen_images.py")
    y = [r[1] for r in rows]
    y_idx = np.array([LBL2I[v] for v in y], dtype=np.int64)
    folds = make_folds([group_key(r[2]) for r in rows], args.folds, args.seed)

    cnt = {l: y.count(l) for l in LABELS}
    print(f"mode={args.mode} device={args.device} samples={len(rows)} "
          f"safe={cnt['safe']} solicit={cnt['solicit']} "
          f"groups={len(set(group_key(r[2]) for r in rows))}")
    print(f"folds={args.folds} sizes={[folds.count(i) for i in range(args.folds)]}"
          f"（尾句指纹分组，与 M3/M4 同一划分）")

    # --limit 取的是 manifest 前 N 行（M1 是 200 张 safe 先写），很容易切出单类样本。
    # 单类时 macro-F1 恒为 0.5 而 acc 恒为 1.0，两个数都会骗人，所以默认直接拦下。
    if min(cnt.values()) == 0:
        if not args.allow_single_class:
            raise SystemExit(
                f"样本只有单一类别 {cnt}：macro-F1 恒为 0.5、acc 恒为 1.0，两个数都不可解释。\n"
                f"--limit 取的是 manifest 前 N 行而不是随机抽样；要跑调试请去掉 --limit，"
                f"或加 --allow-single-class 明确表示「我知道这数没意义」。")
        print(f"!! 警告：单类样本 {cnt}，下面的分数没有解释力（--allow-single-class 已开启）")

    backbone, dim = build_backbone(args.mode)
    backbone.to(args.device)
    backbone.eval()
    print(f"threads={torch.get_num_threads()}（CPU 线程数；热降频会让同一份代码的耗时差 3 倍以上）")
    t_all = time.perf_counter()

    if args.mode == "head":
        pred, prob, timing = train_head_mode(backbone, files, y, folds, args.aug, args, args.device)
        arm = "cnn_head"
    else:
        pred, prob, timing = train_online(
            backbone, files, y, folds, args, args.device, unfreeze=(args.mode == "full"))
        arm = "cnn_ft" if args.mode == "ft" else "cnn_full"

    assert "?" not in pred, "有样本没有被任何折覆盖"
    m = prf(y, pred)
    key = " | ".join(f"{l.upper()} P={m[l]['P']:.3f} R={m[l]['R']:.3f} F1={m[l]['F1']:.3f}"
                     for l in LABELS)
    print(f"\n{arm:10s} macro_f1={m['macro_f1']:.4f} acc={m['acc']:.4f}  {key}")
    tm = {k: (round(v, 1) if isinstance(v, float) else v) for k, v in timing.items()}
    print(f"total_s={time.perf_counter()-t_all:.1f} timing={tm}")

    # 平凡基线：全判多数类。不平衡数据上这个数经常和"模型分数"挨得很近，
    # 不看它就没法判断模型是否真的学到了东西（M3 的 0.940 陷阱就是这么来的）。
    maj = max(LABELS, key=lambda l: y.count(l))
    base = prf(y, [maj] * len(y))
    print(f"平凡基线（全判 {maj}）macro_f1={base['macro_f1']:.4f} "
          f"→ 本臂 {m['macro_f1'] - base['macro_f1']:+.4f}")

    # 与 M3/M4 对照：同一条等式在视觉臂上是否也成立
    print("\n=== 与文本臂对照（macro-F1）===")
    print("  cnn(图)  vs  rule_norm_on_ocr 1.0000 / nb_ocr 0.9592 / rule_norm_on_asr 0.9248 / nb_asr 0.8318")
    err = [(i, y[i], pred[i], prob[i]) for i in range(len(y)) if pred[i] != y[i]]
    print(f"\n误判 {len(err)} 条（假阳 {sum(1 for e in err if e[1]=='safe')} / "
          f"假阴 {sum(1 for e in err if e[1]=='solicit')}）")
    for i, t, p, pr in err[:5]:
        print(f"  [{t}→{p}] {rows[i][0]} p_sol={pr:.3f}  text={rows[i][2]}")

    report = {
        "arm": arm, "mode": args.mode, "device": args.device, "samples": len(rows),
        "folds": args.folds, "seed": args.seed, "fold_sizes": [folds.count(i) for i in range(args.folds)],
        "img": [IMG_H, IMG_W], "metrics": m, "timing": timing,
        "baseline": {"label": maj, "macro_f1": base["macro_f1"],
                     "delta": m["macro_f1"] - base["macro_f1"]},
        "threads": torch.get_num_threads(),
        "errors": len(err), "false_pos": sum(1 for e in err if e[1] == "safe"),
        "false_neg": sum(1 for e in err if e[1] == "solicit"),
        "per_sample": [{"file": rows[i][0], "label": y[i], "pred": pred[i],
                        "p_solicit": round(prob[i], 4)} for i in range(len(rows))],
    }
    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nout={args.out} bytes={Path(args.out).stat().st_size}")


if __name__ == "__main__":
    main()
