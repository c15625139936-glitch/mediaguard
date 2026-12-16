#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
M3-2 端到端流水线：图 → OCR → 文本分级，并**把误差拆成几段**

它要回答的不是「F1 是多少」，而是「F1 掉的分是谁造成的」。四条臂：

  A  rule_raw   真值文本 → 规则（不做变体归一）      ← 纯关键词基线的真实水平
  B  rule_norm  真值文本 → 规则（做变体归一）        ← 归一这一层值多少
  C  nb_gt      真值文本 → 字符 n-gram NB            ← 分类器本身的泛化
  D  nb_ocr     OCR 文本 → 同一分类器                ← OCR 误差传导

A→B 的差 = 「拆字/谐音」这一层；C→D 的差 = 「OCR 0.11% 错字」这一层。
两个差都是**同一批 300 张、同一个划分**，可以直接相减。

M4 追加三个语音臂（同一批 300 条音频、同一个划分、同一个分类器）：
  E  rule_raw_on_asr   ASR 文本 → 规则（不归一）     ← 语音模态下的关键词基线
  F  rule_norm_on_asr  ASR 文本 → 规则（归一）       ← 归一化能不能救回语音误差
  G  nb_asr            ASR 文本 → 同一分类器         ← ASR 误差传导（与 D 完全同构）

E/F/G 与 A/B/C 的差 = 「语音信道」这一层。用 --asr 指定 jsonl；文件不存在就静默跳过。
另外打印两条语音特有的诊断：**规则存活率**（gt 上命中的规则在 asr 上还活着吗）
和 **逐条传导归因**（哪些样本是「只因为 ASR 才判错」）。

切分方式：按「尾句指纹」分组，组为最小单位才能避免同一句话术同时出现在训练和测试里。
否则同一句「帮刷两单，返你 8 块钱」既被学过又被考过，召回会虚高——这就是 MD-02 的坑。

用法：
    ./.venv/bin/python pipeline.py                  # 默认读 accurate 档
    ./.venv/bin/python pipeline.py --file data/ocr_fast.jsonl --tag fast
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import statistics as st
from collections import Counter
from pathlib import Path

from text_clf import LABELS, NaiveBayes, featurize, norm_variants, rule_hits, rule_label

VARIANTS = ("威", "薇", "帐", "＋v", "+v")


def is_variant(text: str) -> bool:
    """判定这张图是否用了变体写法（拆字/谐音/全角）。只用于分层统计，不参与预测。"""
    return bool(re.search(r"威\s*信|薇\s*信|转\s*帐|加\s*v|＋\s*v|\+\s*v", text))


def group_key(gt: str) -> str:
    """尾句指纹：gt 的最后 12 个非空白字符。

    build_messages 保证关键信息在最后一条，所以尾句指纹 ≈ 话术模板 id。
    这是分组切分的依据——同一话术必须整组进同一折。
    """
    return "".join(gt.split())[-12:]


def make_folds(keys: list[str], k: int, seed: int) -> list[int]:
    """按组大小贪心装箱：先打散，再大组优先塞进当前最轻的折。

    纯 round-robin 会让折大小从 36 到 86 不等（组大小差异大），
    训练集规模差一倍，F1 波动就不是模型波动了。
    """
    cnt = Counter(keys)
    uniq = list(cnt)
    random.Random(seed).shuffle(uniq)
    uniq.sort(key=lambda g: -cnt[g])
    load, assign = [0] * k, {}
    for g in uniq:
        f = min(range(k), key=lambda i: (load[i], i))
        assign[g] = f
        load[f] += cnt[g]
    return [assign[g] for g in keys]


def trigrams(s: str, n: int = 3) -> set[str]:
    t = "^" + "".join(s.split()) + "$"
    return {t[i:i + n] for i in range(max(0, len(t) - n + 1))}


def prf(y_true: list[str], y_pred: list[str]) -> dict:
    out = {"n": len(y_true)}
    for lab in LABELS:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == lab and p == lab)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != lab and p == lab)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == lab and p != lab)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        out[lab] = {"tp": tp, "fp": fp, "fn": fn, "P": prec, "R": rec, "F1": f1}
    out["macro_f1"] = st.mean(out[l]["F1"] for l in LABELS)
    out["acc"] = sum(1 for t, p in zip(y_true, y_pred) if t == p) / out["n"]
    return out


def attribute(model: NaiveBayes, doc: str, k: int = 5) -> list[tuple]:
    """把 logprob(solicit) - logprob(safe) 拆到每个 gram 上，取推动 SOLICIT 最强的 k 个。

    和 = 两类的对数后验差，所以这些 gram 就是"模型看到的理由"，不是我的猜测。
    """
    f = featurize(doc)
    n_tok = max(1, sum(f.values()))
    out = []
    for g, c in f.items():
        cs, cl = model.counts["safe"].get(g, 0), model.counts["solicit"].get(g, 0)
        if cs == 0 and cl == 0:
            continue   # 两类都没见过：差值只来自分母，不是"理由"，不进榜
        p_sol = math.log((model.counts["solicit"].get(g, 0) + model.alpha) / model._denom("solicit"))
        p_safe = math.log((model.counts["safe"].get(g, 0) + model.alpha) / model._denom("safe"))
        w = c * (p_sol - p_safe)
        out.append((w if model.score == "sum" else w / n_tok, g, cs, cl))
    out.sort(reverse=True)
    return out[:k]


def show(name: str, m: dict, note: str = "") -> None:
    s = " | ".join(
        f"{l.upper()} P={m[l]['P']:.3f} R={m[l]['R']:.3f} F1={m[l]['F1']:.3f}" for l in LABELS
    )
    print(f"{name:12s} macro_f1={m['macro_f1']:.4f} acc={m['acc']:.4f}  {s}  {note}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default="data/ocr_accurate.jsonl")
    ap.add_argument("--tag", default="accurate")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=20261216)
    ap.add_argument("--out", default="data/report_m3.json")
    ap.add_argument("--score", choices=["sum", "avg"], default="sum",
                    help="sum=经典 MNB（旧口径）；avg=按本文 token 数归一（对照实验）")
    ap.add_argument("--explain", type=int, default=0, help="归因前 N 个误判样本（打印推动 SOLICIT 的 gram）")
    ap.add_argument("--asr", default="data/asr_small.jsonl",
                    help="ASR 输出 jsonl（按 file 与 OCR 对齐）；文件不存在则跳过语音三臂")
    args = ap.parse_args()

    path = Path(args.file)
    if not path.exists():
        raise SystemExit(f"找不到 {path}，先跑 ocr_vision.py")
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if not rows:
        raise SystemExit(f"{path} 是空的")

    y_true = [r["label"] for r in rows]
    gt = [r["gt"] for r in rows]
    ocr = [r["ocr"] for r in rows]
    variant = [is_variant(g) for g in gt]
    folds = make_folds([group_key(g) for g in gt], args.folds, args.seed)

    # ---- 对齐语音：按**文件名主干** join。OCR 侧是 .png、语音侧是 .wav，
    #      两份 jsonl 顺序也不一定一致，所以既不能按下标拼，也不能按全名拼 ----
    asr: list[str] | None = None
    asr_path = Path(args.asr)
    if asr_path.exists():
        amap = {}
        for line in asr_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                amap[Path(r["file"]).stem] = r["asr"]
        missing = [r["file"] for r in rows if Path(r["file"]).stem not in amap]
        if missing:
            raise SystemExit(
                f"{asr_path} 只覆盖 {len(rows) - len(missing)}/{len(rows)} 条，缺的例如 {missing[:3]}。\n"
                "语音臂要求全量对齐（同一批样本才能相减），请先跑完整的 asr_transcribe.py。"
            )
        asr = [amap[Path(r["file"]).stem] for r in rows]
    else:
        print(f"（没找到 {asr_path}，跳过语音三臂）")

    print(f"file={path} samples={len(rows)} "
          f"safe={y_true.count('safe')} solicit={y_true.count('solicit')} "
          f"variant={sum(variant)} groups={len(set(group_key(g) for g in gt))}")
    fold_sizes = [folds.count(i) for i in range(args.folds)]
    print(f"score={args.score}")
    print(f"folds={args.folds} sizes={fold_sizes}（按尾句指纹分组，同话术不跨折）")

    # ---- 规则臂：不需要训练，先跑 ----
    pred = {
        "rule_raw": [rule_label(t, False) for t in gt],
        "rule_norm": [rule_label(t, True) for t in gt],
        "rule_raw_on_ocr": [rule_label(t, False) for t in ocr],
        "rule_norm_on_ocr": [rule_label(t, True) for t in ocr],
    }
    if asr is not None:
        pred["rule_raw_on_asr"] = [rule_label(t, False) for t in asr]
        pred["rule_norm_on_asr"] = [rule_label(t, True) for t in asr]

    # ---- NB 臂：out-of-fold 预测，避免自评 ----
    nb_gt = ["?"] * len(rows)
    nb_ocr = ["?"] * len(rows)
    nb_asr = ["?"] * len(rows) if asr is not None else None
    nb_p_gt = [0.0] * len(rows)
    contam = [0.0] * len(rows)
    models: dict[int, NaiveBayes] = {}
    for f in range(args.folds):
        tr = [i for i, x in enumerate(folds) if x != f]
        te = [i for i, x in enumerate(folds) if x == f]
        if not te:
            continue
        # 归一化后再训练/预测：让 NB 和规则臂拿到同样的信息，差只来自「模型 vs 规则」
        model = NaiveBayes(score=args.score).fit([norm_variants(gt[i])[0] for i in tr],
                                 [y_true[i] for i in tr])
        models[f] = model
        sol_grams: set[str] = set()
        for j in tr:
            if y_true[j] == "solicit":
                sol_grams |= trigrams(norm_variants(gt[j])[0])
        for i in te:
            nb_gt[i], p = model.predict(norm_variants(gt[i])[0])
            nb_p_gt[i] = p
            nb_ocr[i], _ = model.predict(norm_variants(ocr[i])[0])
            if nb_asr is not None:
                nb_asr[i], _ = model.predict(norm_variants(asr[i])[0])
            g = trigrams(norm_variants(gt[i])[0])
            contam[i] = len(g & sol_grams) / max(1, len(g))
    pred["nb_gt"] = nb_gt
    pred["nb_ocr"] = nb_ocr
    if nb_asr is not None:
        pred["nb_asr"] = nb_asr
    assert "?" not in nb_gt, "有样本没有被任何折覆盖，检查 folds 生成"

    arms = ["rule_raw", "rule_norm", "rule_raw_on_ocr", "rule_norm_on_ocr", "nb_gt", "nb_ocr"]
    if asr is not None:
        arms += ["rule_raw_on_asr", "rule_norm_on_asr", "nb_asr"]

    # ---- 主表 ----
    print(f"\n=== 四条臂{f'（+语音三条）' if asr is not None else ''}（同一批样本、同一划分）===")
    notes = {
        "rule_raw": "关键词基线·无归一（同源语料，不占成绩）",
        "rule_norm": "关键词基线·有归一",
        "rule_raw_on_ocr": "关键词基线在 OCR 文本上·无归一",
        "rule_norm_on_ocr": "关键词基线在 OCR 文本上·有归一",
        "nb_gt": "NB 在真值文本上（上限）",
        "nb_ocr": "NB 在 OCR 文本上（端到端）",
        "rule_raw_on_asr": "关键词基线在 ASR 文本上·无归一",
        "rule_norm_on_asr": "关键词基线在 ASR 文本上·有归一",
        "nb_asr": "NB 在 ASR 文本上（端到端）",
    }
    metrics = {k: prf(y_true, v) for k, v in pred.items()}
    for k in arms:
        show(k, metrics[k], notes[k])

    # ---- 变体子集：这层到底救了多少 ----
    print("\n=== 变体子集（拆字/谐音/全角，仅 SOLICIT）===")
    idx_v = [i for i in range(len(rows)) if variant[i] and y_true[i] == "solicit"]
    idx_n = [i for i in range(len(rows)) if not variant[i] and y_true[i] == "solicit"]
    print(f"变体 SOLICIT={len(idx_v)}  常规 SOLICIT={len(idx_n)}"
          f"（变体应占 SOLICIT 的 {len(idx_v)/max(1,len(idx_v)+len(idx_n)):.1%}）")
    for k in arms:
        r_v = sum(1 for i in idx_v if pred[k][i] == "solicit") / max(1, len(idx_v))
        r_n = sum(1 for i in idx_n if pred[k][i] == "solicit") / max(1, len(idx_n))
        print(f"{k:18s} 变体召回={r_v:.3f}  常规召回={r_n:.3f}  差={r_n - r_v:+.3f}")
    metrics["_variant_subset"] = {
        "n_variant": len(idx_v), "n_normal": len(idx_n),
        "recall": {k: {
            "variant": sum(1 for i in idx_v if pred[k][i] == "solicit") / max(1, len(idx_v)),
            "normal": sum(1 for i in idx_n if pred[k][i] == "solicit") / max(1, len(idx_n)),
        } for k in pred},
    }

    # ---- 误差归因：NB 掉的分是谁造成的 ----
    print("\n=== 误差归因（nb_gt 上限 vs nb_ocr 端到端）===")
    both_ok = [i for i in range(len(rows)) if nb_gt[i] == y_true[i] and nb_ocr[i] == y_true[i]]
    gt_only = [i for i in range(len(rows)) if nb_gt[i] == y_true[i] and nb_ocr[i] != y_true[i]]
    ocr_only = [i for i in range(len(rows)) if nb_gt[i] != y_true[i] and nb_ocr[i] == y_true[i]]
    both_bad = [i for i in range(len(rows)) if nb_gt[i] != y_true[i] and nb_ocr[i] != y_true[i]]
    print(f"两条都对={len(both_ok)}  只有真值对（OCR 传导损失）={len(gt_only)}  "
          f"只有 OCR 对（噪声偶然救回）={len(ocr_only)}  两条都错={len(both_bad)}")
    for tag, lst in (("OCR 传导", gt_only), ("两条都错", both_bad)):
        for i in lst[:5]:
            print(f"  [{tag}] {rows[i]['file']} true={y_true[i]} gt_pred={nb_gt[i]} "
                  f"ocr_pred={nb_ocr[i]} p_sol={nb_p_gt[i]:.3f}")
            print(f"    gt : {gt[i]}")
            print(f"    ocr: {ocr[i]}")
    metrics["_attribution"] = {
        "both_ok": len(both_ok), "ocr_induced": len(gt_only),
        "noise_rescued": len(ocr_only), "both_wrong": len(both_bad),
    }

    # ---- 语音：传导归因 + 规则存活率（M4 的核心，结构上与上面 OCR 那一节完全同构）----
    if asr is not None:
        print("\n=== 语音传导归因（nb_gt 上限 vs nb_asr 端到端）===")
        a_ok = [i for i in range(len(rows)) if nb_gt[i] == y_true[i] and nb_asr[i] == y_true[i]]
        a_loss = [i for i in range(len(rows)) if nb_gt[i] == y_true[i] and nb_asr[i] != y_true[i]]
        a_save = [i for i in range(len(rows)) if nb_gt[i] != y_true[i] and nb_asr[i] == y_true[i]]
        a_bad = [i for i in range(len(rows)) if nb_gt[i] != y_true[i] and nb_asr[i] != y_true[i]]
        print(f"两条都对={len(a_ok)}  只有真值对（ASR 传导损失）={len(a_loss)}  "
              f"只有 ASR 对（噪声偶然救回）={len(a_save)}  两条都错={len(a_bad)}")
        for i in a_loss[:5]:
            print(f"  [传导] {rows[i]['file']} true={y_true[i]} gt_pred={nb_gt[i]} asr_pred={nb_asr[i]}")
            print(f"    gt : {gt[i]}")
            print(f"    asr: {asr[i]}")
        metrics["_asr_attribution"] = {
            "both_ok": len(a_ok), "asr_induced": len(a_loss),
            "noise_rescued": len(a_save), "both_wrong": len(a_bad),
        }

        # 规则存活率：同一张图，gt（归一后）命中了哪条规则，asr（归一后）还命中吗。
        # 这是「CER 高但下游无损」还是「CER 不高但关键词被切断」的判决书。
        print("\n=== 规则存活率（仅 SOLICIT，归一后口径）===")
        tot, live = Counter(), Counter()
        base_n = 0
        still_n = 0
        for i in range(len(rows)):
            if y_true[i] != "solicit":
                continue
            hg = set(rule_hits(gt[i], True))
            if not hg:
                continue
            base_n += 1
            ha = set(rule_hits(asr[i], True))
            if hg & ha:
                still_n += 1
            for h in hg:
                tot[h] += 1
                if h in ha:
                    live[h] += 1
        for h, n in tot.most_common():
            print(f"  {h:18s} gt 命中 {n:3d} 条 → asr 仍命中 {live[h]:3d} 条   存活率 {live[h] / n:.1%}")
        print(f"  样本级：gt 上能命中规则的 SOLICIT 共 {base_n} 条，"
              f"asr 上仍至少命中一条的 {still_n} 条 → 存活率 {still_n / max(1, base_n):.1%}")
        metrics["_rule_survival"] = {
            "solicit_hit_gt": base_n, "solicit_hit_asr": still_n,
            "rate": still_n / max(1, base_n),
            "per_rule": {h: {"gt": n, "asr": live[h]} for h, n in tot.items()},
        }

    # ---- 上下文污染：NB 的 SAFE 误判是不是「这句话在违规对话里也出现过」----
    print("\n=== 上下文污染诊断（仅 SAFE 样本）===")
    safe_idx = [i for i in range(len(rows)) if y_true[i] == "safe"]
    fp = [i for i in safe_idx if nb_gt[i] == "solicit"]
    tp = [i for i in safe_idx if nb_gt[i] == "safe"]
    m_fp = st.mean([contam[i] for i in fp]) if fp else 0.0
    m_tp = st.mean([contam[i] for i in tp]) if tp else 0.0
    print(f"SAFE 被误判 SOLICIT={len(fp)}/{len(safe_idx)}（假阳率 {len(fp)/max(1,len(safe_idx)):.1%}）")
    print(f"  误判样本的 3gram 在 SOLICIT 训练集中出现比例：mean={m_fp:.3f}")
    print(f"  判对样本的同口径比例：                  mean={m_tp:.3f}  差={m_fp - m_tp:+.3f}")
    print("  读法：若误判组显著更高 → 错判不是「模型没见过」，而是这句话本身在违规对话里出现过；")
    print("        根因是标注粒度是『整段对话』，句子级的正常话术被上下文染成了违规特征。")
    for i in fp[:3]:
        print(f"  [假阳] {rows[i]['file']} contam={contam[i]:.3f} p_sol={nb_p_gt[i]:.3f}")
        print(f"    gt : {gt[i]}")
    metrics["_contamination"] = {
        "safe_n": len(safe_idx), "false_pos": len(fp),
        "fp_rate": len(fp) / max(1, len(safe_idx)),
        "contam_fp": m_fp, "contam_correct": m_tp,
    }

    # ---- 误判归因：模型到底看到了什么 ----
    if args.explain:
        print(f"\n=== 误判归因（前 {args.explain} 个）===")
        errs = [i for i in range(len(rows)) if nb_gt[i] != y_true[i]]
        for i in errs[: args.explain]:
            model = models[folds[i]]
            print(f"[{y_true[i]}→{nb_gt[i]}] {rows[i]['file']} p_sol={nb_p_gt[i]:.3f} "
                  f"contam={contam[i]:.3f}")
            print(f"  gt : {gt[i]}")
            for w, g, cs, cl in attribute(model, norm_variants(gt[i])[0]):
                print(f"    {w:+.2f}  {g!r:10s} safe_cnt={cs:<3d} sol_cnt={cl}")
        print(f"共 {len(errs)} 个误判（假阳 "
              f"{sum(1 for i in errs if y_true[i]=='safe')} / 假阴 "
              f"{sum(1 for i in errs if y_true[i]=='solicit')}）")

    # ---- 落盘 ----
    report = {
        "file": str(path), "tag": args.tag, "samples": len(rows),
        "folds": args.folds, "seed": args.seed, "fold_sizes": fold_sizes,
        "asr_file": str(asr_path) if asr is not None else None,
        "metrics": metrics, "attribution": metrics["_attribution"],
        "contamination": metrics["_contamination"],
        "asr_attribution": metrics.get("_asr_attribution"),
        "rule_survival": metrics.get("_rule_survival"),
        "per_sample": [
            {"file": r["file"], "label": y_true[i], "variant": variant[i],
             "p_solicit_nb": round(nb_p_gt[i], 4),
             "contam": round(contam[i], 4),
             "pred": {k: pred[k][i] for k in pred}}
            for i, r in enumerate(rows)
        ],
    }
    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nout={args.out} bytes={Path(args.out).stat().st_size}")


if __name__ == "__main__":
    main()
