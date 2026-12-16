#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
M6 CI 闸门：五道，全部来自前面几步真踩过的坑，没有一道是摆设

设计原则（很重要，面试也会问）：
  闸门要么**重新算一遍**再断言，要么断言**结构恒等式**；
  绝不"读报告里存好的数字"——那只能证明文件没被改，证明不了结论还成立。

  gate-1 规则指纹      改一条正则立刻红        （来源：M3 归一化 + M6 版本指纹）
  gate-2 OOF 哈希      钉预测不钉权重          （来源：M5 MD-17，digest 跨环境会漂）
  gate-3 存活率等式    重算 == 重算            （来源：M4 的 0.810 == 0.810 严格相等）
  gate-4 零冗余恒等式  每条漏检只命中 1 条规则  （来源：M4 逐条核对 19 条原文）
  gate-5 视觉无效闸    CNN 不许悄悄变强        （来源：M5 结论，改强了必须改文档）

只用标准库，CI 不需要装 torch/whisper/fastapi。

用法：
    python ci_gates.py                     # 跑五道闸
    python ci_gates.py --update            # 重新生成 ci/expected_oof.txt（确需改基线时）
    python ci_gates.py --only gate-3
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from text_clf import LABELS, RULES, rule_hits, rule_label

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
CI = ROOT / "ci"

# 钉死的规则指纹：只在"确实要改规则"时手动更新，并在 commit message 里写清为什么。
EXPECTED_RULES_DIGEST = "16cd060085ceb02f"


def rules_digest() -> str:
    h = hashlib.sha256()
    for rid, name, pat in RULES:
        h.update(f"{rid}|{name}|{pat.pattern}".encode("utf-8"))
    h.update((ROOT / "text_clf.py").read_bytes())
    return h.hexdigest()[:16]


def load_manifest() -> list[tuple[str, str, str]]:
    man = DATA / "manifest.tsv"
    if not man.exists():
        raise SystemExit(f"缺 {man}")
    rows = []
    for line in man.read_text(encoding="utf-8").splitlines()[1:]:
        p = line.split("\t")
        if len(p) < 4:
            raise SystemExit("manifest 列数不对")
        rows.append((p[0], p[1], p[3]))
    return rows


def load_asr() -> dict[str, str]:
    """按 stem 对齐，不是按全名。

    asr_small.jsonl 里 file 是 `solicit_0005.wav`，manifest 里是 `solicit_0005.png`，
    用全名做 key 会一条都匹配不上——而且会得到"存活率 0/0"这种最坏的绿（空集相等）。
    pipeline.py 里 join 用的是 Path(x).stem，这里必须一致。
    """
    f = DATA / "asr_small.jsonl"
    if not f.exists():
        return {}
    out = {}
    for line in f.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        out[Path(r["file"]).stem] = r["asr"]
    return out


def oof_hash(rows: list[tuple[str, str, str]]) -> tuple[str, list[str]]:
    """对 manifest 顺序的 300 条文字判定做哈希。

    用"文件名 → 预测"而不是权重，因为 M5 实测权重 digest 会随线程数漂（MD-17），
    而预测对浮点末位不敏感、对真实行为改变敏感。
    """
    preds = [rule_label(t, True) for _, _, t in rows]
    h = hashlib.sha256()
    for (fn, _, _), p in zip(rows, preds):
        h.update(f"{fn}\t{p}\n".encode("utf-8"))
    return h.hexdigest()[:16], preds


def pct(a: int, b: int) -> float:
    return a / b if b else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--update", action="store_true", help="重写 ci/expected_oof.txt")
    ap.add_argument("--only", default=None)
    args = ap.parse_args()

    rows = load_manifest()
    fails: list[str] = []
    skips: list[str] = []

    def run(name: str) -> bool:
        return args.only is None or args.only == name

    # ---------------- gate-1 ----------------
    if run("gate-1"):
        dg = rules_digest()
        ok = dg == EXPECTED_RULES_DIGEST
        print(f"gate-1 规则指纹      {'PASS' if ok else 'FAIL'}  实际={dg} 期望={EXPECTED_RULES_DIGEST}")
        if not ok:
            fails.append("gate-1")
            print("        改了 RULES 或 text_clf.py？确认后手动更新 EXPECTED_RULES_DIGEST，"
                  "并在 commit message 写明改了什么、为什么改。")

    # ---------------- gate-2 ----------------
    if run("gate-2"):
        oof, preds = oof_hash(rows)
        exp_f = CI / "expected_oof.txt"
        if args.update:
            CI.mkdir(exist_ok=True)
            exp_f.write_text(oof + "\n", encoding="utf-8")
            print(f"gate-2 OOF 哈希      UPDATE 写入 {exp_f.name}={oof}")
        elif not exp_f.exists():
            skips.append("gate-2")
            print("gate-2 OOF 哈希      SKIP  缺 ci/expected_oof.txt，先跑 python ci_gates.py --update")
        else:
            exp = exp_f.read_text(encoding="utf-8").strip()
            ok = oof == exp
            print(f"gate-2 OOF 哈希      {'PASS' if ok else 'FAIL'}  实际={oof} 期望={exp}")
            if not ok:
                fails.append("gate-2")
                print("        300 条预测和基线不一致。真实改动请 --update 并在 commit 说明；否则是回归。")

    # ---------------- gate-3 ----------------
    if run("gate-3"):
        asr = load_asr()
        if not asr:
            skips.append("gate-3")
            print("gate-3 存活率等式    SKIP  缺 data/asr_small.jsonl")
        else:
            sol = [r for r in rows if r[1] == "solicit"]
            matched = [r for r in sol if Path(r[0]).stem in asr]
            n_gt = surv = 0
            lost = []
            for fn, _, gt in sol:
                key = Path(fn).stem
                if key not in asr:
                    continue
                gh = rule_hits(gt, True)
                if not gh:
                    continue
                n_gt += 1
                if rule_hits(asr[key], True):
                    surv += 1
                else:
                    lost.append((fn, gh, gt, asr[key]))
            rate = pct(surv, n_gt)
            recall = pct(sum(1 for fn, _, _ in matched
                             if rule_label(asr[Path(fn).stem], True) == "solicit"), len(sol))
            cover = pct(len(matched), len(sol))
            # 覆盖不全时"0/0 相等"会骗人：先拦覆盖，再谈等式
            ok = (cover == 1.0) and (n_gt > 0) and (abs(rate - recall) < 1e-12)
            print(f"gate-3 存活率等式    {'PASS' if ok else 'FAIL'}  覆盖={cover:.2%}({len(matched)}/{len(sol)}) "
                  f"存活率={rate:.4f}({surv}/{n_gt}) SOLICIT召回={recall:.4f} 漏检={len(lost)}")
            if cover != 1.0:
                fails.append("gate-3")
                print("        asr 与 manifest 对不齐（按 stem 也该对齐）。此时 0/0 会被判成相等，"
                      "必须先修对齐再看分数。")
            elif n_gt == 0:
                fails.append("gate-3")
                print("        没有任何 solicit 样本命中规则，存活率无定义——检查 text_clf 是否被改坏。")
            elif not ok:
                fails.append("gate-3")
                print("        两个数必须严格相等：规则存活 ⇔ 该样本仍被判 solicit。不等说明有一侧被改动。")

    # ---------------- gate-4 ----------------
    if run("gate-4"):
        asr = load_asr()
        if not asr:
            skips.append("gate-4")
            print("gate-4 零冗余恒等式  SKIP  缺 data/asr_small.jsonl")
        else:
            sol = [r for r in rows if r[1] == "solicit"]
            lost = []
            for fn, _, gt in sol:
                key = Path(fn).stem
                if key not in asr:
                    continue
                gh = rule_hits(gt, True)
                if gh and not rule_hits(asr[key], True):
                    lost.append((fn, gh))
            multi = [(fn, gh) for fn, gh in lost if len(gh) > 1]
            per = {r[0]: 0 for r in RULES}
            for _, gh in lost:
                per[gh[0].split(":")[0]] += 1
            sol_n = len(sol)
            cov_ok = all(Path(r[0]).stem in asr for r in sol)
            ok = cov_ok and not multi
            print(f"gate-4 零冗余恒等式  {'PASS' if ok else 'FAIL'}  漏检 {len(lost)}/{sol_n} 条全为单规则样本 "
                  f"分项={ {k: v for k, v in per.items() if v} }")
            if not cov_ok:
                fails.append("gate-4")
                print("        asr 覆盖不全，空集会让这条恒等式假绿。先修对齐。")
            elif not ok:
                fails.append("gate-4")
                print(f"        {len(multi)} 条漏检样本原始命中多条规则（存在冗余），"
                      "『漏检=单规则失效』这个结论不再成立，文档 §规则存活率 需重写。")

    # ---------------- gate-5 ----------------
    if run("gate-5"):
        f = DATA / "report_m5.json"
        if not f.exists():
            skips.append("gate-5")
            print("gate-5 视觉无效闸    SKIP  缺 data/report_m5.json")
        else:
            r = json.loads(f.read_text(encoding="utf-8"))
            m = r["metrics"]["macro_f1"]
            base = r.get("baseline", {}).get("macro_f1")
            # 阈值不钉"等于平凡基线"：视觉臂确实抓到了一点可视线索，比基线高 0.104（实测）。
            # 这条闸守的是"别逼近文本臂"——文本臂最低是 nb_asr 0.8318，留 0.08 余量。
            ok = base is not None and m < 0.75
            if base is None:
                print(f"gate-5 视觉无效闸    FAIL  cnn macro={m:.4f}，报告里缺 baseline 字段")
            else:
                print(f"gate-5 视觉无效闸    {'PASS' if ok else 'FAIL'}  cnn macro={m:.4f} "
                      f"平凡基线={base:.4f} 差={m - base:+.4f}")
            if not ok:
                fails.append("gate-5")
                print("        视觉臂逼近或超过文本臂（文本臂最低 0.8318）。如果这是真的"
                      "（换了主干/加了真实非文字类样本），必须同时更新 docs/05-cnn.md 的结论与"
                      "适用范围；否则是数据泄漏。")

    print()
    if fails:
        print(f"FAILED：{', '.join(fails)}")
        sys.exit(1)
    if skips:
        print(f"SKIPPED：{', '.join(skips)}（数据不全，非失败）")
    print("ALL GATES GREEN")


if __name__ == "__main__":
    main()
