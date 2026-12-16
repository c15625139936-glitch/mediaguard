#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
M2 附：OCR 错字 taxonomy —— 把 CER 这个"标量"拆成"具体错在哪"

CER = 0.0011 告诉你"很小"，但不告诉你"错的是什么、能不能修、修了算不算作弊"。
这个脚本做三件事：

1. 逐条对齐（difflib），把编辑操作分成 替换 / 删除 / 插入 三类，各自计数；
2. 列出最高频的具体字符对（例如「减 → 減」），让你看清是"一个字重复错"还是"到处错"；
3. 反事实诊断：假设把最高频那一对字符归一，还剩几条样本有错。
   —— 这一步**只用于判断病因**，不能当作修复方案。在测试集上学一个字符映射再宣布 CER 归零，
      本质是从答案里抄答案，和 ShopGuard 的 D-02 同源作弊同性质。

用法：
  ./.venv/bin/python diag_ocr.py
  ./.venv/bin/python diag_ocr.py --file data/ocr_fast.jsonl
"""
from __future__ import annotations

import argparse
import difflib
import json
import re
import sys
from collections import Counter

# 与 ocr_vision.py 的 alnum 归一化保持一致：先去掉空格与标点，只比"字"
_KEEP = re.compile(r"[\u4e00-\u9fff0-9A-Za-z%]")


def alnum(s: str) -> str:
    return "".join(_KEEP.findall(s))


def ops(gt: str, hyp: str):
    sm = difflib.SequenceMatcher(None, gt, hyp, autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        yield tag, gt[i1:i2], hyp[j1:j2]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default="data/ocr_accurate.jsonl")
    ap.add_argument("--top", type=int, default=15)
    args = ap.parse_args()

    try:
        lines = open(args.file, encoding="utf-8").read().splitlines()
    except FileNotFoundError:
        sys.exit(f"找不到 {args.file}，先跑 ocr_vision.py")

    rep, dele, ins = Counter(), Counter(), Counter()
    records, bad, n = [], 0, 0
    for line in lines:
        if not line.strip():
            continue
        r = json.loads(line)
        n += 1
        gt, hyp = alnum(r["gt"]), alnum(r["ocr"])
        records.append((r["file"], gt, hyp))
        if gt == hyp:
            continue
        bad += 1
        for tag, g, h in ops(gt, hyp):
            if tag == "replace":
                rep[(g, h)] += 1
            elif tag == "delete":
                dele[g] += 1
            elif tag == "insert":
                ins[h] += 1

    print(f"file={args.file}")
    print(f"samples={n} with_any_err={bad} rate={bad / max(1, n):.2%}")
    print(f"edits_total={sum(rep.values()) + sum(dele.values()) + sum(ins.values())}")

    print("\ntop replace（真值 → OCR）:")
    for (g, h), c in rep.most_common(args.top):
        print(f"  {c:4d}  {g!r} -> {h!r}   (长 {len(g)}→{len(h)})")

    print("\ntop delete（真值有、OCR 漏）:")
    for g, c in dele.most_common(args.top):
        print(f"  {c:4d}  {g!r}")

    print("\ntop insert（OCR 多出）:")
    for h, c in ins.most_common(args.top):
        print(f"  {c:4d}  {h!r}")

    # 单字替换单独看：简繁混淆、形近字混淆都在这一类
    single = {k: v for k, v in rep.items() if len(k[0]) == 1 and len(k[1]) == 1}
    if single:
        print("\n单字替换明细（简繁/形近混淆都在这里）:")
        for (g, h), c in sorted(single.items(), key=lambda kv: -kv[1])[:args.top]:
            print(f"  {c:4d}  {g} -> {h}")

    # 反事实诊断：只回答"病因是不是单点"
    if rep:
        (g0, h0), c0 = rep.most_common(1)[0]
        if len(g0) == 1 and len(h0) == 1:
            table = str.maketrans({h0: g0})
            left = 0
            for name, gt, hyp in records:
                if gt != hyp.translate(table):
                    left += 1
            print(f"\n反事实诊断（不作为修复方案）:")
            print(f"  若把 {h0!r} 归一为 {g0!r}（命中 {c0} 次）：")
            print(f"  仍有错的样本 {left}/{n} = {left / max(1, n):.2%}"
                  f"（当前 {bad}/{n} = {bad / max(1, n):.2%}）")

    print("\n判定口径：")
    print("  若 with_any_err 低、且 top replace 集中在少数单字 → 这是「字形混淆」，可用外生字典修；")
    print("  若 edits 分散在大量不同字符 → 这是「识别能力不足」，只能换模型或改画质，不能靠映射修。")


if __name__ == "__main__":
    main()
