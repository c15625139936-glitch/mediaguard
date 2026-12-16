#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
M2：用 macOS 原生 Vision 做 OCR —— 边缘推理基线

为什么不用 tesseract：
  1. Vision 的中文识别质量高一个档，不会把「威 信」认成「威 倍」这种；
  2. Vision 默认走 Apple Silicon 的 Neural Engine / GPU，**这就是"边缘推理"的实测样本**，
     也是考纲里「终端/边缘实时推理」那条唯一能拿数字的地方；
  3. 零额外安装（tesseract 要 brew + 中文语言包 + 环境变量）。

产出：
  data/ocr.jsonl  每张图一行：文件名、标签、真值、OCR 文本、CER、耗时
  终端摘要：平均 CER、完全匹配率、中位耗时、P95、最差样本

用法：
  ./.venv/bin/python ocr_vision.py --limit 3      # 先跑 3 张，验证 API 通
  ./.venv/bin/python ocr_vision.py               # 全量 300 张
  ./.venv/bin/python ocr_vision.py --level fast   # 换 fast 档做速度/精度对照
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import time
from pathlib import Path

LANGS_DEFAULT = "zh-Hans,en-US"


# ---------------- Vision 绑定 ----------------

def load_vision():
    try:
        import Vision
        from Foundation import NSURL
    except ImportError as exc:            # pyobjc 没装
        raise SystemExit(
            "缺少 pyobjc。装它：\n"
            "  uv pip install pyobjc-framework-Vision --python .venv/bin/python\n"
            f"原始错误：{exc}"
        )
    return Vision, NSURL


def build_request(Vision, level: str, langs: list[str]):
    req = Vision.VNRecognizeTextRequest.alloc().init()
    req.setRecognitionLevel_(
        Vision.VNRequestTextRecognitionLevelAccurate
        if level == "accurate"
        else Vision.VNRequestTextRecognitionLevelFast
    )
    req.setRecognitionLanguages_(langs)
    req.setUsesLanguageCorrection_(True)
    return req


def ocr_once(Vision, NSURL, path: Path, level: str, langs: list[str]) -> str:
    url = NSURL.fileURLWithPath_(str(path))
    handler = Vision.VNImageRequestHandler.alloc().initWithURL_options_(url, {})
    req = build_request(Vision, level, langs)
    ok, err = handler.performRequests_error_([req], None)
    if not ok:
        raise RuntimeError(f"{path.name} OCR 失败：{err}")
    obs = list(req.results() or [])
    # Vision 的坐标系原点在左下，y 越大越靠上；按"上→下、左→右"读。
    # boundingBox 在不同 pyobjc 版本上可能是 CGRect 结构体或普通元组，这里做兼容。
    def _pos(o):
        try:
            bb = o.boundingBox()
            return (float(bb.origin.y), float(bb.origin.x))
        except Exception:
            try:
                bb = o.boundingBox()
                return (float(bb[1]), float(bb[0]))
            except Exception:
                return (0.0, 0.0)

    try:
        obs.sort(key=lambda o: (-_pos(o)[0], _pos(o)[1]))
    except Exception:
        pass   # 排序失败不影响识别，只是阅读顺序可能乱
    lines = []
    for o in obs:
        cands = o.topCandidates_(1)
        if len(cands):
            lines.append(str(cands[0].string()))
    return " ".join(lines)


# ---------------- 指标 ----------------

def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(gt: str, hyp: str) -> float:
    return levenshtein(gt, hyp) / max(1, len(gt))


# ---- 三档归一化：把"模型认错"和"评估口径错"分开 ----
# raw     : 原样比较（含空格、标点、换行差异）
# nospace : 去掉所有空白（OCR 常在换行/词间多插空格）
# alnum   : 只保留汉字/数字/字母/百分号（去掉标点与空白）
# 结论：raw 高不代表模型差，先看 alnum 才知道真错字有多少。
_KEEP = re.compile(r"[\u4e00-\u9fff0-9A-Za-z%]")


def no_space(s: str) -> str:
    return "".join(s.split())


def alnum_only(s: str) -> str:
    return "".join(_KEEP.findall(s))


def norm(s: str, mode: str) -> str:
    return s if mode == "raw" else (no_space(s) if mode == "nospace" else alnum_only(s))


# ---------------- 主流程 ----------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--level", choices=["accurate", "fast"], default="accurate")
    ap.add_argument("--langs", default=LANGS_DEFAULT)
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 张，用来验证 API")
    args = ap.parse_args()

    Vision, NSURL = load_vision()
    data = Path(args.data)
    manifest = data / "manifest.tsv"
    if not manifest.exists():
        raise SystemExit(f"找不到 {manifest}，先跑 gen_images.py")

    rows = []
    for line in manifest.read_text(encoding="utf-8").splitlines()[1:]:
        parts = line.split("\t")
        if len(parts) < 4:
            raise SystemExit(
                "manifest 还是旧的 3 列格式（缺店名），先重跑一次 gen_images.py"
            )
        name, label, store, text = parts[0], parts[1], parts[2], parts[3]
        # 店名画在图顶栏，OCR 必然读到，所以它是真值的一部分。
        # 早期版本漏了它，导致 CER 虚高——这是"假红"，不是模型错。
        rows.append((name, label, f"{store} {text}"))
    if args.limit:
        rows = rows[: args.limit]

    langs = [s.strip() for s in args.langs.split(",") if s.strip()]
    out_path = data / f"ocr_{args.level}.jsonl"
    records, times = [], []
    bucket = {"raw": [], "nospace": [], "alnum": []}

    for i, (name, label, gt) in enumerate(rows, 1):
        img = data / "images" / name
        t0 = time.perf_counter()
        hyp = ocr_once(Vision, NSURL, img, args.level, langs)
        ms = (time.perf_counter() - t0) * 1000.0

        m = {k: cer(norm(gt, k), norm(hyp, k)) for k in bucket}
        times.append(ms)
        for k in bucket:
            bucket[k].append(m[k])
        records.append({
            "file": name, "label": label, "gt": gt, "ocr": hyp,
            "cer_raw": round(m["raw"], 4),
            "cer_nospace": round(m["nospace"], 4),
            "cer_alnum": round(m["alnum"], 4),
            "ms": round(ms, 1),
        })
        if i % 25 == 0:
            print(f"  ... {i}/{len(rows)}", flush=True)

    out_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
        encoding="utf-8",
    )

    times_sorted = sorted(times)
    p95 = times_sorted[min(len(times_sorted) - 1, int(len(times_sorted) * 0.95))]
    exact_alnum = sum(1 for r in records if r["cer_alnum"] == 0) / len(records)
    warm = times[1:] or times          # 去掉第一张（含框架/模型加载）

    print(f"level={args.level} langs={args.langs} images={len(records)}")
    print(f"cer_raw={statistics.mean(bucket['raw']):.4f} "
          f"cer_nospace={statistics.mean(bucket['nospace']):.4f} "
          f"cer_alnum={statistics.mean(bucket['alnum']):.4f}   <- 真错字看这个")
    print(f"exact_match_alnum={exact_alnum:.2%}")
    print(f"ms_median={statistics.median(warm):.1f} (warm) "
          f"ms_p95={p95:.1f} ms_first={times[0]:.1f} ms_total={sum(times)/1000:.1f}s")
    print(f"out={out_path} lines={len(records)}")

    worst = sorted(records, key=lambda r: -r["cer_alnum"])[:5]
    print("worst 5:")
    for r in worst:
        print(f"  cer_alnum={r['cer_alnum']:.3f} cer_raw={r['cer_raw']:.3f} {r['file']}")
        print(f"    gt : {r['gt']}")
        print(f"    ocr: {r['ocr']}")


if __name__ == "__main__":
    main()
