#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
M4-2 语音转写：faster-whisper 在本机 CPU 上的边缘推理实测

为什么是 faster-whisper 而不是 openai-whisper：
  openai-whisper 依赖 PyTorch（装完约 2.5GB），faster-whisper 用 CTranslate2 做推理，
  全套约 200MB，CPU 上快 4 倍左右。**这里要的是"本机能不能跑"，不是"模型多强"。**

一个必须知道的坑（实测踩到的）：
  faster_whisper 1.2.1 + 新版 PyAV（av>=16）不兼容，直接 `transcribe("x.wav")` 会抛
  `TypeError: open() got an unexpected keyword argument 'metadata_errors'`。
  解法：**自己用标准库 wave 读成 float32 ndarray 再传进去**，绕过 PyAV 解码。
  这样还顺带省掉一个依赖、并且强制校验 16k/单声道/16bit 三个前提。

CER 直接复用 ocr_vision.py 里的三档归一化，保证图文声三个模态用同一把尺子量。

用法：
    ./.venv/bin/python asr_transcribe.py --model tiny --limit 3    # 先验链路
    ./.venv/bin/python asr_transcribe.py --model small             # 全量
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import time
import wave
from pathlib import Path

import numpy as np
from faster_whisper import WhisperModel

from ocr_vision import cer, norm          # 同一把尺子：raw / nospace / alnum

SR = 16000
_DIGIT = re.compile(r"\d")

# 繁体专有字白名单：只收简体里不存在的字，命中即"输出成了繁体"。
# 不追求完备（完备要 opencc），这里只要能给出一个可比的比率。
_TRAD = set("後發倉嗎這個們單號開點說買賣裡價錢轉帳運顏霧麥擺幾時會業電車頭網聯貨稱託務"
            "實際體驗統級處應該關數據標準確認誤錯錢銀髮貨訂單退換條款問題")


def load_wav(path: Path) -> np.ndarray:
    """读 16k 单声道 16bit PCM 成 [-1,1] float32。格式不对就直接报错，不静默转换。"""
    if not path.exists():
        raise SystemExit(f"缺少音频 {path}。检查 manifest_audio.tsv 的 filename 列（应带 .wav）")
    with wave.open(str(path), "rb") as w:
        sr, ch, sw = w.getframerate(), w.getnchannels(), w.getsampwidth()
        if (sr, ch, sw) != (SR, 1, 2):
            raise SystemExit(f"{path.name} 格式是 {sr}Hz/{ch}ch/{sw*8}bit，需要 {SR}Hz/1ch/16bit")
        raw = w.readframes(w.getnframes())
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--model", default="small", help="tiny/base/small/medium/large-v3")
    ap.add_argument("--compute-type", default="int8", help="CPU 上 int8 最快；float32 最慢")
    ap.add_argument("--device", choices=["cpu", "mps"], default="cpu",
                    help="ctranslate2 4.9.3 起有实验性 MPS 后端，可用于 CPU/GPU 对照")
    ap.add_argument("--prompt", default="",
                    help='initial_prompt，如「以下是普通话的句子。」把输出拉回简体')
    ap.add_argument("--beam", type=int, default=5)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--lang", default="zh")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    data = Path(args.data)
    man = data / "manifest_audio.tsv"
    if not man.exists():
        raise SystemExit(f"找不到 {man}，先跑 gen_audio.py")

    rows = []
    for line in man.read_text(encoding="utf-8").splitlines()[1:]:
        p = line.split("\t")
        if len(p) < 4:
            raise SystemExit("manifest_audio.tsv 列数不对")
        rows.append((p[0], p[1], p[2], p[3]))
    if args.limit:
        if args.limit > len(rows):
            print(f"注意：--limit {args.limit}，但 manifest 只有 {len(rows)} 条"
                  f"（是不是还没跑全量 gen_audio.py？）", flush=True)
        rows = rows[: args.limit]

    t0 = time.perf_counter()
    try:
        model = WhisperModel(args.model, device=args.device, compute_type=args.compute_type)
    except Exception as exc:            # MPS 是实验性的，初始化失败要能退回，不能中断整批
        if args.device == "cpu":
            raise
        print(f"device={args.device} 初始化失败，退回 cpu：{exc}", flush=True)
        args.device = "cpu"
        model = WhisperModel(args.model, device="cpu", compute_type=args.compute_type)
    load_s = time.perf_counter() - t0

    out = Path(args.out) if args.out else data / f"asr_{args.model}.jsonl"
    records, times, secs = [], [], []
    bucket = {"raw": [], "nospace": [], "alnum": []}

    for i, (name, label, store, text) in enumerate(rows, 1):
        gt = f"{store} {text}"          # 和 OCR 的真值同构：店名 + 对话
        audio = load_wav(data / "audio" / name)
        t1 = time.perf_counter()
        segs, info = model.transcribe(
            audio, language=args.lang, beam_size=args.beam, vad_filter=False,
            condition_on_previous_text=False, initial_prompt=args.prompt or None)
        hyp = "".join(s.text for s in segs).strip()
        ms = (time.perf_counter() - t1) * 1000.0

        m = {k: cer(norm(gt, k), norm(hyp, k)) for k in bucket}
        for k in bucket:
            bucket[k].append(m[k])
        times.append(ms)
        secs.append(len(audio) / SR)
        records.append({
            "file": name, "label": label, "gt": gt, "asr": hyp,
            "cer_raw": round(m["raw"], 4),
            "cer_nospace": round(m["nospace"], 4),
            "cer_alnum": round(m["alnum"], 4),
            "ms": round(ms, 1), "secs": round(len(audio) / SR, 2),
        })
        if i % 25 == 0:
            print(f"  ... {i}/{len(rows)}", flush=True)

    out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
                   encoding="utf-8")

    warm = times[1:] or times
    srt = sorted(warm)
    p95 = srt[min(len(srt) - 1, int(len(srt) * 0.95))]
    rtf = sum(times) / 1000.0 / max(1e-9, sum(secs))     # 实时率：越小越快
    exact = sum(1 for r in records if r["cer_alnum"] == 0) / len(records)

    print(f"model={args.model} device={args.device} compute={args.compute_type} "
          f"beam={args.beam} prompt={bool(args.prompt)} files={len(records)} load_s={load_s:.1f}")
    print(f"cer_raw={statistics.mean(bucket['raw']):.4f} "
          f"cer_nospace={statistics.mean(bucket['nospace']):.4f} "
          f"cer_alnum={statistics.mean(bucket['alnum']):.4f}   <- 真错字看这个")
    print(f"exact_match_alnum={exact:.2%}")
    print(f"ms_median={statistics.median(warm):.0f} (warm) ms_p95={p95:.0f} "
          f"ms_first={times[0]:.0f} ms_total={sum(times)/1000:.1f}s")
    print(f"audio_total={sum(secs):.0f}s rtf={rtf:.3f} "
          f"(rtf<1 表示比实时快 {1/max(1e-9,rtf):.1f} 倍)")

    # 数字去哪了：M4 的核心观察点
    gt_d = [r for r in records if _DIGIT.search(r["gt"])]
    asr_d = [r for r in gt_d if _DIGIT.search(r["asr"])]
    print(f"真值含数字={len(gt_d)}  ASR 后仍含数字={len(asr_d)}  "
          f"保留率={len(asr_d)/max(1,len(gt_d)):.2%}")
    for r in gt_d[:3]:
        print(f"  [数字] {r['file']}")
        print(f"    gt : {r['gt']}")
        print(f"    asr: {r['asr']}")

    # 繁体字占比：Whisper 的 zh 默认倾向输出繁体，会把"认错字"和"字形选错"混在一起
    trad_n = sum(1 for r in records for ch in r["asr"] if ch in _TRAD)
    trad_all = sum(len(r["asr"]) for r in records)
    print(f"繁体字占比={trad_n/max(1,trad_all):.2%}（白名单法，是下界）"
          f"  → 加 --prompt 后应显著下降")

    worst = sorted(records, key=lambda r: -r["cer_alnum"])[:5]
    print("worst 5:")
    for r in worst:
        print(f"  cer_alnum={r['cer_alnum']:.3f} {r['file']}")
        print(f"    gt : {r['gt']}")
        print(f"    asr: {r['asr']}")
    print(f"out={out} lines={len(records)}")


if __name__ == "__main__":
    main()
