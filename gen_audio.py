#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
M4-1 语音数据：用 macOS 内置 `say` 合成「商家-买家」对话音频

为什么用 `say` 而不是云 TTS：
  1. 零账号、零费用、零网络 —— 和 Vision 走同一条「终端即算力」的路线；
  2. 中文音色系统自带（Tingting，zh_CN），不用下模型；
  3. **合成即真值**：文本是什么，音频就该是什么，ASR 的 CER 不需要人工标注。

三个刻意保留的难点（对应 M2 里 30% 降质的角色）：
  - 语速分层：30% 的样本加快语速（模拟急促口播），看 ASR 的 CER 会不会跳；
  - 变体写法原样送进 TTS：`加 v：shop6688` 会被念成「加 v shop 六六八八」；
  - 数字原样送进 TTS：`满 199 减 20` 会被念成「满一百九十九减二十」。
    —— 第二、三条是 M4 的核心观察点，不是 bug，是**语音模态的固有变形**。

产出：
  data/audio/<name>.wav   16kHz 单声道 16bit PCM（ASR 的通用输入格式）
  data/manifest_audio.tsv filename \t label \t store \t text \t rate \t secs

用法：
    ./.venv/bin/python gen_audio.py --limit 3     # 先跑 3 条，验证 say/afconvert 通
    ./.venv/bin/python gen_audio.py               # 全量 300 条
"""
from __future__ import annotations

import argparse
import hashlib
import statistics
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path

SR = 16000          # ASR 标准采样率
RATE_BASE = 190     # say 的默认语速（词/分）。中文在这个值附近最自然。
RATE_FAST = 215     # 加快 13%，模拟急促口播


def pick_voice(prefer: str | None) -> str:
    """挑一个中文音色。系统缺中文音色是真实存在的情况，必须报错而不是静默降级。"""
    out = subprocess.run(["say", "-v", "?"], capture_output=True, text=True, check=True).stdout
    rows = []
    for line in out.splitlines():
        parts = line.split()
        if len(parts) < 2:
            continue
        name = parts[0]
        loc = parts[1]
        if loc.replace("-", "_").startswith("zh_CN"):
            rows.append((name, loc))
    if prefer:
        names = [n for n, _ in rows]
        if prefer not in names:
            raise SystemExit(
                f"系统里没有音色 {prefer}。可用的 zh_CN 音色：{names or '（无）'}"
            )
        return prefer
    if not rows:
        raise SystemExit(
            "系统里没有中文（zh_CN）音色，`say` 念不了中文。\n"
            "修法：系统设置 → 辅助功能 → 朗读内容 → 系统声音 → 管理声音 → 中文（中国大陆）→ 下载 Tingting。\n"
            "装完用 `say -v '?' | grep zh_CN` 确认能看到。"
        )
    names = [n for n, _ in rows]
    for fav in ("Tingting", "Li-mu", "Yu-shu"):
        if fav in names:
            return fav
    return names[0]


def synth(text: str, voice: str, rate: int, wav_path: Path) -> float:
    """合成一条。返回秒数。aiff→wav 用 afconvert（系统自带，不引入 ffmpeg）。"""
    with tempfile.NamedTemporaryFile(suffix=".aiff", delete=True) as tmp:
        subprocess.run(
            ["say", "-v", voice, "-r", str(rate), "-o", tmp.name, text],
            check=True, capture_output=True,
        )
        subprocess.run(
            ["afconvert", "-f", "WAVE", "-d", f"LEI16@{SR}", "-c", "1", tmp.name, str(wav_path)],
            check=True, capture_output=True,
        )
    with wave.open(str(wav_path), "rb") as wf:
        return wf.getnframes() / wf.getframerate()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--voice", default=None, help="指定音色，默认取第一个 zh_CN")
    ap.add_argument("--rate-base", type=int, default=RATE_BASE)
    ap.add_argument("--fast-ratio", type=float, default=0.3, help="语速加快的样本比例")
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 条，用来验证链路")
    args = ap.parse_args()

    if sys.platform != "darwin":
        raise SystemExit("`say` / `afconvert` 只有 macOS 有。请在 Mac 上跑。")

    data = Path(args.data)
    manifest = data / "manifest.tsv"
    if not manifest.exists():
        raise SystemExit(f"找不到 {manifest}，先跑 gen_images.py")

    out_dir = data / "audio"
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.wav"):
        old.unlink()

    voice = pick_voice(args.voice)
    rows = []
    for line in manifest.read_text(encoding="utf-8").splitlines()[1:]:
        p = line.split("\t")
        if len(p) < 4:
            raise SystemExit("manifest 还是旧的 3 列格式，先重跑 gen_images.py")
        rows.append((p[0], p[1], p[2], p[3]))
    if args.limit:
        rows = rows[: args.limit]

    # 语速分层：用文件名哈希决定，保证可复现（不用 random，避免和 M1 的种子流纠缠）
    def is_fast(name: str) -> bool:
        h = int(hashlib.sha256(name.encode()).hexdigest()[:8], 16)
        return (h % 1000) / 1000.0 < args.fast_ratio

    records, secs, times = [], [], []
    for i, (name, label, store, text) in enumerate(rows, 1):
        rate = RATE_FAST if is_fast(name) else args.rate_base
        wav = out_dir / (Path(name).stem + ".wav")
        t0 = time.perf_counter()
        dur = synth(f"{store} {text}", voice, rate, wav)
        ms = (time.perf_counter() - t0) * 1000.0
        times.append(ms)
        secs.append(dur)
        records.append((wav.name, label, store, text, rate, round(dur, 3)))
        if i % 25 == 0:
            print(f"  ... {i}/{len(rows)}", flush=True)

    with (data / "manifest_audio.tsv").open("w", encoding="utf-8") as f:
        f.write("filename\tlabel\tstore\ttext\trate\tsecs\n")
        for r in records:
            f.write("\t".join(str(x) for x in r) + "\n")

    h = hashlib.sha256()
    for p in sorted(out_dir.glob("*.wav")):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    total_bytes = sum(p.stat().st_size for p in out_dir.glob("*.wav"))
    fast_n = sum(1 for r in records if r[4] == RATE_FAST)

    print(f"samples={len(records)} voice={voice} sr={SR} ch=1 rate_base={args.rate_base}")
    print(f"fast={fast_n}/{len(records)} ({fast_n/max(1,len(records)):.1%})")
    print(f"digest={h.hexdigest()[:16]}")
    print(f"secs_min={min(secs):.2f} secs_max={max(secs):.2f} secs_mean={statistics.mean(secs):.2f} "
          f"secs_total={sum(secs):.0f}")
    print(f"tts_ms_median={statistics.median(times[1:] or times):.0f} "
          f"tts_ms_total={sum(times)/1000:.1f}s bytes_total={total_bytes}")
    print(f"out={out_dir} manifest={data / 'manifest_audio.tsv'} lines={len(records)+1}")
    print("first: " + "\t".join(str(x) for x in records[0]))


if __name__ == "__main__":
    main()
