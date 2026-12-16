#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
M6 服务化：把 rule_norm 这条唯一合格的臂包成 HTTP 服务

设计上的三个硬约束（都是前面几步踩出来的，不是拍脑袋）：

1. 平台绑定必须显式化。
   文字通道（rule_norm）纯 Python，哪儿都能跑；图像通道依赖 macOS Vision 框架，
   Linux/CI 上根本没有。所以三条路由分开：/review 永远可用，/review_image 在非
   Darwin 上返回 501 + 原因，而不是静默降级或假装成功。

2. 版本指纹必须可断言。
   /health 返回 rules_digest（RULES 定义 + text_clf 源码的哈希）。CI 用它钉住
   "线上跑的就是测过的那份规则"，改一个正则就会变。

3. 延迟必须自己统计，不接受"我这边挺快"。
   /metrics 给出 count / p50 / p95 / 按 label 分布。M2 已经量过 Vision 首调 8251ms
   vs 热调 67ms，这种冷热差只有服务里自己记才看得见。

用法：
    ./.venv/bin/python serve.py                 # 起服务，默认 127.0.0.1:8000
    ./.venv/bin/python serve.py --port 8099
    ./.venv/bin/python serve.py --selftest      # 不起服务，直接对 manifest 全量打分
    ./.venv/bin/python serve.py --selftest --expect 1.0   # 分数不符就 exit 1（给 CI 用）
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import statistics as st
import sys
import time
from pathlib import Path

from text_clf import LABELS, RULES, rule_hits, rule_label

# 请求模型必须定义在模块级：文件顶部有 `from __future__ import annotations`，
# 注解在运行时是字符串，FastAPI 要靠模块 globals 才能解析出 body 模型。
# 定义在 build_app() 里面会让它解析失败，把 body 当成 query 参数（实测全部 422）。
try:
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel

    class ReviewIn(BaseModel):
        text: str
        apply_norm: bool = True

    class BatchIn(BaseModel):
        items: list[str]

    HAS_FASTAPI = True
except ImportError:      # --selftest 不该被 Web 依赖绑架
    BaseModel = object       # type: ignore[assignment]
    HAS_FASTAPI = False

VERSION = "m6.0"
MAX_TEXT = 1000          # 单条文本上限，防超长输入把正则打爆
MAX_BATCH = 100


def rules_digest() -> str:
    """规则 + 归一化代码的指纹。改任何一条正则或 norm_variants，这个值就变。"""
    h = hashlib.sha256()
    for rid, name, pat in RULES:
        h.update(f"{rid}|{name}|{pat.pattern}".encode("utf-8"))
    h.update(Path(__file__).with_name("text_clf.py").read_bytes())
    return h.hexdigest()[:16]


DIGEST = rules_digest()
OCR_OK = platform.system() == "Darwin"

# ---- 进程内指标（单进程够用；多进程部署要换 Prometheus，见 docs/06-service.md）----
STATS = {"count": 0, "ms": [], "by_label": {l: 0 for l in LABELS}, "rejected": 0}


def review_text(text: str) -> dict:
    """单条判定。返回命中规则明细，不只返回标签——线上排查时明细才是信息。"""
    t0 = time.perf_counter()
    hits = rule_hits(text, True)
    label = rule_label(text, True)
    ms = (time.perf_counter() - t0) * 1000.0
    STATS["count"] += 1
    STATS["by_label"][label] += 1
    STATS["ms"].append(ms)
    if len(STATS["ms"]) > 5000:          # 只保留最近 5000 条，防止内存无界增长
        STATS["ms"] = STATS["ms"][-5000:]
    return {
        "label": label,
        "hits": hits,
        "latency_ms": round(ms, 3),
        "rules_digest": DIGEST,
        "version": VERSION,
    }


def build_app():
    if not HAS_FASTAPI:
        raise SystemExit("缺 fastapi：./.venv/bin/pip install fastapi uvicorn")

    app = FastAPI(title="MediaGuard", version=VERSION)

    @app.get("/health")
    def health():
        return {
            "status": "ok",
            "version": VERSION,
            "rules": [f"{r[0]}:{r[1]}" for r in RULES],
            "rules_digest": DIGEST,
            "text_channel": True,
            "image_channel": OCR_OK,
            "image_channel_note": None if OCR_OK
            else "图像通道依赖 macOS Vision，当前平台不可用（返回 501）",
        }

    @app.post("/review")
    def review(inp: ReviewIn):
        if not inp.text.strip():
            raise HTTPException(422, "text 不能为空")
        if len(inp.text) > MAX_TEXT:
            STATS["rejected"] += 1
            raise HTTPException(413, f"text 超过 {MAX_TEXT} 字，拒绝处理")
        out = review_text(inp.text)
        if not inp.apply_norm:
            out["label_raw"] = rule_label(inp.text, False)
        return out

    @app.post("/review/batch")
    def review_batch(inp: BatchIn):
        if not inp.items:
            raise HTTPException(422, "items 不能为空")
        if len(inp.items) > MAX_BATCH:
            STATS["rejected"] += 1
            raise HTTPException(413, f"单批上限 {MAX_BATCH} 条")
        t0 = time.perf_counter()
        out = [review_text(t) for t in inp.items]
        return {
            "results": out,
            "n": len(out),
            "solicit": sum(1 for r in out if r["label"] == "solicit"),
            "batch_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            "rules_digest": DIGEST,
        }

    @app.post("/review_image")
    def review_image():
        # 不是"没实现"，是"这个平台没有 Vision"。说清区别，别让调用方以为可以重试。
        raise HTTPException(
            501,
            "图像通道在本平台不可用：ocr_vision.py 依赖 macOS Vision（pyobjc）。"
            "请改用 /review 直接送文本，或在 macOS 主机上部署。",
        )

    @app.get("/metrics")
    def metrics():
        ms = STATS["ms"]
        return {
            "count": STATS["count"],
            "rejected": STATS["rejected"],
            "by_label": STATS["by_label"],
            "latency_ms": {
                "p50": round(st.median(ms), 3) if ms else None,
                "p95": round(sorted(ms)[int(len(ms) * 0.95)], 3) if ms else None,
                "max": round(max(ms), 3) if ms else None,
            },
            "rules_digest": DIGEST,
            "version": VERSION,
        }

    return app


def selftest(data: Path, expect: float | None) -> int:
    """不起服务，直接对 manifest 里的真值文本全量打分。

    这条是给 CI 用的：文字通道跨平台，能在 Linux runner 上跑，
    所以它守的是"规则没被改坏"，不守 OCR/ASR。
    """
    from pipeline import prf

    man = data / "manifest.tsv"
    if not man.exists():
        print(f"找不到 {man}，先跑 gen_images.py")
        return 2
    ys, ps = [], []
    for line in man.read_text(encoding="utf-8").splitlines()[1:]:
        p = line.split("\t")
        if len(p) < 4:
            print("manifest 列数不对")
            return 2
        ys.append(p[1])
        ps.append(review_text(p[3])["label"])
    m = prf(ys, ps)
    maj = max(LABELS, key=lambda l: ys.count(l))
    base = prf(ys, [maj] * len(ys))["macro_f1"]
    print(f"selftest n={len(ys)} macro_f1={m['macro_f1']:.4f} acc={m['acc']:.4f} "
          f"平凡基线={base:.4f} rules_digest={DIGEST}")
    print(f"  SAFE   P={m['safe']['P']:.3f} R={m['safe']['R']:.3f} F1={m['safe']['F1']:.3f}")
    print(f"  SOLICIT P={m['solicit']['P']:.3f} R={m['solicit']['R']:.3f} F1={m['solicit']['F1']:.3f}")
    bad = [(ys[i], ps[i]) for i in range(len(ys)) if ys[i] != ps[i]]
    print(f"  误判 {len(bad)} 条")
    if expect is not None and abs(m["macro_f1"] - expect) > 1e-9:
        print(f"FAIL：期望 {expect}，实测 {m['macro_f1']:.4f}")
        return 1
    if expect is not None:
        print("PASS")
    return 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--expect", type=float, default=None, help="selftest 期望的 macro-F1")
    args = ap.parse_args()

    if args.selftest:
        sys.exit(selftest(Path(args.data), args.expect))

    try:
        import uvicorn
    except ImportError:
        raise SystemExit("缺 uvicorn：./.venv/bin/pip install fastapi uvicorn")

    print(f"MediaGuard {VERSION} rules_digest={DIGEST} image_channel={OCR_OK}")
    uvicorn.run(build_app(), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
