# v1.0 — 多模态审核的可复现实验台

六步走完，十条臂对齐，五道闸全绿。

## 这一步交付了什么

- **M1** 300 张合成商家聊天截图，确定性 digest `04cb52a0f6c90123`，10,413,155 字节
- **M2** macOS Vision OCR 基线：`cer_alnum` **0.0011**、exact 96.33%、median 67.1ms；错字 taxonomy 定位到 11 处全是 `减→減`，**刻意不修**
- **M3** 六条文本臂 + 误差传导归因：OCR 对判定**零传导**（`nb_gt` 与 `nb_ocr` 逐样本相同）
- **M4** 300 条 TTS 音频（2247s / 73,145,854 字节）+ faster-whisper 全量转写：`cer_alnum` **0.1819**，九臂对照
- **M5** MobileNetV3-small 图片直连对照：macro-F1 **0.5040**，只达到文本路线的一半
- **M6** FastAPI 服务（规则通道 **0.05ms**）+ 五道 CI 闸 + 云四层能力图

## 三条最反直觉的结论

1. **CER 不决定下游。** OCR 的 CER 0.0011 时零传导，但换行插空格会切断关键词，丢掉 10 张常规样本，而这 10 张 CER 全为 0。
2. **语音信道是双向的。** CER 涨 165 倍（0.0011 → 0.1819），macro-F1 只掉 0.0752；ASR 一边修好变体（召回 0.000 → 0.765），一边毁掉黑话（"返现" 10/10 被念错）。
3. **峰值算力不是算力。** 同一份代码冷态 41ms、满载六分钟后 156ms；GPU 的 4.39× 主要来自独立热预算，冷态几乎打平（1.15×）。

## 五道闸

`gate-1` 规则指纹 `16cd060085ceb02f` / `gate-2` OOF 哈希 / `gate-3` 存活率等式（重算，空集判 FAIL）/ `gate-4` 零冗余恒等式 / `gate-5` 视觉无效闸。

闸抓到过作者三次：`0/0` 假绿、FastAPI 把 body 当 query、平凡基线口径 0.5 写成 0.4。三次都记在 `docs/06-service.md` 与 `docs/05-cnn.md §10`。

## 怎么自己验证

```bash
python3 -m venv .venv && ./.venv/bin/pip install -r requirements.txt
./.venv/bin/python gen_images.py
./.venv/bin/python ocr_vision.py --limit 3
./.venv/bin/python pipeline.py
./.venv/bin/python serve.py --selftest --expect 1.0   # 规则通道 identity check
./.venv/bin/python ci_gates.py                        # 五闸
```

## 已知局限

全部数据是合成的，**绝对分数不可外推**，只有相对结论成立；OCR 绑 macOS；未接任何云 API（`docs/07-cloud.md` 内云侧陈述均标注【文档】）；未做鉴权、限流、分布式训练。
