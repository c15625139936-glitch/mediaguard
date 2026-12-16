# MediaGuard

多模态内容审核 + 三档算力对照。**图 / 文 / 语音三路判定「引流违规」，并在同一任务上对比 CPU 与 GPU 训练、云端与边缘推理。**

> 姊妹项目：[ShopGuard](https://github.com/c15625139936-glitch/shopguard)（纯文本四档分级，macro-F1 0.940，13 道 CI 闸）。
> MediaGuard 不复用 ShopGuard 的模型，**复用它的方法论**：每阶段一个产物 + 一个可复算的判据。

## 为什么这样做

内容审核的工业做法不是「训一个大模型看图」，而是：

```
图片 → OCR 提取文字 ─┐
语音 → ASR 转写文字 ─┼→ 复用文本分级器 → SAFE / SOLICIT
文本 ───────────────┘

对照组：图片 → CNN 直接分类（跳过 OCR）
```

拆成「模态归一化 + 单模态模型」有三个好处，也是这个项目的三条主线：

1. **成本**：一个文本模型服务三路，只需维护一套标注规范；
2. **可解释**：判违规的依据是「哪句话」，可以直接给审核员看；
3. **可度量误差传播**：OCR 认错一个字，下游召回掉多少，可以画成一条曲线。

对照组（CNN 直分）用来回答另一半问题：**什么时候值得绕过 OCR**。

## 六天路线

| 天 | 阶段 | 产物 | 判据 |
| --- | --- | --- | --- |
| D1 | M1 合成图像数据 | `gen_images.py`、300 张图、`manifest.tsv` | digest 两次一致 |
| D2 | M2 Vision OCR（边缘推理） | `ocr_vision.py` | CER ≤ 8%，ms/张 |
| D3 | M3 接文本分级器 + 误差传播 | `pipeline.py` | 端到端 F1、CER-召回曲线 |
| D4 | M4 语音：TTS 造数据 + ASR 转写 | `gen_audio.py`、`asr_eval.py` | CER、端到端 F1 |
| D5 | M5 PyTorch 微调 + CPU/MPS 对照 | `train_cnn.py` | 加速比、参数量、F1 对比 |
| D6 | M6 服务化 + CI + 云四层图 | `src/api.py`、`ci.yml`、`docs/06` | 3 道闸全绿 |

## 目录

```
gen_images.py          # M1 数据合成（确定性）
docs/01-spec.md        # 标注规范 v1（含已知偏差 MD-01..03）
data/images/           # 生成物，不入库（由脚本重建）
data/manifest.tsv      # 文件名 + 标签 + 原始文本 = OCR 真值
```

## 快速开始

```bash
uv venv --python 3.12
uv pip install -r requirements.txt --python .venv/bin/python
./.venv/bin/python gen_images.py
```

## 已知限制

- 数据全合成，语料模板与下游关键词同源（MD-02），**关键词基线的高召回不算成绩**；
- 画面未包含状态栏/头像/商品卡片（MD-03），真实截图上的 OCR 表现**未实测**；
- 本仓库不包含任何真实商家或用户数据。
