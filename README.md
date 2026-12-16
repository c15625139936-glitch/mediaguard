# MediaGuard

**多模态内容审核的可复现实验台。**

同一批数据上，把三组变量逐项拆开量：文字 vs 像素、原始 vs 归一化、云端 GPU vs 边缘 CPU。
目的不是造一个审核系统，是**把"内容审核"这个黑盒拆成可测量的零件，并给出每个零件的失效边界**。

姊妹项目：[ShopGuard](https://github.com/c15625139936-glitch/shopguard)（纯文本商家风控，tag `v1.1`）。MediaGuard 补的是它在模态与算力两块的缺口，**复用方法论而不是复用模型**：每阶段一个产物 + 一个可复算的判据。

工业做法不是"训一个大模型看图"，而是：

```
图片 → OCR 提取文字 ─┐
语音 → ASR 转写文字 ─┼→ 复用文本分级器 → SAFE / SOLICIT
文本 ────────────────┘
对照组：图片 → CNN 直接分类（跳过 OCR）
```

---

## 三个数字

| 数字 | 含义 |
| --- | --- |
| **0.0011 → 0.1819** | 字符错误率从 OCR 到 ASR 涨了 **165 倍**，而端到端 macro-F1 只掉 **0.0752** |
| **0.5040 vs 1.0000** | 图片直连 CNN 只有 OCR + 规则路线的**一半**；100 条违规漏掉 76 条 |
| **41ms → 156ms** | 同一份代码、同一台机器，冷态与满载 6 分钟后的单张耗时差 **3.8 倍** |

第一个说的是**误差不按 CER 传导**；第二个说的是**判别信息在哪个模态里**；第三个说的是**峰值算力不是算力**。

---

## 六步路线

| 步 | 做了什么 | 关键实测 | 文档 |
| --- | --- | --- | --- |
| M1 | 合成 300 张商家聊天截图（SAFE 200 / SOLICIT 100），确定性 digest | 10,413,155 字节，digest `04cb52a0f6c90123` | `docs/01-spec.md` |
| M2 | macOS `Vision` OCR 三档基线与错字 taxonomy | `cer_alnum` **0.0011**、exact 96.33%、median 67.1ms | `docs/02-ocr.md` |
| M3 | 接文本分级器，六臂端到端 + 误差传导归因 | OCR 对判定**零传导**；关键词缺口 100% 来自变体 | `docs/03-pipeline.md` |
| M4 | `say` TTS 300 条 + `faster-whisper` 全量转写 | `cer_alnum` **0.1819**，九臂对照见下表 | `docs/04-asr.md` |
| M5 | MobileNetV3-small 微调，图片直连对照组 | macro-F1 **0.5040** vs 平凡基线 0.4000 | `docs/05-cnn.md` |
| M6 | FastAPI 服务 + 五道 CI 闸 + 云四层能力图 | 规则 **0.05ms**、五闸全绿 | `docs/06-service.md` `docs/07-cloud.md` |

---

## 十条臂（同一批 300 样本、同一尾句指纹分组 5 折）

| 臂 | 输入 | macro-F1 | 关键观察 |
| --- | --- | --- | --- |
| `rule_norm_on_ocr` | OCR 文字 | **1.0000** | 与 `rule_norm` 同源，不算成绩 |
| `nb_ocr` | OCR 文字 | 0.9592 | 与 `nb_gt` 逐样本预测**完全相同** |
| `nb_gt` | 真值文字 | 0.9592 | OCR 零传导的直接证据 |
| `rule_raw` | 真值文字 | 0.9332 | 不归一化就漏 17 张 |
| `rule_norm_on_asr` | ASR 文字 | 0.9248 | 语音是"免费归一化" |
| `rule_raw_on_asr` | ASR 文字 | **0.9121** | **高于** `rule_raw_on_ocr` 的 0.8903 |
| `rule_raw_on_ocr` | OCR 文字 | 0.8903 | 换行插空格切断关键词，而这 10 张 CER 全为 0 |
| `nb_asr` | ASR 文字 | 0.8318 | 假阳 8 → 49 |
| 平凡基线（全判 safe） | — | 0.4000 | 200:100 时的全判多数类 |
| `cnn_head` | 像素 | 0.5040 | 只达到文本路线的一半 |

三条核心结论：

1. **CER 不决定下游。** CER 为 0 也可能丢样本（`rule_raw_on_ocr` 丢 10 张常规样本，CER 全是 0）。
2. **语音信道是双向的。** ASR 语言模型把文本推向高频常见形式：合规话术受益（变体召回 0.000 → 0.765）、违规黑话受害（"返现" 10/10 被念错）。所以 `rule_raw_on_asr` 反而高于 `rule_raw_on_ocr`。
3. **分类器近一半能力是偏移不是学习。** 去偏后 SOLICIT 召回 0.970 → 0.580，假阳 8 → 0。

---

## 五道 CI 闸

只用标准库，ubuntu runner 30 秒跑完。每道闸都是从一次真实失效里长出来的。

| 闸 | 守什么 | 红了意味着 |
| --- | --- | --- |
| `gate-1` 规则指纹 | `rules_digest == 16cd060085ceb02f` | 改了规则或归一化 |
| `gate-2` OOF 哈希 | 300 条预测哈希不变 | 行为变了（钉预测，不钉权重） |
| `gate-3` 存活率等式 | 存活率 == SOLICIT 召回，覆盖率必须 100% | 归一化或规则动了一侧；**空集判 FAIL** |
| `gate-4` 零冗余恒等式 | 每条漏检只命中 1 条规则 | 冗余出现，"漏检=单规则失效"不再成立 |
| `gate-5` 视觉无效闸 | `cnn macro < 0.75` | 要么数据泄漏，要么得改适用范围 |

设计原则：**闸要重算，不读结论**。`gate-3` 不读 `report_m4.json` 里存着的 0.810，而是拿 `asr_small.jsonl` 从零算存活率（81/100）和召回（81/100）再断言相等。

---

## 被自己的数据推翻的四件事

项目里最诚实的部分，也是面试最想问的部分：

1. **"OCR 准，下游就稳"** —— 错。换行插空格会切断关键词，而 CER 为 0。修法不是提 OCR 精度，是改判定单元。
2. **"ASR 误差只会让效果变差"** —— 错。它同时修好了一类（变体召回 0 → 0.765）和弄坏了一类（黑话全毁）。同一个动作，一边清洗一边破坏。
3. **"CNN 看图也许能绕过 OCR"** —— 错。0.5040，因为这两类图唯一的差别就是那行字。**结论只对合成数据成立**，真实图里的水印/二维码/涉黄涉暴仍必须靠 CNN。
4. **"平凡基线就是 0.5"** —— 我算错了。它随类别比例变，200:100 时是 0.4000。真实差距是 +0.1040 而非 +0.0040，结论从"无法区分"改成"仅达文本路线 1/4"。是 CI 闸门的输入把这个错顶出来的。

---

## 缺陷登记（全表见各 docs）

| 编号 | 症状 |
| --- | --- |
| MD-01/02/03 | 合成数据：角色归属随机、语料与关键词同源、画面过净 |
| MD-04 | OCR 把 `减→減` 错 11 处，**不修**（用 opencc 修等于从答案抄答案） |
| MD-10 | "数字保留率"指标失效：只问有无、不问对错 |
| MD-12 | 规则锚点脆弱：R3 刷单返现存活率只有 **52.4%** |
| MD-15/16 | 增强 RNG 未固定导致 digest 漂；单类样本静默出分 |
| MD-17 | 权重 digest 跨环境不稳定（CPU 浮点归约顺序），可复现锚点应为 OOF 哈希 |
| MD-21/22 | `/metrics` 是进程内统计；服务无鉴权无限流 |
| MD-23 | 闸只覆盖运行时，覆盖不到"文件忘了提交" |

---

## 目录

```
gen_images.py       M1 合成数据（确定性 digest）
ocr_vision.py       M2 macOS Vision OCR + CER 三档
diag_ocr.py         M2 错字 taxonomy
text_clf.py         归一化 + 5 条规则 + 朴素贝叶斯
gen_audio.py        M4 say TTS（续跑/失败登记/自检）
asr_transcribe.py   M4 faster-whisper（cpu/mps、prompt、繁体占比）
pipeline.py         M3+M4 九臂 + 误差传导归因 + 规则存活率
train_cnn.py        M5 MobileNetV3 微调（head/ft/full 三档）
serve.py            M6 FastAPI 服务（文字通道跨平台，图像通道 macOS）
ci_gates.py         M6 五道闸（纯标准库）
docs/01..07         每一步的完整实验记录
```

---

## 快速开始

```bash
python3 -m venv .venv
./.venv/bin/pip install -r requirements.txt

./.venv/bin/python gen_images.py            # 300 张图，digest 自校验
./.venv/bin/python ocr_vision.py --limit 3  # 先 3 张验流程
./.venv/bin/python pipeline.py              # 六条文本臂
./.venv/bin/python gen_audio.py && ./.venv/bin/python asr_transcribe.py
./.venv/bin/python train_cnn.py             # 图片直连对照组
./.venv/bin/python serve.py --selftest --expect 1.0
./.venv/bin/python ci_gates.py              # 五道闸
```

---

## 局限（必须一起读）

- **全部数据是合成的。** 绝对分数不可外推到真实场景，只有**相对结论**成立（OCR vs CNN、原始 vs 归一化、文字 vs 语音）。MD-02、MD-03 是这份数据的结构性问题。
- **OCR 绑 macOS。** `Vision` 框架由 pyobjc 提供，Linux/CI 上不可用，服务里以 501 显式声明而不是静默降级。
- **没接任何云 API。** `docs/07-cloud.md` 里所有云侧陈述均标注为【文档】，未实测；只有本地数字是【实测】。
- **未做**：鉴权、限流、多 worker、Prometheus 指标、分布式训练、真实业务数据验证。

能说清"结论在什么条件下不成立"，比多报一个漂亮数字值钱。
