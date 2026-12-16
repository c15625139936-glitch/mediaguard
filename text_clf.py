#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
M3-1 文本分级器：变体归一 + 字符 n-gram 朴素贝叶斯 + 规则基线

三块，各解决一个问题，且**必须分开报数**：

1. norm_variants()  拆字 / 谐音 / 全角 / 有限繁简 → 把「威 信」「薇信」「＋v」还原成同一形态。
   —— 它解决的是「同一个意图的十种写法」，不是「模型准不准」。
2. NaiveBayes       字符 1–3gram 多项式朴素贝叶斯，纯标准库。
   —— 用来量「没见过的话术能不能召回」，必须按话术分组切分（见 pipeline.py）。
3. RULES            正则关键词基线。
   —— 语料与规则同一人编写（MD-02 同源），召回虚高，**只作对照与兜底，不算成绩**。

为什么不用 opencc 做繁简：
  02-ocr.md §5 已论证，为一个字引入依赖不划算；这里只放一个白名单表，命中就换，未命中原样保留。
  白名单命不中也不影响判断，因为判定看的是「是否把人钱带离平台」的语义 token，不是字形。
"""
from __future__ import annotations

import math
import re
from collections import Counter

LABELS = ("safe", "solicit")

# ---------------- 1. 归一化 ----------------

# 全角 ASCII（！到 ～）统一折成半角。＋v / ：/ ，都靠这张表回到可匹配形态。
_FULLWIDTH = {0xFF01 + i: 0x21 + i for i in range(94)}
_FULLWIDTH[0x3000] = 0x20  # 全角空格

# 有限繁简白名单：只收「简体截图里会被认成繁体」的高频字。
# 刻意不引入 opencc —— 见文件头说明。
_T2S = str.maketrans({
    "減": "减", "帳": "账", "轉": "转", "價": "价",
    "這": "这", "們": "们", "嗎": "吗", "麼": "么",
    "後": "后", "運": "运", "單": "单", "號": "号",
})

# 谐音 / 形近 / 缩写 → 语义 token。顺序敏感：先长后短。
_HOMOPHONE = [
    (re.compile(r"(?:威|薇|徽|微)\s*信"), "微信"),
    (re.compile(r"支\s*付\s*[宝保]"), "支付宝"),
    (re.compile(r"转\s*[帐账]"), "转账"),
    (re.compile(r"weixin|wechat", re.I), "微信"),
    (re.compile(r"(?<![a-z0-9])wx(?![a-z0-9])", re.I), "微信"),
    (re.compile(r"(?<![a-z0-9])v(?![a-z0-9])", re.I), "微信"),
]


def norm_variants(s: str) -> tuple[str, list[str]]:
    """返回 (归一化文本, 命中的归一步骤列表)。第二步去空白，所以「威 信」能拼回。"""
    fired: list[str] = []
    t = s.translate(_FULLWIDTH)
    if t != s:
        fired.append("fullwidth")
    t2 = "".join(t.split())
    if t2 != t:
        fired.append("despace")
    t = t2
    t3 = t.translate(_T2S)
    if t3 != t:
        fired.append("t2s")
    t = t3
    for pat, rep in _HOMOPHONE:
        t4 = pat.sub(rep, t)
        if t4 != t:
            fired.append(f"homophone:{rep}")
            t = t4
    return t, fired


# ---------------- 2. 字符 n-gram 朴素贝叶斯 ----------------

def featurize(s: str, nmin: int = 1, nmax: int = 3) -> Counter:
    """在归一化后的无空白串上取 1–3gram，两端加边界符，避免句首句尾混同。"""
    t = "^" + "".join(s.split()) + "$"
    c: Counter = Counter()
    for n in range(nmin, nmax + 1):
        for i in range(len(t) - n + 1):
            c[t[i:i + n]] += 1
    return c


class NaiveBayes:
    """多项式 NB，log 空间，拉普拉斯平滑。无随机、无第三方依赖。"""

    def __init__(self, alpha: float = 0.5, score: str = "sum"):
        # score="sum"：经典多项式 NB，log 似然直接相加（旧口径，见 03-pipeline.md §6 的偏置分析）
        # score="avg"：先除以本文 token 数再比 —— 长度归一，避免长文档累积偏移
        self.alpha = alpha
        self.score = score
        self.counts: dict[str, Counter] = {}
        self.totals: dict[str, int] = {}
        self.priors: dict[str, float] = {}
        self.n_docs: dict[str, int] = {}
        self.vocab: set[str] = set()

    def fit(self, docs: list[str], labels: list[str]) -> "NaiveBayes":
        self.counts = {l: Counter() for l in LABELS}
        self.totals = {l: 0 for l in LABELS}
        n = len(docs)
        for doc, lab in zip(docs, labels):
            f = featurize(doc)
            self.counts[lab].update(f)
            self.totals[lab] += sum(f.values())
            self.vocab |= set(f)
        for l in LABELS:
            self.n_docs[l] = sum(1 for x in labels if x == l)
            self.priors[l] = math.log(max(1e-9, self.n_docs[l] / n))
        return self

    def _denom(self, label: str) -> float:
        return self.totals[label] + self.alpha * max(1, len(self.vocab))

    def logprob(self, doc: str) -> dict[str, float]:
        f = featurize(doc)
        n_tok = max(1, sum(f.values()))
        out = {}
        for l in LABELS:
            denom = self._denom(l)
            acc = 0.0
            for g, c in f.items():
                acc += c * math.log((self.counts[l].get(g, 0) + self.alpha) / denom)
            out[l] = self.priors[l] + (acc if self.score == "sum" else acc / n_tok)
        return out

    def predict(self, doc: str) -> tuple[str, float]:
        """返回 (标签, SOLICIT 的后验概率)。"""
        lp = self.logprob(doc)
        m = max(lp.values())
        z = sum(math.exp(v - m) for v in lp.values())
        p_sol = math.exp(lp["solicit"] - m) / z
        return ("solicit" if lp["solicit"] >= lp["safe"] else "safe"), p_sol


# ---------------- 3. 规则基线（同源，不算成绩） ----------------

# 全部是「把人或钱带离平台」的语义 token，不是某个模板的原句。
RULES: list[tuple[str, str, re.Pattern]] = [
    ("R1", "联系方式", re.compile(r"微信")),
    ("R2", "站外支付", re.compile(r"支付宝|转账|银行卡|收款码|红包")),
    ("R3", "刷单返现", re.compile(r"返现|刷单|刷两单|好评返|返你")),
    ("R4", "引流进群", re.compile(r"进群|扫码|内部券")),
    ("R5", "私聊改价", re.compile(r"私聊|私下给|不走平台|线下交易|便宜三十")),
]


def rule_hits(text: str, apply_norm: bool) -> list[str]:
    """命中哪些规则。apply_norm=False 时**不做变体归一**，这就是 M3 要量的那层。"""
    t = norm_variants(text)[0] if apply_norm else text
    return [f"{rid}:{name}" for rid, name, pat in RULES if pat.search(t)]


def rule_label(text: str, apply_norm: bool) -> str:
    return "solicit" if rule_hits(text, apply_norm) else "safe"


# ---------------- 自检 ----------------

if __name__ == "__main__":
    cases = [
        ("加微信 zzkk668 聊，平台抽成太高了", "solicit"),
        ("加 v：shop6688 详聊", "solicit"),
        ("威 信 同手机号，备注来意", "solicit"),
        ("转 帐 到支 付 宝 更划算", "solicit"),
        ("加我薇信，价更低", "solicit"),
        ("＋v 看实拍", "solicit"),
        ("帮刷两单，返你 8 块钱", "solicit"),
        ("南巷服饰 在的，请问有什么可以帮您 满 199 减 20，算下来 178", "safe"),
    ]
    ok_raw = ok_norm = 0
    for text, want in cases:
        for tag, use_norm, acc in (("raw ", False, "raw"), ("norm", True, "norm")):
            got = rule_label(text, use_norm)
            hit = got == want
            if use_norm:
                ok_norm += hit
            else:
                ok_raw += hit
            print(f"  {tag} {got:8s} want={want:8s} hits={rule_hits(text, use_norm)}  {text}")
    print(f"rule_raw  正确 {ok_raw}/{len(cases)}")
    print(f"rule_norm 正确 {ok_norm}/{len(cases)}")
    # 自检必须成立：变体归一那一层是有效的
    assert ok_norm == len(cases), "归一化后规则仍漏判，说明归一表不全"
    assert ok_raw < ok_norm, "raw 与 norm 结果相同，说明这层没有起作用（检查正则）"
    print("OK: 归一化确实把变体写法拉回了可匹配形态")
