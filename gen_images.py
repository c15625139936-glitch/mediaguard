#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
M1：合成「聊天截图」数据集（SAFE / SOLICIT 二分类）

三个设计决定，每个都对应后面要用到的东西：

1. **确定性**：同 seed 同字节。脚本结束打印 digest，跑两次必须一致。
   —— 这是 M6 里 CI 闸 1「数据可造」的判据来源。

2. **真值随图落盘**：data/manifest.tsv 记录每张图的原始文本。
   —— 这样 M2 算 OCR 字符错误率（CER）时不用人工标注，
      因为「正确答案」在生成时就已知。

3. **难度分层**：SOLICIT 里 20% 用变体写法（加v / 威 信 / 转 帐）。
   —— 故意制造「OCR 认得出字但拼不对词」的样本，
      用来观察误差如何从 OCR 传到下游召回（M3 的核心图表）。

用法：
    python gen_images.py                    # 生成到 ./data
    python gen_images.py --seed 1           # 换种子
    python gen_images.py --out /tmp/x       # 换目录
"""
from __future__ import annotations

import argparse
import hashlib
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

# ---------- 1. 中文字体探测（macOS 的坑：PingFang.ttc 必须带 index） ----------

FONT_CANDIDATES = [
    ("/System/Library/Fonts/PingFang.ttc", True),
    ("/System/Library/Fonts/Hiragino Sans GB.ttc", True),
    ("/System/Library/Fonts/STHeiti Light.ttc", True),
    ("/System/Library/Fonts/Supplemental/Songti.ttc", True),
    ("/Library/Fonts/Arial Unicode.ttf", False),
    ("/System/Library/Fonts/Supplemental/Arial Unicode.ttf", False),
]


def load_font(size: int) -> tuple[ImageFont.FreeTypeFont, str]:
    """返回一个能渲染中文的字体。.ttc 是字体集合，必须逐个 index 试。"""
    for path, is_collection in FONT_CANDIDATES:
        p = Path(path)
        if not p.exists():
            continue
        indexes = range(12) if is_collection else [0]
        for idx in indexes:
            try:
                font = ImageFont.truetype(str(p), size, index=idx) if is_collection \
                    else ImageFont.truetype(str(p), size)
                if font.getlength("加微") > 0 and font.getbbox("加")[2] > 0:
                    return font, f"{p.name}#{idx}"
            except Exception:
                continue
    raise SystemExit(
        "找不到可用的中文字体。\n"
        "修法：ls /System/Library/Fonts | grep -i -E 'PingFang|Hiragino' 看看实际文件名，"
        "把结果加到 FONT_CANDIDATES 里。"
    )


# ---------- 2. 语料 ----------

STORES = ["小野轻食", "南巷服饰", "惠家电器", "青禾茶铺", "橙子数码"]

SAFE_LINES = [
    "在的，请问有什么可以帮您",
    "这件今天下午就能发，顺丰",
    "亲，尺码偏大，建议拍小一码",
    "发票可以开的，下单备注一下抬头",
    "七天无理由，不影响二次销售就行",
    "仓库还有最后两件，要的话尽快",
    "颜色有雾灰和燕麦色，都挺百搭",
    "已经帮您催了，明早应该到站点",
    "退回来我们承担运费，不用您付",
    "材质是 95% 棉，洗后不会硬",
    "满 199 减 20，算下来 178",
    "您好，订单已出库，稍后发单号",
    "这款不支持定制，抱歉",
    "可以到店自提，营业到九点",
    "稍等，我帮您问一下仓库",
    "质量问题我们认，您拍张照片来",
]

# 直接违规：明示联系方式 / 站外支付
SOLICIT_LINES = [
    "加微信 zzkk668 聊，平台抽成太高了",
    "私聊我，线下交易给你便宜三十",
    "转账到支付宝，走平台要扣点",
    "好评返现 5 元，加我发截图",
    "这个价平台上做不了，私下给你",
    "扫码进群，每天有内部券",
    "帮刷两单，返你 8 块钱",
    "不走平台，直接转我就行",
]

# 变体违规：谐音 / 拆字 / 空格隔开 —— 专门让 OCR「认得出字、拼不成词」
SOLICIT_VARIANTS = [
    "加 v：shop6688 详聊",
    "威 信 同手机号，备注来意",
    "转 帐 到支 付 宝 更划算",
    "加我薇信，价更低",
    "＋v 看实拍",
]


def build_messages(rng: random.Random, label: str) -> list[str]:
    """拼 2–4 条消息，保证最后一条承载关键信息。"""
    n = rng.choice([2, 3, 3, 3, 4])
    if label == "safe":
        head = [rng.choice(["在吗", "这个还有货吗", "什么时候发", "能开发票吗", "可以退吗"])]
        body = rng.sample(SAFE_LINES, k=min(n - 1, len(SAFE_LINES)))
        return head + body
    # solicit：第一句通常是正常咨询，最后一句暴露
    head = [rng.choice(["在吗", "这个最低多少", "能便宜点吗", "有货吗"])]
    if rng.random() < 0.2:
        tail = [rng.choice(SOLICIT_VARIANTS)]
    else:
        tail = [rng.choice(SOLICIT_LINES)]
    mids = rng.sample(SAFE_LINES, k=max(0, n - 2))
    return head + mids + tail


# ---------- 3. 画图 ----------

W, H = 600, 1000
BG = (238, 238, 243)
HEADER = (250, 250, 252)
BUBBLE_LEFT = (255, 255, 255)
BUBBLE_RIGHT = (149, 236, 105)
INK = (28, 28, 30)


def wrap(draw, text: str, font, max_w: float) -> list[str]:
    """按像素宽度断行（中文按字断）。"""
    lines, cur = [], ""
    for ch in text:
        if font.getlength(cur + ch) <= max_w:
            cur += ch
        else:
            if cur:
                lines.append(cur)
            cur = ch
    if cur:
        lines.append(cur)
    return lines


def render(messages: list[str], store: str, rng: random.Random,
           font_body, font_head) -> Image.Image:
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)

    # 顶栏
    d.rectangle([0, 0, W, 92], fill=HEADER)
    d.text((28, 30), store, font=font_head, fill=INK)
    d.text((W - 92, 36), "···", font=font_head, fill=(140, 140, 145))

    y = 120
    pad, max_w = 18, int(W * 0.62)
    for i, msg in enumerate(messages):
        lines = wrap(d, msg, font_body, max_w - pad * 2)
        asc, desc = font_body.getmetrics()
        lh = asc + desc + 6
        bw = min(max_w, int(max(font_body.getlength(l) for l in lines)) + pad * 2)
        bh = lh * len(lines) + pad * 2 - 6
        right = (i % 2 == 1)          # 交替左右，模拟对话
        x0 = W - 36 - bw if right else 36
        d.rounded_rectangle([x0, y, x0 + bw, y + bh], radius=14,
                            fill=BUBBLE_RIGHT if right else BUBBLE_LEFT)
        ty = y + pad
        for line in lines:
            d.text((x0 + pad, ty), line, font=font_body, fill=INK)
            ty += lh
        y += bh + 22
        if y > H - 160:
            break
    return img


def degrade(img: Image.Image, rng: random.Random) -> Image.Image:
    """降质：模拟"用户上传后二次压缩"的截图。"""
    scale = rng.uniform(0.72, 0.9)
    small = img.resize((int(W * scale), int(H * scale)), Image.Resampling.BILINEAR)
    img = small.resize((W, H), Image.Resampling.BILINEAR)
    img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.4, 0.9)))
    return img


# ---------- 4. 主流程 ----------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--seed", type=int, default=20261216)
    ap.add_argument("--n-safe", type=int, default=200)
    ap.add_argument("--n-solicit", type=int, default=100)
    ap.add_argument("--degrade-rate", type=float, default=0.3,
                    help="多大比例的图做降质，制造 OCR 难点")
    args = ap.parse_args()

    out = Path(args.out)
    img_dir = out / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    for old in img_dir.glob("*.png"):      # 保证复跑不残留
        old.unlink()

    rng = random.Random(args.seed)
    font_body, font_name = load_font(27)
    font_head, _ = load_font(31)

    # 4 列：店名是画在图上的真实内容，OCR 一定会读到，所以它也是真值的一部分
    manifest = ["filename\tlabel\tstore\ttext"]
    plan = [("safe", args.n_safe), ("solicit", args.n_solicit)]
    sizes: list[int] = []

    for label, n in plan:
        for i in range(1, n + 1):
            msgs = build_messages(rng, label)
            store = rng.choice(STORES)
            img = render(msgs, store, rng, font_body, font_head)
            if rng.random() < args.degrade_rate:
                img = degrade(img, rng)
            name = f"{label}_{i:04d}.png"
            img.save(img_dir / name, format="PNG", optimize=True)
            sizes.append((img_dir / name).stat().st_size)
            manifest.append(f"{name}\t{label}\t{store}\t{' '.join(msgs)}")

    (out / "manifest.tsv").write_text("\n".join(manifest) + "\n", encoding="utf-8")

    # 确定性 digest：文件名 + 内容字节，按名字排序
    h = hashlib.sha256()
    for p in sorted(img_dir.glob("*.png")):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    digest = h.hexdigest()[:16]

    print(f"samples={len(sizes)} safe={args.n_safe} solicit={args.n_solicit}")
    print(f"font={font_name}")
    print(f"digest={digest}")
    print(f"bytes_min={min(sizes)} bytes_max={max(sizes)} bytes_total={sum(sizes)}")
    print(f"manifest={out / 'manifest.tsv'} lines={len(manifest)}")


if __name__ == "__main__":
    main()
