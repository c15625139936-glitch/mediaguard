#!/usr/bin/env bash
# sync.sh —— 一条命令完成「拉文件 → 校验字节 → 提交 → 推送」
#
# 用法：
#   ./sync.sh https://aka.doubaocdn.com/s/xxxx "feat(M2): Vision OCR 基线"
#
# 清单格式（TSV，三列）：
#   path<TAB>url<TAB>bytes
#
# 三条纪律，对应 ShopGuard 三次 CI 红的教训：
#   1. 字节数不符 → 立即中止，不提交（防"下到一半的截断文件"进仓库）
#   2. 先建父目录再写（防 curl: (56) Failure writing output to destination）
#   3. 任一步失败用 set -euo pipefail 整体退出，不留半成品工作区
set -euo pipefail

if [ $# -lt 2 ]; then
  echo "用法: $0 <清单URL> \"<提交信息>\"" >&2
  exit 2
fi

MANIFEST_URL="$1"
MSG="$2"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

echo "→ 拉清单"
curl -fsSL --retry 5 --retry-delay 2 --retry-all-errors "$MANIFEST_URL" -o "$TMP/files.tsv"

fail=0
n=0
while IFS=$'\t' read -r path url bytes; do
  [ -z "${path:-}" ] && continue
  case "$path" in \#*) continue ;; esac
  mkdir -p "$(dirname "$path")"
  curl -fsSL --retry 5 --retry-delay 2 --retry-all-errors "$url" -o "$path"
  got=$(wc -c < "$path" | tr -d ' ')
  if [ "$got" = "$bytes" ]; then
    printf '  ✓ %-22s %s\n' "$path" "$got"
  else
    printf '  ✗ %-22s 期望 %s 实际 %s\n' "$path" "$bytes" "$got"
    fail=1
  fi
  n=$((n + 1))
done < "$TMP/files.tsv"

if [ "$fail" -ne 0 ]; then
  echo "校验失败：$n 个文件里有不符的，已中止（未提交、未推送）" >&2
  exit 1
fi

echo "→ 提交"
git add -A
if git diff --cached --quiet; then
  echo "工作区无变化，跳过提交"
else
  git commit -q -m "$MSG"
fi

echo "→ 推送"
git push
git log --oneline -1
