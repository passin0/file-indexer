#!/usr/bin/env bash
# 把 examples/workspace_template/ 複製成 ./demo_workspace，可重複執行。
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
template="${repo_root}/examples/workspace_template"
target="${repo_root}/demo_workspace"

if [[ ! -d "${template}" ]]; then
  echo "找不到樣板：${template}" >&2
  exit 1
fi

# 只刪除 repo 內的 demo_workspace；變數為空時 ${target:?} 會中止
rm -rf -- "${target:?}"
cp -a -- "${template}" "${target}"

count="$(find "${target}" -type f | wc -l)"
echo "已重置 demo 工作區：${target}（${count} 個檔案）"
