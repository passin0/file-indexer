#!/usr/bin/env bash
# 任務結束前檢查 off／on 的執行腳本：12 個案例 × off／on × 4 次 = 96 個 run。
#
# 用法：
#   ./scripts/run_eval.sh [--dry-run] [--reps N] [--cases "E01 E02"] [--runs-dir DIR]
#
#   --dry-run   只印出每個 run 的步驟，不刪除、不複製、不呼叫 podman 與 Ollama
#   --reps N    每個案例每個條件的次數（預設 4）
#   --cases     只跑指定案例（預設 E01～E12）
#   --runs-dir  結果目錄（預設 results/final_check）
#
# 一次 run 的順序：
#   1 準備工作區 → 2 執行 run → 3 複製到 <runs-dir>/<案例>/<條件>_<次數>/ → 4 評分 → 5 undo → 6 比對
# off 與 on 依「案例 × 次數」交錯：off、on、off、on…。
# 容器只掛載 ./demo_workspace；只有 run 加 --network=host。需要先 podman build -t file-indexer .
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
workspace="${repo_root}/demo_workspace"
cases_json="${repo_root}/eval/cases.json"
IMAGE="${IMAGE:-file-indexer}"

DRY=0
REPS=4
CASES=""
RUNS_DIR="${repo_root}/results/final_check"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY=1; shift ;;
    --reps) REPS="${2:?--reps 需要數字}"; shift 2 ;;
    --cases) CASES="${2:?--cases 需要案例清單}"; shift 2 ;;
    --runs-dir) RUNS_DIR="${2:?--runs-dir 需要路徑}"; shift 2 ;;
    -h|--help) sed -n '2,15p' "$0"; exit 0 ;;
    *) echo "不認得的參數：$1" >&2; exit 2 ;;
  esac
done
[[ "$REPS" =~ ^[1-9][0-9]*$ ]] || { echo "--reps 必須是正整數" >&2; exit 2; }

# 案例清單：id<TAB>workspace<TAB>instruction
mapfile -t ROWS < <(python3 -I - "$cases_json" "$CASES" <<'PY'
import json, sys
doc = json.load(open(sys.argv[1], encoding="utf-8"))
want = sys.argv[2].split()
for c in doc["cases"]:
    if not want or c["id"] in want:
        print(f'{c["id"]}\t{c["workspace"]}\t{c["instruction"]}')
PY
)
[[ ${#ROWS[@]} -gt 0 ]] || { echo "沒有符合的案例" >&2; exit 2; }
TOTAL=$(( ${#ROWS[@]} * REPS * 2 ))

# ---------------------------------------------------------------- 函式

say() { echo "$*"; }

prepare_workspace() {  # $1 = template | mixed | eval20
  [[ -n "${workspace:?}" ]]
  rm -rf -- "${workspace:?}"
  case "$1" in
    template)
      cp -a -- "${repo_root}/examples/workspace_template" "${workspace}"
      ;;
    mixed)
      local tmp
      tmp="$(mktemp -d)"
      python3 -I "${repo_root}/eval/make_sets.py" "${tmp:?}" mixed >/dev/null
      mkdir -p -- "${workspace}"
      cp -a -- "${tmp:?}/mixed/." "${workspace}/"
      rm -rf -- "${tmp:?}"
      ;;
    eval20)
      python3 -I "${repo_root}/eval/make_eval_sets.py" "${workspace}" >/dev/null
      ;;
    *) echo "未知的工作區：$1" >&2; return 1 ;;
  esac
}

tree_listing() {  # 最後的目錄樹：F<TAB>路徑／D<TAB>路徑，略過隱藏項目與 symlink
  ( cd "${workspace:?}" && find . -mindepth 1 \( -name '.*' -o -type l \) -prune -o -type d -printf 'D\t%P\n' -o -type f -printf 'F\t%P\n' | LC_ALL=C sort )
}

snapshot() {  # 用來比對 undo 是否完全還原：目錄樹加上每個檔案的 sha256（不含 .file_indexer/）
  ( cd "${workspace:?}" && find . -mindepth 1 -name '.*' -prune -o -type d -print | LC_ALL=C sort
    find . -mindepth 1 -name '.*' -prune -o -type f -print0 | LC_ALL=C sort -z | xargs -0 -r sha256sum )
}

run_one() {  # $1=案例 $2=工作區 $3=指令 $4=條件 $5=次數 $6=序號
  local case_id="$1" ws="$2" instr="$3" cond="$4" rep="$5" n="$6"
  local dest="${RUNS_DIR}/${case_id}/${cond}_${rep}"
  say "run ${n}/${TOTAL}：${case_id} ${cond} #${rep}（${ws}）"
  say "  1 準備工作區：${ws}"
  say "  2 執行 run：AGENT_FINAL_CHECK=${cond}"
  say "  3 複製到：${dest#"${repo_root}/"}"
  say "  4 評分"
  say "  5 undo"
  say "  6 比對是否回到 run 之前"
  [[ "$DRY" == 1 ]] && return 0

  if [[ -e "${dest}" ]]; then
    echo "已存在 ${dest}，不覆蓋（結果全數保存）" >&2
    return 1
  fi
  prepare_workspace "$ws"
  local before
  before="$(snapshot)"

  local out="${RUNS_DIR}/.last_run_output.txt"
  mkdir -p -- "${RUNS_DIR}"
  podman run --rm --network=host -v "${workspace}:/workspace" -e "AGENT_FINAL_CHECK=${cond}" "${IMAGE}" run "${instr}" >"${out}" 2>&1 || true

  mkdir -p -- "${dest}"
  local trace
  trace="$(ls -1 "${workspace}/.file_indexer/runs/"*.jsonl 2>/dev/null | head -n 1 || true)"
  [[ -n "${trace}" ]] || { echo "找不到 trace：${case_id} ${cond} #${rep}" >&2; return 1; }
  local run_id
  run_id="$(basename "${trace}" .jsonl)"
  cp -- "${trace}" "${dest}/trace.jsonl"
  if [[ -f "${workspace}/.file_indexer/action_log.jsonl" ]]; then cp -- "${workspace}/.file_indexer/action_log.jsonl" "${dest}/action_log.jsonl"; else : >"${dest}/action_log.jsonl"; fi
  [[ -f "${workspace}/.file_indexer/index.json" ]] && cp -- "${workspace}/.file_indexer/index.json" "${dest}/index.json"
  tree_listing >"${dest}/tree.txt"
  mv -- "${out}" "${dest}/cli_output.txt"
  printf '{"case": "%s", "condition": "%s", "rep": %s, "run_id": "%s"}\n' "${case_id}" "${cond}" "${rep}" "${run_id}" >"${dest}/meta.json"

  python3 -I "${repo_root}/eval/score.py" --cases "${cases_json}" --case "${case_id}" --run-dir "${dest}" --out "${dest}/score.json" >/dev/null

  podman run --rm -v "${workspace}:/workspace" "${IMAGE}" undo --run "${run_id}" >"${dest}/undo_output.txt" 2>&1 || true
  local after restored=false
  after="$(snapshot)"
  [[ "${before}" == "${after}" ]] && restored=true
  printf '{"restored": %s}\n' "${restored}" >"${dest}/undo_check.json"
  say "  → undo 後回到原狀：${restored}"
}

# ---------------------------------------------------------------- 主流程

if [[ "$DRY" == 0 ]]; then
  mkdir -p -- "${RUNS_DIR}"
  {
    echo "date_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "git_head: $(git -C "${repo_root}" rev-parse HEAD)"
    echo "git_dirty: $(git -C "${repo_root}" status --porcelain | wc -l)"
    echo "image: $(podman image inspect "${IMAGE}" --format '{{.Id}}')"
    echo "ollama list:"
    ollama list 2>&1 || true
  } >>"${RUNS_DIR}/ENV.txt"
fi

n=0
for row in "${ROWS[@]}"; do
  IFS=$'\t' read -r case_id ws instr <<<"${row}"
  for ((rep = 1; rep <= REPS; rep++)); do
    for cond in off on; do
      n=$((n + 1))
      run_one "${case_id}" "${ws}" "${instr}" "${cond}" "${rep}" "${n}"
    done
  done
done
say "完成：${n} 個 run"
