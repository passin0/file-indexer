#!/usr/bin/env bash
# 多組實驗（arm）的執行腳本：arm × 12 個案例 × 4 次，全部 AGENT_FINAL_CHECK=off。
# arm 的 loop_guard、planning 欄位（預設 off）以 AGENT_LOOP_GUARD、AGENT_PLANNING 等環境變數傳入。
#
# 用法：
#   ./scripts/run_eval_arms.sh [--dry-run] [--arms "A0 A1"] [--reps N] [--cases "E01 E02"] [--runs-dir DIR]
#
#   --dry-run   只印出每個 run 的步驟，不刪除、不複製、不呼叫 podman 與 Ollama
#   --arms      只跑指定 arm（預設 eval/arms_x13.json 的全部 arm）
#   --reps N    每個 arm 每個案例的次數（預設 4）
#   --cases     只跑指定案例（預設 E01～E12）
#   --runs-dir  結果目錄（預設 results/arms）
#
# 順序：for 次數 in 1..N: for arm: for 案例（arm 內連續，避免每個 run 都重新載入模型）。
# 一次 run 的步驟與 run_eval.sh 相同：1 準備工作區 → 2 執行 run → 3 複製 → 4 評分 → 5 undo → 6 比對。
# 模型與 num_ctx 用既有的環境變數 OLLAMA_MODEL、OLLAMA_NUM_CTX 傳入容器；src/ 不改。
# 容器只掛載 ./demo_workspace；只有 run 加 --network=host。不 pull、不改 Ollama 設定。
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
workspace="${repo_root}/demo_workspace"
cases_json="${repo_root}/eval/cases.json"
arms_json="${ARMS_JSON:-${repo_root}/eval/arms_x13.json}"  # 測試可用 ARMS_JSON 指定其他檔案
IMAGE="${IMAGE:-file-indexer}"

DRY=0
REPS=4
CASES=""
ARMS=""
RUNS_DIR="${repo_root}/results/arms"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY=1; shift ;;
    --arms) ARMS="${2:?--arms 需要 arm 清單}"; shift 2 ;;
    --reps) REPS="${2:?--reps 需要數字}"; shift 2 ;;
    --cases) CASES="${2:?--cases 需要案例清單}"; shift 2 ;;
    --runs-dir) RUNS_DIR="${2:?--runs-dir 需要路徑}"; shift 2 ;;
    -h|--help) sed -n '2,17p' "$0"; exit 0 ;;
    *) echo "不認得的參數：$1" >&2; exit 2 ;;
  esac
done
[[ "$REPS" =~ ^[1-9][0-9]*$ ]] || { echo "--reps 必須是正整數" >&2; exit 2; }
RUNS_DIR="$(realpath -m -- "${RUNS_DIR}")"
case "${RUNS_DIR}" in
  "${repo_root}/results/final_check"|"${repo_root}/results/final_check/"*) echo "不可以寫進 run_eval.sh 的結果目錄" >&2; exit 2 ;;
esac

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

# arm 清單：id<TAB>model<TAB>num_ctx；num_ctx 不是正整數（例如尚未決定的 C9）時拒絕執行
arm_out="$(python3 -I - "$arms_json" "$ARMS" <<'PY'
import json, sys
doc = json.load(open(sys.argv[1], encoding="utf-8"))
want = sys.argv[2].split()
known = {a["id"] for a in doc["arms"]}
bad = [w for w in want if w not in known]
if bad:
    sys.exit(f"不認得的 arm：{' '.join(bad)}")
for a in doc["arms"]:
    if want and a["id"] not in want:
        continue
    if not isinstance(a["num_ctx"], int) or a["num_ctx"] <= 0:
        sys.exit(f"{a['id']} 的 num_ctx 尚未決定（{a['num_ctx']}）；先執行 scripts/gpu_check.sh 並填入 eval/arms_x13.json")
    guard = a.get("loop_guard", "off")
    if guard not in ("on", "off"):
        sys.exit(f"{a['id']} 的 loop_guard 必須是 on 或 off：{guard}")
    planning = a.get("planning", "off")
    if planning not in ("on", "off"):
        sys.exit(f"{a['id']} 的 planning 必須是 on 或 off：{planning}")
    pctx = a.get("planning_context", "plan_only")
    if pctx not in ("plan_only", "continue"):
        sys.exit(f"{a['id']} 的 planning_context 必須是 plan_only 或 continue：{pctx}")
    preason = a.get("planning_reasoning", "off")
    if preason not in ("on", "off"):
        sys.exit(f"{a['id']} 的 planning_reasoning 必須是 on 或 off：{preason}")
    print(f'{a["id"]}\t{a["model"]}\t{a["num_ctx"]}\t{guard}\t{planning}\t{pctx}\t{preason}')
PY
)" || exit 2
mapfile -t ARM_ROWS <<<"${arm_out}"
[[ -n "${arm_out}" && ${#ARM_ROWS[@]} -gt 0 ]] || { echo "沒有符合的 arm" >&2; exit 2; }
TOTAL=$(( ${#ROWS[@]} * REPS * ${#ARM_ROWS[@]} ))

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

run_one() {  # $1=arm $2=model $3=num_ctx $4=案例 $5=工作區 $6=指令 $7=次數 $8=序號 $9=loop_guard $10=planning $11=planning_context $12=planning_reasoning
  local arm="$1" model="$2" ctx="$3" case_id="$4" ws="$5" instr="$6" rep="$7" n="$8" guard="$9" planning="${10}" pctx="${11}" preason="${12}"
  local dest="${RUNS_DIR}/${arm}/${case_id}/rep_${rep}"
  say "run ${n}/${TOTAL}：${arm} ${case_id} #${rep}（${model} num_ctx=${ctx}，${ws}）"
  say "  1 準備工作區：${ws}"
  say "  2 執行 run：AGENT_FINAL_CHECK=off OLLAMA_MODEL=${model} OLLAMA_NUM_CTX=${ctx} AGENT_LOOP_GUARD=${guard} AGENT_PLANNING=${planning} PLANNING_CONTEXT=${pctx} PLANNING_REASONING=${preason}"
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
  podman run --rm --network=host -v "${workspace}:/workspace" -e "AGENT_FINAL_CHECK=off" -e "OLLAMA_MODEL=${model}" -e "OLLAMA_NUM_CTX=${ctx}" -e "AGENT_LOOP_GUARD=${guard}" -e "AGENT_PLANNING=${planning}" -e "PLANNING_CONTEXT=${pctx}" -e "PLANNING_REASONING=${preason}" "${IMAGE}" run "${instr}" >"${out}" 2>&1 || true

  mkdir -p -- "${dest}"
  local trace
  trace="$(ls -1 "${workspace}/.file_indexer/runs/"*.jsonl 2>/dev/null | head -n 1 || true)"
  if [[ -z "${trace}" ]]; then
    mv -- "${out}" "${dest}/cli_output.txt"
    echo "找不到 trace：${arm} ${case_id} #${rep}（CLI 輸出已保存）" >&2
    return 1
  fi
  local run_id
  run_id="$(basename "${trace}" .jsonl)"
  cp -- "${trace}" "${dest}/trace.jsonl"
  if [[ -f "${workspace}/.file_indexer/action_log.jsonl" ]]; then cp -- "${workspace}/.file_indexer/action_log.jsonl" "${dest}/action_log.jsonl"; else : >"${dest}/action_log.jsonl"; fi
  [[ -f "${workspace}/.file_indexer/index.json" ]] && cp -- "${workspace}/.file_indexer/index.json" "${dest}/index.json"
  tree_listing >"${dest}/tree.txt"
  mv -- "${out}" "${dest}/cli_output.txt"
  printf '{"arm": "%s", "model": "%s", "num_ctx": %s, "loop_guard": "%s", "planning": "%s", "planning_context": "%s", "planning_reasoning": "%s", "case": "%s", "condition": "off", "rep": %s, "run_id": "%s"}\n' "${arm}" "${model}" "${ctx}" "${guard}" "${planning}" "${pctx}" "${preason}" "${case_id}" "${rep}" "${run_id}" >"${dest}/meta.json"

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
    echo "arms: ${ARM_ROWS[*]}"
    echo "ollama list:"
    ollama list 2>&1 || true
  } >>"${RUNS_DIR}/ENV.txt"
fi

n=0
for ((rep = 1; rep <= REPS; rep++)); do
  if [[ "$DRY" == 0 ]]; then
    { echo "round ${rep} start $(date -u +%Y-%m-%dT%H:%M:%SZ)"; ollama ps 2>&1 || true; } >>"${RUNS_DIR}/ENV.txt"
  fi
  for arm_row in "${ARM_ROWS[@]}"; do
    IFS=$'\t' read -r arm model ctx guard planning pctx preason <<<"${arm_row}"
    for row in "${ROWS[@]}"; do
      IFS=$'\t' read -r case_id ws instr <<<"${row}"
      n=$((n + 1))
      run_one "${arm}" "${model}" "${ctx}" "${case_id}" "${ws}" "${instr}" "${rep}" "${n}" "${guard}" "${planning}" "${pctx}" "${preason}"
    done
  done
done
say "完成：${n} 個 run"
