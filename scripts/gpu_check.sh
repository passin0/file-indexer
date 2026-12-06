#!/usr/bin/env bash
# 換模型實驗前的 GPU 檢查。對每組「模型 num_ctx」呼叫一次 Ollama API（num_predict 1），
# 再用 ollama ps 記錄 PROCESSOR。只讀取狀態與載入模型：不 pull、不 rm、不改 Ollama 設定。
#
# 用法：
#   ./scripts/gpu_check.sh [--out FILE] "模型 num_ctx" ["模型 num_ctx" ...]
#   例：./scripts/gpu_check.sh "qwen3:8b 8192" "qwen3.5:9b 8192" "qwen3.5:9b 6144" "qwen3.5:9b 4096"
#
# 結果附加到 --out（預設 results/gpu_check.txt），每組一段：時間、模型、num_ctx、ollama ps 的輸出。
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${repo_root}/results/gpu_check.txt"
BASE="${OLLAMA_BASE_URL:-http://localhost:11434}"
if [[ "${1:-}" == "--out" ]]; then OUT="${2:?--out 需要路徑}"; shift 2; fi
[[ $# -gt 0 ]] || { sed -n '2,9p' "$0"; exit 2; }
mkdir -p -- "$(dirname -- "${OUT}")"

for pair in "$@"; do
  read -r model ctx <<<"${pair}"
  [[ -n "${model}" && "${ctx}" =~ ^[1-9][0-9]*$ ]] || { echo "格式錯誤：${pair}（應為「模型 num_ctx」）" >&2; exit 2; }
  body="$(python3 -I -c 'import json,sys; print(json.dumps({"model": sys.argv[1], "prompt": "hi", "stream": False, "think": False, "options": {"num_ctx": int(sys.argv[2]), "num_predict": 1}}))' "${model}" "${ctx}")"
  if ! curl -sf "${BASE}/api/generate" -d "${body}" >/dev/null; then
    { echo "== $(date -u +%Y-%m-%dT%H:%M:%SZ) ${model} num_ctx=${ctx}"; echo "載入失敗（模型未 pull，或 Ollama 未執行）"; echo; } | tee -a "${OUT}"
    continue
  fi
  { echo "== $(date -u +%Y-%m-%dT%H:%M:%SZ) ${model} num_ctx=${ctx}"; ollama ps; echo; } | tee -a "${OUT}"
done
