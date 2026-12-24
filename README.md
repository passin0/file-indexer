# File Indexer

> 這是一個練習用的專案，用來學習 LLM agent 的工具設計與安全限制。請不要拿它整理重要的資料夾。

用一句自然語言整理一個資料夾。AI agent（ReAct 架構，LangChain + 本機 Ollama 的 qwen3:8b）會掃描檔案、必要時讀取內容，再建立分類資料夾並搬移檔案。所有搬移都有紀錄，一個指令就能還原。

- 只搬移檔案、建立資料夾：不刪除、不覆蓋，也不修改檔案內容。
- 除了 Ollama，全部在 Podman 容器內執行。容器只看得到掛載進去的那一個資料夾。
- 使用說明：[guide.md](guide.md)
- 專案規劃（需求、架構、技術選擇）：[documents/project_plan.md](documents/project_plan.md)
- 技術報告（設計、Tool、Memory、部署、效能與限制）：[documents/technical_report.md](documents/technical_report.md)
- 自我評估報告（測試案例、結果與檢討）：[documents/self_evaluation.md](documents/self_evaluation.md)

---

## 1. 系統需求

| 項目 | 需求 |
|---|---|
| 容器 | Podman（rootless 即可） |
| LLM server | Ollama，在 host 上執行，只聽 `127.0.0.1:11434` 即可 |
| 模型 | `qwen3:8b`（約 5.2 GB，需支援 tool calling） |
| GPU | 建議 8 GB 以上的 VRAM（開發機：RTX 4060 Ti 8 GB，模型 100% 跑在 GPU）。沒有 GPU 也能執行，但會慢很多 |
| 開發環境 | Windows + WSL2（Ubuntu），專案放在 WSL 檔案系統內，不要放在 `/mnt/c` |

套件相依性：Python 套件列在 `requirements.txt`（`==` 釘住版本：LangChain、langchain-ollama、pypdf、pytest 與主要間接依賴），在建置 image 時安裝，host 不需要另外安裝 Python 套件。執行評估腳本另外需要 host 上的 `python3`（只用標準函式庫）。

## 2. 安裝

1. 安裝 Ollama：依 <https://ollama.com/download> 的說明安裝，並確認服務在執行（`systemctl status ollama`）。不需要把 Ollama 改成聽 `0.0.0.0`。
2. 下載模型：

   ```bash
   ollama pull qwen3:8b
   ```

3. 取得程式：

   ```bash
   git clone https://github.com/passin0/file-indexer.git file_indexer
   cd file_indexer
   ```

在 WSL 上第一次使用 rootless Podman 時，如果出現 `"/" is not a shared mount` 警告，見 §7 除錯建議。

## 3. Build / Run / Test

```bash
# 建置
podman build -t file-indexer .

# 準備 demo 工作區：把 examples/workspace_template/ 複製成 ./demo_workspace（可重複執行，會清掉原本的內容）
./scripts/reset_demo.sh

# 環境自我檢查：工作區可讀寫、Ollama 可連線、模型存在
podman run --rm --network=host -v "$PWD/demo_workspace:/workspace" file-indexer check

# 執行一次整理
podman run --rm --network=host -v "$PWD/demo_workspace:/workspace" \
  file-indexer run "把課程講義和論文分開整理"

# 還原最近一次 run
podman run --rm -v "$PWD/demo_workspace:/workspace" file-indexer undo

# 測試（不需要 Ollama）
podman run --rm --entrypoint python file-indexer -m pytest -q
```

注意事項：

- 改完程式碼要重新 build。舊的 image 會變成 `<none>`，可以用 `podman image prune` 清理。
- 只有 `check` 和 `run` 需要連到 Ollama，所以只有這兩個要加 `--network=host`。
- SELinux 系統（例如 Fedora）要在 volume 後面加 `:Z`，例如 `-v "$PWD/demo_workspace:/workspace:Z"`。Ubuntu 不需要。
- `check` 為了確認工作區可寫，會建立一個 `.fi_check_` 開頭的隱藏暫存檔，並立即刪除。

### 子指令

進入點是 `python -m file_indexer <子指令>`，容器的 ENTRYPOINT 已經設定好，所以直接寫 `file-indexer <子指令>`。只有 `run` 會呼叫 LLM。

| 子指令 | 作用 |
|---|---|
| `check` | 檢查工作區可讀寫、Ollama 可連線、指定的模型存在 |
| `run "<goal>" [--max-steps N]` | 依自然語言指令執行一次整理 |
| `scan [SUBDIR]` | 列出工作區的檔案與資料夾 |
| `search [--keyword K] [--category C]` | 查詢索引（keyword 只比對檔名，category 比對所在資料夾） |
| `undo [--run RUN_ID]` | 還原指定的 run；不帶參數時還原最近一個 |
| `index rebuild` | 依實際檔案重建 index.json |
| `log [--limit N]` | 列出最近的 action log，預設 20 筆 |

全域選項 `--workspace PATH` 可以覆寫 `FILE_INDEXER_WORKSPACE`。結束代碼：成功 0；操作失敗，或 run 的狀態不是 `completed`，為 1；參數錯誤 2。

## 4. 環境變數

用 `podman run -e 變數=值` 設定。數值型的變數必須是大於 0 的整數。

| 變數 | 預設值 | 說明 |
|---|---|---|
| `FILE_INDEXER_WORKSPACE` | `/workspace` | 工作區根目錄（容器內路徑） |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama 位址 |
| `OLLAMA_MODEL` | `qwen3:8b` | 模型名稱 |
| `OLLAMA_NUM_CTX` | `8192` | context 長度。再調高可能超出 VRAM |
| `AGENT_MAX_STEPS` | `30` | 一次 run 的工具呼叫輪數上限 |
| `AGENT_UNDO_LIMIT` | `3` | agent 每個 run 可以自行還原的次數（主階段與檢查階段共用） |
| `AGENT_FINAL_CHECK` | `off` | `on` 時主階段結束後多一個任務結束前檢查階段：程式列出沒讀過就搬移、摘要與實際搬移不符等問題，讓 agent 補救 |
| `FINAL_CHECK_MAX_STEPS` | `10` | 檢查階段的工具呼叫輪數上限，不佔 `AGENT_MAX_STEPS` |
| `AGENT_LOOP_GUARD` | `off` | `on` 時擋下「與先前失敗完全相同」的工具呼叫，回 `REPEATED_CALL` |
| `AGENT_PLANNING` | `off` | `on` 時先以唯讀工具（掃描、讀內容、搜尋）產生 JSON 計畫，再交給原本的 agent 執行；計畫無效時退回原流程 |
| `PLANNING_MAX_STEPS` | `25` | 規劃階段的工具呼叫輪數上限（`AGENT_PLANNING=on` 時才有作用），超過時退回原流程 |
| `PLANNING_CONTEXT` | `plan_only` | `plan_only`：執行階段只收到指令與計畫；`continue`：接續規劃階段的對話 |
| `PLANNING_REASONING` | `off` | `on` 時只在規劃階段開啟 thinking，num_predict 為 4096，耗時明顯增加 |
| `PARSE_MAX_CHARS` | `500` | parse_content 回傳的字元上限 |
| `SCAN_MAX_FILES` | `50` | scan_files 回傳的檔案數與資料夾數上限，兩者各自計算 |

固定的 LLM 參數（temperature 0、seed 42、num_predict 1024、關閉 thinking）寫在 `src/file_indexer/config.py`，不開放用環境變數覆寫。

`on`／`off` 類的變數不分大小寫，其他值會報錯。這些延伸功能預設都是 `off`，開啟後 trace 會多出對應的事件或欄位（`final_check`、`blocked`、`plan`、`phase`）。

## 5. 預期輸出

以下是 2026-12-24 在全新 clone 上執行的實際輸出（demo 工作區剛重置）：

```
$ podman run --rm --network=host -v "$PWD/demo_workspace:/workspace" file-indexer check
[OK] 工作區　可讀寫：/workspace
[OK] Ollama　可連線：http://localhost:11434
[OK] 模型　　qwen3:8b 存在

$ podman run --rm --network=host -v "$PWD/demo_workspace:/workspace" file-indexer run "把課程講義和論文分開整理"
開始整理：把課程講義和論文分開整理（模型 qwen3:8b，步數上限 30）

── Agent 回覆 ──
已將以下文件移動到新目錄：

- `week03_react.pdf` → `Lectures/week03_react.pdf`（課程講義）
- `week05_tools.pdf` → `Lectures/week05_tools.pdf`（課程講義）
- `doc1.txt` → `Papers/doc1.txt`（論文）
- `paper_reflection.txt` → `Papers/paper_reflection.txt`（論文）
- `rag_survey.pdf` → `Papers/rag_survey.pdf`（論文）
- `scan_0412.pdf` → `Papers/scan_0412.pdf`（論文）

跳過的文件：

- `Papers/summary.txt` → 已在 `Papers` 目錄中，無需移動
- `summary.txt` → 已存在 `Papers/summary.txt`，無法覆蓋

已完成整理。

run_id：20261224-124247-7eb4
狀態：completed
本次 run 的搬移筆數：6
trace 檔：workspace/.file_indexer/runs/20261224-124247-7eb4.jsonl
還原指令：undo --run 20261224-124247-7eb4

$ podman run --rm -v "$PWD/demo_workspace:/workspace" file-indexer undo
run：20261224-124247-7eb4
已還原的 seq：[7, 6, 5, 4, 3, 2, 1]
還原完成。

$ podman run --rm --entrypoint python file-indexer -m pytest -q
226 passed, 2 skipped
```

另有 76 個評估程式的測試在主機上執行（指令見第 10 節）。

- 這次 run 沒有呼叫 parse_content。`scan_0412.pdf` 其實是損壞的檔案，agent 沒有先解析就依檔名放進 Papers，違反 prompt 的規則 3；`doc1.txt` 也是猜中的。這次 run 沒有依內文分類（整體比例見自我評估報告）。
- 「── Agent 回覆 ──」是模型寫的摘要，內容與用詞每次可能不同。底下的 run_id、狀態、搬移筆數、trace 檔、還原指令，是由程式算出來的。
- **run_id 的時間是 UTC，比台灣時間晚 8 小時。** 所有時間戳記（`ts`、`updated_at`、`indexed_at`）也都是 UTC。
- pytest 以 root 執行時，有 2 個檔案權限測試會 skip（root 不受檔案權限限制）。以非 root 執行時全部通過：`podman run --rm --user 65534:65534 -e HOME=/tmp --entrypoint python file-indexer -m pytest -q -p no:cacheprovider`。

## 6. 系統架構

```
cli.py（check · run · scan · search · undo · index · log）
  ├─ scan / search / undo / index / log ──────────────┐  不經過 LLM
  └─ run → agent/（LangChain：runner · tools · llm · prompts · trace）
              ├─ HTTP → Ollama（host，qwen3:8b）
              └─ tool call ↓
                     core/（純 Python：ops · store · workspace · result）
                     檔案變更的唯一入口：路徑 sandbox、寫 index、寫 log
                            ↓
                     /workspace（host 資料夾掛載）
                     .file_indexer/：index.json · action_log.jsonl · runs/
```

- LLM 可以呼叫 6 個工具：`scan_files`、`parse_content`、`search_index`、`create_folder`、`move_file`、`undo_last_action`。工具說明與參數見 `src/file_indexer/agent/tools.py` 的 `TOOL_SPECS`，錯誤代碼見 `src/file_indexer/core/result.py`。
- `core/` 只用標準函式庫與 pypdf，不 import LangChain，由 `tests/test_dependency_rule.py` 檢查。
- LLM 只看得到相對於工作區的路徑。搬移的順序固定為「搬移 → 更新 index → 寫入 log」，任何一步失敗都會回復原狀。
- 每次 run 的完整過程（每一次 LLM 決策與工具結果）都會寫進 `.file_indexer/runs/<run_id>.jsonl`。

## 7. 除錯建議

| 症狀 | 可能原因 | 處理 |
|---|---|---|
| check 回報連不上 Ollama | Ollama 沒在執行，或少了 `--network=host` | `systemctl status ollama`；確認執行指令有 `--network=host` |
| 模型不存在 | 還沒下載 | `ollama pull qwen3:8b` |
| 出現 `"/" is not a shared mount` 警告 | WSL 的 mount propagation | `sudo mount --make-rshared /`；要永久生效，在 `/etc/wsl.conf` 的 `[boot]` 段落加入 `command = mount --make-rshared /` |
| 工作區出現 Permission denied | SELinux，或資料夾擁有者不符 | volume 加 `:Z`；確認資料夾屬於自己 |
| 第一次 run 很慢 | 模型正在載入 VRAM | 等待即可，之後的呼叫會變快 |
| run 以 `max_steps` 結束 | 檔案太多，或模型重複呼叫 | 減少檔案，或調高 `AGENT_MAX_STEPS`（`--max-steps`）；已完成的搬移可以用 `undo` 還原 |
| run 回報「無法建立 trace 檔，run 未開始」 | 工作區或 `.file_indexer/` 不可寫 | 執行 `check`，確認資料夾權限 |
| search 找不到剛放進來的檔案 | index 還沒同步 | `index rebuild`（每次 run 開始時也會自動重建） |
| undo 回報 `UNDO_CONFLICT` | run 之後手動動過檔案 | 依訊息把檔案放回原位，或手動處理剩下的項目 |

## 8. 已知限制

- 一次 run 適合處理約 10 個檔案，上限來自 8192 token 的 context。
- 同名衝突只回報，不會自動改名。
- 只解析 `.txt`、`.md` 與有文字層的 `.pdf`，不做 OCR。
- 不支援同時執行兩個 run，狀態檔沒有鎖定機制。run 進行中也不要手動在工作區放檔案：搬移前的同名檢查與實際搬移之間有極短的空檔。
- 模型不一定會先讀內容再分類；同一個指令重跑，也不保證得到相同的決策。量測方式見第 10 節。

## 9. 專案結構

```
file_indexer/
├── README.md · guide.md · Containerfile · requirements.txt
├── src/file_indexer/
│   ├── __main__.py · cli.py · config.py
│   ├── core/    result.py · workspace.py · store.py · ops.py
│   └── agent/   llm.py · prompts.py · tools.py · trace.py · runner.py
│                planning.py · final_check.py · loop_guard.py
├── tests/                          pytest（不需要 Ollama）
├── eval/                           評估：案例、評分、加總、工作區產生器、eval/tests/
├── examples/workspace_template/    demo 樣板（10 個檔案，內容自行撰寫）
├── scripts/                        reset_demo.sh · run_eval.sh · run_eval_arms.sh · gpu_check.sh
└── documents/                      專案規劃 · 技術報告 · 自我評估
```

## 10. 重現評估

自我評估報告第 2 節的測試結果，是用目前的程式執行下列指令得到的：

```bash
./scripts/run_eval_arms.sh --arms A0 --reps 4 --runs-dir results/final
python3 -I eval/aggregate.py --runs results/final --json results/final/summary.json
python3 -I eval/extra_metrics.py --runs results/final
```

評估用 12 個案例（E01～E12）× 每組設定 4 次，所有指標都由程式從 trace、action log 和最後的目錄樹計算，評估程式本身不做人工判讀。報告中，摘要一致（M4）有一部分 run 另外經過人工複查：評分程式會把摘要裡說明用的「→」行誤判為宣稱搬移。需要本機的 Ollama 與 GPU；結果寫到 `results/`（已列在 `.gitignore`），不放在 repo 內。

| 檔案 | 內容 |
|---|---|
| `eval/cases.json` | 12 個案例的指令、使用的工作區、每個檔案事先登記的預期結果 |
| `eval/make_sets.py` | 產生 `mixed` 工作區（E06～E10）：各種副檔名、損壞的 PDF、隱藏檔、symlink、同名衝突、prompt injection |
| `eval/make_eval_sets.py` | 產生 `eval20` 工作區（E11、E12）：20 個標註過的檔案 |
| `eval/arms_x13.json`、`arms_x4.json`、`arms_x5.json` | 實驗組：換模型與 context、loop guard、planning |
| `eval/score.py` | 評一個 run（M1～M5、讀過比例等） |
| `eval/aggregate.py` | 依實驗組加總；有 plan 事件時另外輸出 planning 的指標 |
| `eval/extra_metrics.py` | 補充指標：讀過比例、執行階段找不到檔案的次數、計畫中不存在與重複的項目、規劃階段的 LLM 呼叫、各次 run 之間有差異的案例、檢查階段的工具呼叫與執行／略過的 run 數、被擋的呼叫、淨搬移；兩種腳本的目錄結構都支援 |

E01～E05 用 `examples/workspace_template/`。腳本會在每個 run 之前自動把對應的工作區複製到 `./demo_workspace`，run 結束後評分、undo，並確認工作區已還原。

```bash
# 1. 建立 image
podman build -t file-indexer .

# 2.（選用）先確認模型在指定的 context 長度下全部放進 GPU
./scripts/gpu_check.sh "qwen3:8b 8192"

# 3. 執行：每個案例 4 次；--dry-run 只印步驟
#    基準組 A0（原流程）
ARMS_JSON=eval/arms_x13.json ./scripts/run_eval_arms.sh --arms A0 --reps 4 --runs-dir results/planning
#    planning 的 P1，以及 P1 加上規劃階段 thinking 的 P3
ARMS_JSON=eval/arms_x5.json ./scripts/run_eval_arms.sh --arms "P1 P3" --reps 4 --runs-dir results/planning

# 4. 加總
python3 -I eval/aggregate.py --runs results/planning --json results/planning/summary.json
python3 -I eval/extra_metrics.py --runs results/planning
```

- 任務結束前檢查的 off／on 對照用 `./scripts/run_eval.sh`（結果在 `results/final_check/`），加總用 `python3 -I eval/aggregate.py --legacy results/final_check --condition off`（`on` 同理），補充指標用 `python3 -I eval/extra_metrics.py --runs results/final_check`。
- 評估程式只用標準函式庫，在主機上執行；它們的測試：`python3 -I -m unittest discover -s eval -t . -p 'test_*.py'`。
- 耗時參考（8 GB 顯示卡、`qwen3:8b`）：每個 run 平均約 12 秒（原流程）到 58 秒（planning 加 thinking），12 個案例 × 4 次合計約 10～47 分鐘，不含每個 run 前後準備工作區與 undo 的時間。

### 報告數據與程式版本

自我評估報告第 3 節的比較實驗數據，是在同步到這個公開版之前的開發版本上產生的。和公開版目前的程式相比：

- `src/` 的程式邏輯相同。開發版和公開版逐檔比對過去掉 docstring 後的語法樹，完全一致，差異只在註解與 docstring。
- 基準組 A0 執行時，程式還沒有 loop guard 與 planning。兩者在目前的程式中預設都是 off：loop guard 關閉時不加 middleware，相同的重試照常執行，trace 不多欄位（`tests/test_loop_guard.py` 的 `test_g08_off_unchanged`）；planning 關閉時一樣綁定 6 個工具、第一則訊息就是使用者指令，trace 不多欄位（`tests/test_planning.py` 的 `test_p08_off_unchanged`）。兩項功能各自加入後，都以功能關閉重跑過 E01 一次，LLM 回應和 A0 相同。
- P1 執行之後才加入 `PLANNING_CONTEXT`（預設 `plan_only`）與 `PLANNING_REASONING`（預設 `off`）。在預設值下，執行階段收到的訊息和規劃階段使用的 LLM 參數都和 P1 執行時相同（`test_p02_ok_plan_sent_without_plan_dialogue`、`test_t02_reasoning_off_single_llm`），差別只是 trace 的 `plan` 事件多了 `context`、`reasoning` 兩個欄位。
- P3 執行時的程式和目前相同。
