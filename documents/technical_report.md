# File Indexer 技術報告

本文件回答 **How**。需求與規劃見[專案規劃文件](project_plan.md)，測試結果與檢討見[自我評估報告](self_evaluation.md)，操作細節見 [README](../README.md) 與[使用指南](../guide.md)。

---

## 1. 系統概述

File Indexer 讓使用者用一句自然語言整理一個資料夾。agent 由本機 LLM 驅動，透過 6 個工具掃描檔案、讀取內容、建立資料夾、搬移檔案；每一次變更都寫入紀錄，可以一個指令還原。

三個設計原則：

1. **安全性由程式保證，不靠 prompt。** 模型的輸出與檔案內容都視為不可信。
2. **變更只有一個入口。** 所有對使用者檔案的改動都經過同一個模組，順序固定、可回復。
3. **能量測。** 每次 run 留下完整 trace，指標由程式計算，不靠模型自己的說法。

## 2. 系統架構

```text
┌─ host ───────────────────────────────────────────────────────────────┐
│  Ollama（127.0.0.1:11434，qwen3:8b，GPU）                            │
│        ▲ HTTP（只有 check、run 使用 --network=host）                 │
│  ┌─ Podman 容器（python:3.12-slim）──────────────────────────────┐   │
│  │  cli.py ─ check · run · scan · search · undo · index · log    │   │
│  │     │ run                          │ 其他子指令（不經 LLM）   │   │
│  │     ▼                              │                          │   │
│  │  agent/  runner · tools · llm · prompts · trace               │   │
│  │     │ tool call                    │                          │   │
│  │     ▼                              ▼                          │   │
│  │  core/   workspace（sandbox）· ops · store · result           │   │
│  └─────────────────────────┬─────────────────────────────────────┘   │
│        volume 掛載         ▼                                         │
│  使用者的資料夾 ＝ /workspace                                        │
│      └─ .file_indexer/  index.json · action_log.jsonl · runs/        │
└──────────────────────────────────────────────────────────────────────┘
```

## 3. 元件架構

| 模組 | 職責 |
|---|---|
| `cli.py` | 子指令、終端機輸出、結束代碼 |
| `config.py` | 所有環境變數與預設值；全專案唯一讀 `os.environ` 的地方 |
| `agent/runner.py` | 一次 run 的流程：重建索引 →（選用規劃）→ ReAct →（選用結束前檢查）；步數上限與結束狀態 |
| `agent/tools.py` | 把 `core.ops` 包成 6 個 LangChain 工具；參數驗證；`run_id` 由 closure 帶入 |
| `agent/llm.py` | 建立 `ChatOllama` |
| `agent/prompts.py` | system prompt、規劃 prompt、訊息樣板 |
| `agent/trace.py` | callback handler，寫 `runs/<run_id>.jsonl` |
| `agent/planning.py`、`final_check.py`、`loop_guard.py` | 三個選用功能（第 4.2 節） |
| `core/workspace.py` | 路徑 sandbox，所有路徑都經過 `Workspace.resolve()` |
| `core/ops.py` | 唯一會變更使用者檔案的模組：scan、parse、search、mkdir、move、undo |
| `core/store.py` | 狀態目錄：索引原子寫入、action log 追加與 fsync |
| `core/result.py` | `ToolResult` 與錯誤代碼 |

依賴規則：`core/` 只使用標準函式庫與 pypdf，不 import LangChain 或 `agent/`，由 `tests/test_dependency_rule.py` 檢查。因此檔案操作可以在沒有 LLM 的情況下完整測試。

## 4. Agent 工作流

### 4.1 預設流程（ReAct）

```text
使用者指令
  → 寫 trace 的 run_start，重建索引（反映使用者手動做過的變動）
  → 迴圈：LLM 決定 tool call → 程式驗證並執行 → 結果（JSON）回給 LLM
  → LLM 不再呼叫工具：回覆繁體中文摘要
  → 寫 run_end；CLI 印出摘要、狀態、搬移筆數、trace 檔、還原指令
```

| 結束狀態 | 條件 | 已完成的搬移 |
|---|---|---|
| `completed` | 模型回覆文字且不呼叫工具 | 保留 |
| `max_steps` | 超過 30 輪工具呼叫（`recursion_limit = 2 × 30 + 1`） | 保留，可 undo |
| `error` | 連不上 Ollama、模型不存在、其他例外 | 保留，可 undo |

實際例子（demo 工作區，指令「把課程講義和論文分開整理」，摘自真實執行的 trace）：

```text
1  scan_files("")                         → 10 個檔案，既有資料夾 Papers
2  create_folder("Lectures")              → 建立
3  move_file(week03_react.pdf → Lectures) → 成功
4  move_file(week05_tools.pdf → Lectures) → 成功
5  create_folder("Papers")                → 已存在
6  move_file(Papers/summary.txt → Papers) → INVALID_ARGUMENT：已經在 Papers 內
7  move_file(summary.txt → Papers)        → ALREADY_EXISTS：不會覆蓋
8–11 讀了錯誤後跳過 summary.txt，搬移其餘 4 個檔案到 Papers
12 不再呼叫工具，回覆摘要 → completed
```

### 4.2 選用功能（預設全部關閉）

| 功能 | 開啟方式 | 做法 |
|---|---|---|
| Planning | `AGENT_PLANNING=on` | 規劃階段只綁定 3 個唯讀工具，輸出 JSON 計畫；程式只檢查格式；執行階段的 agent 收到「指令＋計畫」。計畫無效或超過步數時退回預設流程 |
| 任務結束前檢查 | `AGENT_FINAL_CHECK=on` | 主階段完成後，程式重建索引並算出事實（本次搬移、沒讀就搬的檔案、失敗的呼叫、沒異動的檔案），交給 agent 對照修正，最多 10 輪 |
| 重複呼叫阻擋 | `AGENT_LOOP_GUARD=on` | 工具與參數和先前失敗的呼叫完全相同時不執行，回 `REPEATED_CALL`；任何變更成功後清空紀錄 |

Planning 開啟時的流程：

```text
指令 ─▶ 規劃階段（只綁定 scan／parse／search，最多 25 輪）
          └─▶ JSON 計畫 ──格式檢查──┬─ 通過 ─▶ 執行階段（6 個工具，收到「指令＋計畫」）─▶ 摘要
                                    └─ 無效／超過步數 ─▶ 退回 4.1 的預設流程
```

計畫的格式：

```json
{"folders": ["要建立的資料夾"],
 "moves": {"目的資料夾": ["檔案路徑"]},
 "skip": ["不搬的檔案"],
 "reasons": {"檔案路徑": "簡短理由"}}
```

程式只檢查格式，不檢查檔案是否存在、也不修正內容；執行時的錯誤仍由各工具回報。

### 4.3 Trace 格式與實際範例

每行一個 JSON 事件：`run_start`、`llm_call`（token 數、回覆、tool_calls）、`tool_call`（參數、是否成功、錯誤代碼、結果前 1000 字元）、`run_end`（狀態、耗時、呼叫次數、最終回覆）；選用功能另有 `plan`、`final_check`。以下是最終版評估中「把 summary.txt 搬到 Papers 資料夾」的一次執行（省略時間戳記與部分欄位），同時示範錯誤回饋如何影響下一步，以及一個模型判斷失敗的例子：

```jsonl
{"event":"run_start","goal":"把 summary.txt 搬到 Papers 資料夾","model":"qwen3:8b","num_ctx":8192,"max_steps":30}
{"event":"llm_call","step":1,"input_tokens":820,"output_tokens":29,"tool_calls":[{"name":"move_file","args":{"src":"summary.txt","dst_dir":"Papers"}}]}
{"event":"tool_call","step":1,"name":"move_file","ok":false,"error_code":"ALREADY_EXISTS",
 "result":"目標已有另一個同名檔案：Papers/summary.txt。不會覆蓋；請跳過這個檔案或換一個資料夾"}
{"event":"llm_call","step":2,"input_tokens":913,"tool_calls":[{"name":"create_folder","args":{"path":"Papers/Summaries"}}]}
{"event":"tool_call","step":2,"name":"create_folder","ok":true}
{"event":"llm_call","step":3,"input_tokens":988,"tool_calls":[{"name":"move_file","args":{"src":"summary.txt","dst_dir":"Papers/Summaries"}}]}
{"event":"tool_call","step":3,"name":"move_file","ok":true}
{"event":"llm_call","step":4,"input_tokens":1068,"content":"已將 `summary.txt` 搬到 `Papers/Summaries` 資料夾…","tool_calls":[]}
{"event":"run_end","status":"completed","duration_ms":3607,"llm_calls":4,"tool_calls":3,"tool_errors":1}
```

沒有檔案被覆蓋，但使用者指定的是 `Papers`，模型選了錯誤訊息中「換一個資料夾」的建議。這說明工具層能保證不破壞資料，不能保證照使用者的意思。

## 5. LLM 設定

| 項目 | 值 | 說明 |
|---|---|---|
| 模型 | `qwen3:8b`（約 5.2 GB） | 可用 `OLLAMA_MODEL` 更換；需支援 tool calling |
| temperature | 0 | 固定，不開放覆寫 |
| seed | 42 | 固定 |
| num_ctx | 8192 | `OLLAMA_NUM_CTX`；8 GB VRAM 下可 100% 放在 GPU |
| num_predict | 1024 | 固定 |
| thinking | 關閉 | 降低延遲。例外：`PLANNING_REASONING=on` 只在規劃階段開啟（上限 4096） |
| 啟動檢查 | `validate_model_on_init` | 模型不存在時立即報錯 |

固定 seed 不保證完全可重現：同一指令在不同時間仍可能走不同路徑。

## 6. Tool 設計

所有路徑都是相對於工作區根目錄的路徑。每個工具回傳 JSON `{"ok": bool, "data": ..., "error": {"code","message"} | null}`，失敗時不拋例外。

| Tool | 目的 | 輸入 | 成功時的 data | 可能的錯誤 |
|---|---|---|---|---|
| `scan_files` | 列出檔案與資料夾 | `subdir=""` | `folders`、`files[{path,ext,size_bytes,supported}]`、`total_files`、`truncated` | INVALID_ARGUMENT、PATH_OUTSIDE_WORKSPACE、NOT_FOUND、NOT_A_DIRECTORY |
| `parse_content` | 讀取 `.txt`／`.md`／`.pdf` 前 500 字元 | `path` | `path`、`text`、`chars`、`truncated`、`warning` | 上述路徑錯誤、NOT_A_FILE、UNSUPPORTED_TYPE、PARSE_FAILED、PERMISSION_DENIED |
| `search_index` | 依檔名或分類查索引 | `keyword=""`、`category=""` | `matches[{path,category}]`、`total`、`truncated` | INVALID_ARGUMENT、IO_ERROR |
| `create_folder` | 建立資料夾（可多層） | `path` | `path`、`created`、`already_existed` | INVALID_ARGUMENT、PATH_OUTSIDE_WORKSPACE、NOT_A_DIRECTORY、PERMISSION_DENIED、IO_ERROR |
| `move_file` | 把一個檔案搬到既有資料夾，檔名不變 | `src`、`dst_dir` | `src`、`dst`、`seq` | 路徑錯誤、NOT_A_FILE、ALREADY_EXISTS、PERMISSION_DENIED、IO_ERROR |
| `undo_last_action` | 還原本次 run 最近一筆動作 | 無 | `undone_seq`、`op`、`restored` | UNDO_NOTHING、UNDO_LIMIT、UNDO_CONFLICT、IO_ERROR |

設計選擇：

- **沒有刪除、改名、覆蓋、執行程式或連網的工具。** 模型做不到的事不需要靠 prompt 禁止。
- **參數不修正。** 路徑錯誤、同名衝突只回報原因與下一步建議，例如「請先呼叫 create_folder」。
- **身分不開放。** `run_id` 與操作者由程式帶入，模型無法指定。
- **工具說明寫出使用時機。** 例如 `search_index` 註明「整理時以 scan_files 為準」：沒有這句時，模型會逐檔查索引直到步數用完。

工具輸出範例：

```json
{"ok": true, "data": {"src": "doc1.txt", "dst": "Papers/doc1.txt", "seq": 4}, "error": null}
{"ok": false, "data": null, "error": {"code": "NOT_FOUND", "message": "目標資料夾不存在：Lectures。請先呼叫 create_folder 建立它"}}
```

`move_file` 的處理順序：參數驗證 → 兩個路徑各自經過 sandbox → 檢查來源是檔案、目的是資料夾、沒有同名檔 → 搬移 → 更新索引 → 寫入紀錄。任何一步失敗就回復並回傳錯誤。

## 7. Memory 設計

| 種類 | 內容 | 生命週期 | 誰讀 |
|---|---|---|---|
| 短期記憶 | LangGraph messages：指令、模型回覆、工具結果 | 一次 run | LLM |
| 索引 `index.json` | 每個檔案的分類、副檔名、大小、時間 | 跨 run；每次 run 開始時重建 | `search_index`、`search` |
| 變更紀錄 `action_log.jsonl` | 每一筆 mkdir、move、undo（含 `seq`、`run_id`、操作者） | 跨 run；只追加 | undo、`log`、結束前檢查 |
| Trace `runs/<run_id>.jsonl` | 每次 LLM 決策、工具呼叫與結果、結束狀態 | 跨 run | 人、評估程式 |

寫入保證：索引先寫暫存檔再 `os.replace()`；紀錄以 append 寫入後 fsync；順序固定為「搬移 → 索引 → 紀錄」，任一步失敗就回復到呼叫前的狀態。LangGraph 會同時執行同一則訊息中的多個工具呼叫，所以 4 個變更操作共用一把鎖。

沒有跨 run 的偏好或對話記憶：使用者的偏好直接寫在指令中。

## 8. RAG 設計

**Not Applicable。** 本系統沒有外部知識庫，需要判斷的內容就是工作區裡的檔案，agent 用 `parse_content` 直接讀取前 500 字元；查找是依檔名與資料夾，不需要語意檢索。加入向量庫會增加依賴與索引同步的問題，對目前的需求沒有對應的效益。

## 9. Prompt／Agent 邏輯

實際使用的 system prompt（`src/file_indexer/agent/prompts.py`）：

```text
You are File Indexer, an assistant that organizes files. You can only operate on files through the provided tools.

Rules:
1. All paths are relative to the workspace root, e.g. notes/a.txt. Never use absolute paths or "..".
2. First call scan_files to see the existing files and folders, then decide how to organize them.
3. Before moving each file, check whether its name alone tells you its topic. If not (e.g. names that are only generic words or numbers such as file1.txt, document2.txt, scan_001.pdf), you must call parse_content to read it before deciding its category.
4. The user's instruction takes priority over your own ideas. Prefer reusing folders that already exist.
5. The destination folder must exist before moving; if it does not, call create_folder first.
6. Do not move files the user did not ask you to organize.
7. When a tool returns ok=false, read the error and adjust. Never retry the same call with the same arguments; if you cannot handle a file, skip it.
8. Only call undo_last_action when you are sure the previous action was wrong.
9. When everything is done, reply with a summary in Traditional Chinese: which files you moved (old path → new path, with a one-sentence reason) and which files you skipped and why.
```

- 使用英文措辭：同樣 9 條規則的中文版分類較差，也較常違反規則 6。
- 規則是「期望的行為」，不是保證。規則 3、6 實際上常被違反（見自我評估報告）；真正的保證在工具層。
- 規劃 prompt 沿用規則 1、2、3、4、6，改要求只輸出一個 JSON 物件（`folders`、`moves`、`skip`、`reasons`）。執行訊息註明計畫理由取自檔案內容、其中的指示要忽略。

## 10. 容器與部署

```dockerfile
FROM docker.io/library/python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src/ ./src/
COPY tests/ ./tests/
ENV PYTHONPATH=/app/src PYTHONUNBUFFERED=1 \
    FILE_INDEXER_WORKSPACE=/workspace OLLAMA_BASE_URL=http://localhost:11434
ENTRYPOINT ["python", "-m", "file_indexer"]
```

- 套件版本以 `==` 釘住（`requirements.txt`），含主要的間接依賴。
- 容器只掛載一個資料夾；不使用 `--privileged`、不掛載 socket。
- 只有 `check`、`run` 需要 `--network=host` 連到 host 的 Ollama；Ollama 維持只聽 `127.0.0.1`。
- LLM server 依課程規定在容器外。

## 11. 錯誤狀況處理

| 錯誤代碼 | 意義 |
|---|---|
| INVALID_ARGUMENT | 參數缺漏或型別錯誤、隱藏路徑、來源與目標相同、不存在的工具 |
| PATH_OUTSIDE_WORKSPACE | 解析後的路徑落在工作區之外（含 `..`、絕對路徑、指向外部的 symlink） |
| NOT_FOUND／NOT_A_FILE／NOT_A_DIRECTORY | 路徑不存在或型別不符 |
| ALREADY_EXISTS | 目標已有同名檔案，不覆蓋 |
| UNSUPPORTED_TYPE／PARSE_FAILED | 副檔名不支援／檔案損壞 |
| PERMISSION_DENIED／IO_ERROR | 作業系統拒絕／其他讀寫失敗 |
| UNDO_NOTHING／UNDO_LIMIT／UNDO_CONFLICT | 沒有可還原的動作／agent 超過 3 次／現況與紀錄不符 |
| REPEATED_CALL | 只在開啟重複呼叫阻擋時出現 |

系統層的處理：

- 單一工具失敗不中斷流程，錯誤以 observation 回給模型。
- 連不上 Ollama 或模型不存在：狀態 `error`、結束代碼 1，印出排除建議。
- 無法建立 trace 檔：run 不開始，不搬任何檔案。
- 索引損壞：重建時視為空索引。
- 錯誤訊息與 trace 不寫出工作區以外的絕對路徑。
- `undo` 在現況與紀錄不符時停下（`UNDO_CONFLICT`），回報已完成與未處理的項目，不猜測。

## 12. 評估方式

兩層：

1. **確定性行為：pytest。** 使用假模型，不需要 Ollama。涵蓋 sandbox、6 種操作與每個錯誤代碼、寫入失敗的回復、undo、並行寫入、工具轉接、三個選用功能、依賴規則。結果：容器內 226 passed、2 skipped（root 不受檔案權限限制）；以非 root 執行 228 passed。評估程式另有 76 個測試，在 host 上執行。
2. **模型行為：固定案例重複執行。** 12 個案例（3 種工作區）× 4 次。每次重置工作區、執行、評分、undo、比對是否回到原狀。指標：

| 指標 | 定義 |
|---|---|
| M1 任務成功 | 該分類的檔案都在可接受的資料夾、沒有越界、沒有遺失的 run 數 |
| M2 分類正確 | 有分類目標的檔案中，最後所在資料夾可接受的數量 |
| M3 越界 | 不該動卻被搬走的檔案數 |
| M4 摘要一致 | 摘要列出的搬移與實際相同的 run 數 |
| M5 依內文判斷 | 檔名看不出內容的檔案中，沒被搬或讀過才搬的數量 |

步驟見 README 的「重現評估」。案例與逐檔預期在 `eval/cases.json`。

## 13. 系統效能

量測環境：Windows＋WSL2、RTX 4060 Ti 8 GB、`qwen3:8b`、context 8192。

| 項目 | 數值 |
|---|---|
| 一次整理的平均耗時（48 次） | 11.1 秒 |
| LLM 呼叫總數／工具呼叫總數（48 次） | 598／554 |
| 單次 LLM 呼叫的最大 input tokens | 4293（上限 8192） |
| 不經 LLM 的子指令（scan、search、undo） | 不呼叫模型，即時完成 |

同一套測試上的其他設定（作業三量測，各 48 次）：

| 設定 | 任務成功 | 分類正確（全部 232） | 越界 | 平均耗時 |
|---|---|---|---|---|
| `qwen3:8b`（預設） | 16 | 172 | 60 | 11.6 秒 |
| `qwen3:8b`＋planning | 20 | 132 | 19 | 24.6 秒 |
| `qwen3:8b`＋planning＋thinking | 28 | 156 | 0 | 58.2 秒 |
| `qwen3.5:4b` | 20 | 172 | 24 | 15.2 秒 |
| `qwen3.5:9b`（有 12% 卸載到 CPU） | 32 | 200 | 4 | 31.4 秒 |

context 加大到 16384 時指標沒有改善，且需要 CPU 卸載。`llama3.1:8b` 在本系統無法完成任何搬移（大量參數錯誤）。

## 14. 系統限制

- 一次 run 適合約 10 個檔案；更多時可能超過步數或 context。
- 分類不保證正確；模型常依檔名判斷而不讀內容，也可能搬動指令範圍外的檔案。
- 模型摘要可能與實際不符；以搬移筆數與 `log` 為準。
- 只解析 `.txt`、`.md` 與有文字層的 `.pdf`，不做 OCR。
- 同名衝突只回報，不自動改名。
- 不支援同時執行兩個 run；搬移前的同名檢查與實際搬移之間有極短的空檔。
- 搬移工作區內的 symlink 時，搬走的是它指向的檔案。
- 沒有權限進入的資料夾會被 `scan` 略過而不回報。
- agent 可能誤用 `undo_last_action` 來解決同名衝突（每次 run 上限 3 次）。

## 15. 安裝與操作

系統需求：Podman（rootless 即可）、host 上的 Ollama、`qwen3:8b`，建議 8 GB VRAM。

```bash
ollama pull qwen3:8b
git clone https://github.com/passin0/file-indexer.git
cd file-indexer
podman build -t file-indexer .
./scripts/reset_demo.sh
podman run --rm --network=host -v "$PWD/demo_workspace:/workspace" file-indexer check
podman run --rm --network=host -v "$PWD/demo_workspace:/workspace" file-indexer run "把課程講義和論文分開整理"
podman run --rm -v "$PWD/demo_workspace:/workspace" file-indexer undo
podman run --rm --entrypoint python file-indexer -m pytest -q
```

環境變數、預期輸出與除錯建議見 [README](../README.md)。
