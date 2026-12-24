# File Indexer 使用指南

File Indexer 可以讓你用一句自然語言整理一個資料夾，例如「把課程講義和論文分開整理」。整理由 AI agent 負責：它會讀取檔案清單，必要時讀取檔案開頭的內容，然後建立分類資料夾、搬移檔案。

使用前請先知道這幾件事：

- **只會搬移檔案、建立資料夾。** 不會刪除、覆蓋或修改任何檔案的內容。
- **每一次搬移都有紀錄，也都能還原。** 一個指令就能把整次整理退回原狀。
- **全部在 Podman 容器內執行。** 容器只看得到你掛載進去的那一個資料夾。
- **模型在本機執行（Ollama + qwen3:8b）。** 檔案內容不會送到外部服務。

---

## 1. 事前準備

| 需要的東西 | 說明 |
|---|---|
| Podman | rootless 即可 |
| Ollama | 在 host 上執行，只聽 `127.0.0.1:11434` 即可，不需要改成 `0.0.0.0` |
| qwen3:8b 模型 | 在 host 執行 `ollama pull qwen3:8b`，約 5.2 GB |
| GPU | 建議 8 GB 以上的 VRAM。沒有 GPU 也能跑，但會慢很多 |

在 WSL 上第一次使用 rootless Podman 時，可能會看到 `"/" is not a shared mount` 的警告。請執行一次 `sudo mount --make-rshared /`，詳見第 8 節。

## 2. 安裝與建置

```bash
git clone <repo 網址> file_indexer
cd file_indexer
podman build -t file-indexer .
```

改過程式碼之後要重新 build。舊的 image 會變成 `<none>`，可以用 `podman image prune` 清掉。

## 3. 第一次試用：demo 工作區

repo 附了一個 10 個檔案的範例資料夾。建議先用它熟悉流程。

```bash
./scripts/reset_demo.sh
```

這個腳本會把 `examples/workspace_template/` 複製成 `./demo_workspace/`，可以重複執行。每次都會回到初始狀態，**原本 `demo_workspace/` 裡的內容會被清掉**。

### 3.1 檢查環境

```bash
podman run --rm --network=host -v "$PWD/demo_workspace:/workspace" file-indexer check
```

檢查工作區可寫時，`check` 會在工作區建立一個 `.fi_check_` 開頭的隱藏暫存檔，並立即刪除；不會動到你的檔案。

三項都是 `[OK]` 才能使用 `run`：

```
[OK] 工作區　可讀寫：/workspace
[OK] Ollama　可連線：http://localhost:11434
[OK] 模型　　qwen3:8b 存在
```

有 `[NG]` 時，訊息會附上排除方式，也可以看第 8 節。

### 3.2 執行一次整理

```bash
podman run --rm --network=host -v "$PWD/demo_workspace:/workspace" \
  file-indexer run "把課程講義和論文分開整理"
```

agent 會自己決定步驟，一次 run 通常十幾秒到一分鐘。第一次比較慢，因為模型要先載入 VRAM。結束時會印出 agent 的摘要，以及由程式（不是 AI）產生的固定資訊。以下是一次實際執行的輸出：

```
── Agent 回覆 ──
已整理完畢。以下是移動的文件和跳過的文件：

**移動的文件：**
- `week03_react.pdf` → `Lectures/week03_react.pdf`（課程講義）
- `week05_tools.pdf` → `Lectures/week05_tools.pdf`（課程講義）
- `doc1.txt` → `Papers/doc1.txt`（論文）
...
**跳過的文件：**
- `summary.txt` → `Papers/summary.txt`（目標資料夾已有同名檔案，無法覆蓋）

run_id：20261117-073641-56f6
狀態：completed
本次 run 的搬移筆數：6
trace 檔：workspace/.file_indexer/runs/20261117-073641-56f6.jsonl
還原指令：undo --run 20261117-073641-56f6
```

- **狀態**：
  - `completed`：正常結束。
  - `max_steps`：步數用完。已經完成的搬移會保留，可以還原。
  - `error`：例如連不上 Ollama，會一併印出原因。
- **run_id** 的時間是 UTC，比台灣時間晚 8 小時。
- 最後一行的還原指令一定會印出。如果 run 沒有搬移任何東西（例如連不上 Ollama），照著執行只會得到「沒有可還原的動作」。
- 同一個資料夾、同一句指令，AI 的結果不一定每次都相同，也不保證分類完全正確。請在結束後確認結果，不滿意就還原。

### 3.3 看看整理結果

```bash
podman run --rm -v "$PWD/demo_workspace:/workspace" file-indexer scan
podman run --rm -v "$PWD/demo_workspace:/workspace" file-indexer log
```

### 3.4 還原

```bash
# 還原最近一次 run
podman run --rm -v "$PWD/demo_workspace:/workspace" file-indexer undo

# 還原指定的 run
podman run --rm -v "$PWD/demo_workspace:/workspace" file-indexer undo --run 20261117-073641-56f6
```

還原時會把檔案搬回原位，並移除那次 run 建立的空資料夾，index 也會回到 run 之前的狀態。

如果你在 run 之後手動動過檔案，例如把已搬移的檔案又移走，或在新資料夾裡放了別的東西，還原會在第一個衝突處停下來。這時不會做任何危險的動作，會列出已還原、失敗、尚未處理的項目，方便你手動處理。

> 除了 `check` 和 `run`，其他指令都不需要連到 Ollama，所以不用加 `--network=host`。

---

## 4. 整理你自己的資料夾

把 `-v` 左邊換成你的資料夾即可：

```bash
podman run --rm --network=host -v "/path/to/你的資料夾:/workspace" \
  file-indexer run "把所有會議紀錄放到 Meetings，依年份分子資料夾"
```

建議：

- **先在複本上試。** 確認 agent 的行為符合預期後，再用在真正的資料夾。
- **只掛載要整理的那一個資料夾。** 不要掛載家目錄或整顆磁碟。容器只能存取掛載進去的範圍。
- **一次 run 大約處理 10 個檔案最合適。** 檔案太多時，模型可能超出 context 長度而忘記前面的指示，或用完步數。可以分成幾個子資料夾，各自整理。
- **指令越具體越好。** 例如寫明資料夾名稱（「放進 Lectures」），或寫明哪些檔案不要動（「只整理 PDF」）。agent 會優先沿用已經存在的資料夾。

### 寫指令的例子

| 指令 | 說明 |
|---|---|
| 把課程講義和論文分開整理 | agent 自己決定分類名稱 |
| 把 week 開頭的講義放進 Lectures | 指定範圍與目標資料夾 |
| 把 scan_0412.pdf 依內容分類 | 處理單一檔案 |
| 把 summary.txt 搬到 Papers 資料夾 | 指定搬移；同名衝突時不會覆蓋 |

---

## 5. 指令總覽

所有指令都用這個格式執行：`podman run --rm [--network=host] -v "<資料夾>:/workspace" file-indexer <子指令>`

| 子指令 | 作用 | 需要 `--network=host` |
|---|---|---|
| `check` | 檢查工作區可讀寫、Ollama 可連線、模型存在 | 是 |
| `run "<指令>" [--max-steps N]` | 依自然語言指令整理一次 | 是 |
| `scan [SUBDIR]` | 列出檔案與資料夾 | 否 |
| `search [--keyword K] [--category C]` | 查詢索引 | 否 |
| `undo [--run RUN_ID]` | 還原指定的 run；不帶參數時還原最近一個 | 否 |
| `index rebuild` | 依實際檔案重建索引 | 否 |
| `log [--limit N]` | 列出最近的搬移紀錄，預設 20 筆 | 否 |

全域選項 `--workspace PATH` 可以指定容器內的工作區路徑，預設是 `/workspace`，一般不需要改。

### search

- `--keyword` 只比對檔名本身，不比對資料夾名稱，也不分大小寫。
- `--category` 比對所在的資料夾。例如 `AI_Agent` 會符合 `AI_Agent` 與 `AI_Agent/Lectures`。
- 兩者都給時取交集。

```
$ file-indexer search --keyword paper
找到 1 筆：
  paper_reflection.txt　［分類：（根目錄）］

$ file-indexer search --category Papers
找到 1 筆：
  Papers/summary.txt　［分類：Papers］
```

索引會在每次 `run` 開始前自動同步。如果你手動新增或移動了檔案，又想馬上用 `search` 查詢，請先執行 `index rebuild`。

### 結束代碼

| 代碼 | 意義 |
|---|---|
| 0 | 成功 |
| 1 | 操作失敗，或 `run` 的狀態不是 `completed` |
| 2 | 參數錯誤 |

---

## 6. 設定（環境變數）

用 `podman run -e 變數=值` 設定，例如 `-e AGENT_MAX_STEPS=40`。

| 變數 | 預設值 | 說明 |
|---|---|---|
| `FILE_INDEXER_WORKSPACE` | `/workspace` | 工作區根目錄（容器內路徑） |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama 位址 |
| `OLLAMA_MODEL` | `qwen3:8b` | 模型名稱 |
| `OLLAMA_NUM_CTX` | `8192` | context 長度。調高可能超出 VRAM |
| `AGENT_MAX_STEPS` | `30` | 一次 run 的工具呼叫輪數上限 |
| `AGENT_UNDO_LIMIT` | `3` | agent 在一次 run 中可以自行還原的次數（主階段與檢查階段共用） |
| `AGENT_FINAL_CHECK` | `off` | `on` 或 `off`（不分大小寫，其他值會報錯）。`on` 時主階段以 completed 結束後多一個檢查階段，trace 多一個 `final_check` 事件，`run` 結束時多印「任務結束前檢查」段落 |
| `FINAL_CHECK_MAX_STEPS` | `10` | 檢查階段的工具呼叫輪數上限 |
| `AGENT_LOOP_GUARD` | `off` | `on` 或 `off`（不分大小寫，其他值會報錯）。`on` 時同一個 run 內與先前失敗呼叫相同（工具與參數完全相同）的呼叫不執行，回 `REPEATED_CALL`；變更操作成功後重置。trace 的 tool_call 多一個 `blocked` 欄位，run_end 多一個 `blocked_calls` |
| `AGENT_PLANNING` | `off` | `on` 或 `off`（不分大小寫，其他值會報錯）。`on` 時先用唯讀工具（掃描、讀內容、搜尋）產生 JSON 計畫，再交給原本的 agent 執行；計畫無效時退回原流程。trace 多一個 `plan` 事件，規劃階段的 llm_call、tool_call 多一個 `phase` 欄位（值為 `plan`；執行階段不寫出） |
| `PLANNING_MAX_STEPS` | `25` | 規劃階段的工具呼叫輪數上限，超過時退回原流程 |
| `PLANNING_CONTEXT` | `plan_only` | `plan_only` 或 `continue`（不分大小寫，其他值會報錯）。`continue` 時執行階段接續規劃階段的對話 |
| `PLANNING_REASONING` | `off` | `on` 或 `off`（不分大小寫，其他值會報錯）。`on` 時只在規劃階段開啟 thinking（num_predict 4096），耗時明顯增加 |
| `PARSE_MAX_CHARS` | `500` | 讀取檔案內容時回傳的字元上限 |
| `SCAN_MAX_FILES` | `50` | 掃描時檔案與資料夾各自的回傳上限 |

數值型的變數必須是大於 0 的整數，否則會以代碼 2 結束。

---

## 7. 它會做什麼、不會做什麼

**會做的**
- 在工作區內建立資料夾（可以多層）。
- 把檔案搬到工作區內的另一個資料夾，檔名不變。
- 讀取 `.txt`、`.md`、`.pdf` 開頭的文字，作為分類依據。

**要注意的行為**
- 搬移工作區內的 symlink 時，搬走的是它**指向的檔案**，symlink 本身會留在原地，變成斷掉的連結。這個動作一樣可以還原。scan 本身不會列出 symlink。
- 沒有權限進入的資料夾，scan 仍會列出資料夾名稱，但裡面的檔案會被默默略過，不會出現錯誤。

**不會做的**
- 刪除、覆蓋、改名，或修改檔案內容。目標資料夾已有同名檔案時，會跳過並在摘要中說明。
- 存取工作區以外的路徑。`..`、絕對路徑、指向外部的 symlink 都會被拒絕。
- 處理以 `.` 開頭的隱藏檔案或資料夾。它們不會被掃描、搬移，也不會列入索引。
- 解析其他格式的內容，例如 `.zip`、`.docx`、圖片。這些檔案仍可能依檔名被搬移；如果你不希望它們被動到，請在指令中說明。
- OCR。掃描型 PDF 沒有文字層，agent 只能依檔名判斷。

**系統自己的檔案**放在工作區內的 `.file_indexer/` 隱藏資料夾：

```
.file_indexer/
├── index.json          # 每個檔案目前的位置與分類
├── action_log.jsonl    # 所有搬移、建立資料夾與還原的紀錄（只增不改）
└── runs/<run_id>.jsonl # 每次 run 的完整過程：AI 的每個決策與工具結果
```

請不要手動修改這個資料夾。刪掉它就會失去還原紀錄。

---

## 8. 常見問題

| 症狀 | 可能原因 | 處理 |
|---|---|---|
| `check` 回報連不上 Ollama | Ollama 沒在執行，或少了 `--network=host` | 在 host 執行 `systemctl status ollama`，並確認指令有加 `--network=host` |
| `check` 回報找不到模型 | 模型還沒下載 | 在 host 執行 `ollama pull qwen3:8b` |
| 出現 `"/" is not a shared mount` 警告 | WSL 的 mount propagation 設定 | 執行 `sudo mount --make-rshared /`。要永久生效，可在 `/etc/wsl.conf` 的 `[boot]` 段落加入 `command = mount --make-rshared /` |
| 工作區出現 Permission denied | SELinux（例如 Fedora），或資料夾擁有者不符 | 在 volume 後面加 `:Z`，例如 `-v "$PWD/demo_workspace:/workspace:Z"`；並確認資料夾屬於自己 |
| 第一次 run 很慢 | 模型正在載入 VRAM | 等待即可，之後會變快 |
| run 以 `max_steps` 結束 | 檔案太多，或模型重複呼叫同一個工具 | 減少一次整理的檔案數，或用 `--max-steps` 調高上限；已完成的部分可以用 `undo` 還原 |
| `search` 找不到剛放進來的檔案 | 索引還沒同步 | 執行 `index rebuild` |
| `index.json` 損壞 | 手動編輯過，或寫入中斷 | 執行 `index rebuild`，會以實際檔案重建 |
| `undo` 回報 `UNDO_CONFLICT` | run 之後手動動過檔案或資料夾 | 依訊息把檔案放回原位，或手動處理剩下的項目 |
| 檔案被分到奇怪的地方 | AI 判斷錯誤 | 用 `undo` 還原，改用更具體的指令再跑一次 |

---

## 9. 已知限制

- 一次 run 適合處理約 10 個檔案。上限來自模型的 context 長度（8192 token）。
- 同名衝突只會跳過，不會自動改名。
- agent 不一定每次都會先讀內容再分類。檔名看起來有意義時，它可能直接依檔名判斷。
- 不支援對同一個資料夾同時執行兩個 run。run 進行中也請不要手動在工作區放入或搬動檔案：搬移前的同名檢查與實際搬移之間有極短的空檔，這段時間內放入的同名檔案可能被覆蓋。
- 分類正確率不高：固定測試集上約 74%，也可能搬動指令範圍外的檔案。數據見 [自我評估報告](documents/self_evaluation.md)。
