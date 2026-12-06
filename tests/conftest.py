"""pytest 共用 fixture：每個測試都在 tmp_path 建立獨立的工作區。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from file_indexer.core.ops import Ops
from file_indexer.core.store import Store
from file_indexer.core.workspace import Workspace

FIXTURES = Path(__file__).parent / "fixtures"
RUN = "20261120-143012-a3f9"


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """工作區根目錄。"""
    r = tmp_path / "ws"
    r.mkdir()
    return r


@pytest.fixture
def ws(root: Path) -> Workspace:
    """Workspace 物件。"""
    return Workspace(root)


@pytest.fixture
def store(ws: Workspace) -> Store:
    """Store 物件。"""
    return Store(ws)


@pytest.fixture
def ops(ws: Workspace, store: Store) -> Ops:
    """Ops 物件，使用預設上限。"""
    return Ops(ws, store, parse_max_chars=500, scan_max_files=50, undo_limit=3)


def make(root: Path, rel: str, content: str | bytes = "x") -> Path:
    """在工作區建立檔案（含上層資料夾）。"""
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(content, bytes):
        p.write_bytes(content)
    else:
        p.write_text(content, encoding="utf-8")
    return p


def snapshot(root: Path) -> dict:
    """記錄工作區的可見檔案、資料夾、index 與 log，用來比對「沒有變化」。"""
    state = root / ".file_indexer"
    files = sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file() and ".file_indexer" not in p.parts)
    dirs = sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_dir() and ".file_indexer" not in p.parts)
    index = (state / "index.json").read_text(encoding="utf-8") if (state / "index.json").exists() else None
    log = (state / "action_log.jsonl").read_text(encoding="utf-8") if (state / "action_log.jsonl").exists() else None
    return {"files": files, "dirs": dirs, "index": index, "log": log}


def index_files(store: Store) -> dict:
    """回傳 index 的 files，去掉時間欄位以便比較。"""
    files = store.load_index()["files"]
    return {k: {kk: vv for kk, vv in v.items() if kk != "indexed_at"} for k, v in files.items()}


def log_lines(store: Store) -> list[dict]:
    """回傳 action log 的所有紀錄。"""
    if not store.log_path.exists():
        return []
    return [json.loads(line) for line in store.log_path.read_text(encoding="utf-8").splitlines() if line]
