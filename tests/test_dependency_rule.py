"""依賴規則：core/ 不得 import LangChain 或 Ollama。"""

from __future__ import annotations

import ast
from pathlib import Path

CORE = Path(__file__).resolve().parents[1] / "src" / "file_indexer" / "core"
FORBIDDEN = ("langchain", "langchain_ollama", "langchain_core", "langgraph", "ollama")


def imported_modules(path: Path) -> set[str]:
    """回傳檔案中所有 import 的頂層模組名稱。"""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module.split(".")[0])
    return names


def test_core_has_python_files():
    assert list(CORE.glob("*.py"))


def test_core_does_not_import_llm_libraries():
    offenders = {
        str(p.name): sorted(imported_modules(p) & set(FORBIDDEN)) for p in CORE.glob("*.py")
    }
    assert {k: v for k, v in offenders.items() if v} == {}


def test_core_source_has_no_llm_strings():
    for p in CORE.glob("*.py"):
        text = p.read_text(encoding="utf-8")
        assert "import langchain" not in text and "from langchain" not in text, p.name
        assert "import ollama" not in text and "from ollama" not in text, p.name


def test_core_does_not_import_project_modules_outside_core():
    """core 只能用標準函式庫與 pypdf：不得 import config、agent、cli。"""
    offenders = {}
    for p in CORE.glob("*.py"):
        tree = ast.parse(p.read_text(encoding="utf-8"))
        names = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names.update(a.name for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                names.add(node.module)
        bad = sorted(n for n in names if n.startswith("file_indexer") and not n.startswith("file_indexer.core"))
        if bad:
            offenders[p.name] = bad
    assert offenders == {}
