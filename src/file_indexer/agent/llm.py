"""建立 ChatOllama，所有參數由 config 提供。"""

from __future__ import annotations

from langchain_ollama import ChatOllama

from file_indexer.config import LLM_NUM_PREDICT, LLM_REASONING, LLM_SEED, LLM_TEMPERATURE, Config


def build_llm(cfg: Config, reasoning: bool = LLM_REASONING, num_predict: int = LLM_NUM_PREDICT) -> ChatOllama:
    """依設定建立 ChatOllama；模型不存在或連不上時在這裡就拋出例外。

    reasoning、num_predict 只有規劃階段（PLANNING_REASONING=on）會傳入非預設值。"""
    return ChatOllama(
        model=cfg.ollama_model,
        base_url=cfg.ollama_base_url,
        temperature=LLM_TEMPERATURE,
        seed=LLM_SEED,
        num_ctx=cfg.num_ctx,
        num_predict=num_predict,
        reasoning=reasoning,
        validate_model_on_init=True,
    )
