from __future__ import annotations

from langchain_ollama import ChatOllama

from file_indexer.config import LLM_NUM_PREDICT, LLM_REASONING, LLM_SEED, LLM_TEMPERATURE, Config


def build_llm(cfg: Config) -> ChatOllama:
    return ChatOllama(
        model=cfg.ollama_model,
        base_url=cfg.ollama_base_url,
        temperature=LLM_TEMPERATURE,
        seed=LLM_SEED,
        num_ctx=cfg.num_ctx,
        num_predict=LLM_NUM_PREDICT,
        reasoning=LLM_REASONING,
        validate_model_on_init=True,
    )
