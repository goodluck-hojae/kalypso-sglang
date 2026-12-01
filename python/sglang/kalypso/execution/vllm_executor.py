# execution/vllm_executor.py
"""Names Kalypso's modules import from the vLLM executor, served by the SGLang one."""
from .executor import CompletionResult, LLMExecutor  # noqa: F401
from .sglang_executor import (  # noqa: F401
    ClientDisconnectedError,
    EngineDeadError,
    SGLangExecutor,
)

VLLMExecutor = SGLangExecutor
