import logging
import os

import torch
from transformers import AutoConfig

from kalypso import check_engine_api
from kalypso.budget import compute_bytes_per_token
from kalypso.query_processor import QueryProcessor
from kalypso.routes import router as kalypso_router  # noqa: F401
from sglang.kalypso.engine import SGLangEngine

logger = logging.getLogger(__name__)

ENGINE_API = 2

_TORCH_DTYPES = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "half": torch.float16,
    "float32": torch.float32,
}


def _env_flag(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() not in ("0", "false", "no", "off", "")


def _kv_dtype(server_args) -> torch.dtype:
    """The KV-cache element dtype, resolved like SGLang does: kv_cache_dtype,
    else the model dtype, else the checkpoint's torch_dtype."""
    name = server_args.kv_cache_dtype
    if name == "auto":
        name = server_args.dtype
    if name == "auto":
        name = str(AutoConfig.from_pretrained(server_args.model_path).torch_dtype)
    name = name.replace("torch.", "")
    if name not in _TORCH_DTYPES:
        raise ValueError(f"Kalypso's KV budget does not support kv dtype {name!r}")
    return _TORCH_DTYPES[name]


async def init_kalypso(app, global_state) -> None:
    """Create the query processor on ``app.state`` (None when KALYPSO_ENABLE=0)."""
    app.state.query_processor = None
    if not _env_flag("KALYPSO_ENABLE", True):
        logger.info("Kalypso disabled by KALYPSO_ENABLE")
        return
    check_engine_api(ENGINE_API)

    tokenizer_manager = global_state.tokenizer_manager
    server_args = tokenizer_manager.server_args
    model_name = server_args.model_path
    capacity_tokens = int(global_state.scheduler_info["max_total_num_tokens"])
    # 11-20: KALYPSO_BUDGET_TOKENS caps Kalypso's admission budget below the engine pool (e.g. pool at
    # mem 0.9, query budget 152K/87K/43K/21K; the rest of the pool stays free for other traffic). Unset = pool size.
    budget_override = os.environ.get("KALYPSO_BUDGET_TOKENS")
    if budget_override:
        logger.info("Kalypso budget override: %s tokens (engine pool %d tokens)", budget_override, capacity_tokens)
        capacity_tokens = min(capacity_tokens, int(budget_override))
    bytes_per_token = compute_bytes_per_token(model_name, _kv_dtype(server_args))
    # Kalypso budgets in bytes; the scheduler's capacity already covers all ranks.
    budget = capacity_tokens * bytes_per_token

    virtual_pinning = _env_flag("KALYPSO_VIRTUAL_PINNING", False)
    blocking = _env_flag("KALYPSO_BLOCKING", False)
    logger.info(
        "Kalypso query processor: model=%s kv_capacity=%d tokens x %d B = %.2f GiB "
        "virtual_pinning=%s blocking=%s",
        model_name,
        capacity_tokens,
        bytes_per_token,
        budget / 1024**3,
        virtual_pinning,
        blocking,
    )
    app.state.query_processor = QueryProcessor(
        model_name=model_name,
        budget=budget,
        engine=SGLangEngine(tokenizer_manager, model_name),
        virtual_pinning=virtual_pinning,
        blocking=blocking,
    )
    app.state.query_processor.start_stuck_monitor()
