"""Kalypso's HTTP surface and startup on SGLang's HTTP server.

The ``/v1/semantic/*`` endpoints are those of Kalypso's vLLM fork. Their bodies
read the engine through ``app.state.engine_client``, which ``init_kalypso`` sets
to an ``SGLangEngineAdapter`` so the endpoint code stays the same as on vLLM.
"""
import asyncio
import logging
import os
import uuid

import pydantic
import torch
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from transformers import AutoConfig

from kalypso import check_engine_api, interface, query
from kalypso.budget import compute_bytes_per_token
from kalypso.pin_registry import PinnedRequestRegistry
from kalypso.query_processor import QueryProcessor
from sglang.kalypso.engine_adapter import SGLangEngineAdapter
from sglang.kalypso.executor import SGLangExecutor

logger = logging.getLogger(__name__)

# Version of kalypso/engine.py (root repo) this adapter implements.
ENGINE_API = 1

kalypso_router = APIRouter()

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

    app.state.engine_client = SGLangEngineAdapter(
        tokenizer_manager=tokenizer_manager, kv_budget_bytes=budget
    )
    virtual_pinning = _env_flag("KALYPSO_VIRTUAL_PINNING", True)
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
        executor=SGLangExecutor(model=model_name),
        virtual_pinning=virtual_pinning,
        blocking=blocking,
    )
    app.state.query_processor.start_stuck_monitor(app.state.engine_client)


class UnpinPinnedRequestsRequest(pydantic.BaseModel):
    request_ids: list[str] | None = None


@kalypso_router.get("/v1/semantic/healthz")
async def semantic_healthz(raw_request: Request):
    return {
        "status": "ok",
        "component": "sglang_http_server",
        "query_processor_initialized": raw_request.app.state.query_processor is not None,
    }


@kalypso_router.get("/v1/semantic/budget")
async def semantic_budget(raw_request: Request):
    budget = await raw_request.app.state.engine_client.engine_core.call_utility_async(
        "get_kv_cache_budget"
    )
    return {"budget": budget}


@kalypso_router.get("/v1/semantic/pinned")
async def get_pinned_requests(raw_request: Request):
    pinned_requests = PinnedRequestRegistry.instance().list()
    engine_pinned = await raw_request.app.state.engine_client.engine_core.call_utility_async(
        "get_pinned_requests"
    )
    return {
        "count": len(pinned_requests),
        "pinned_requests": pinned_requests,
        "engine_pinned_requests": engine_pinned,
    }


@kalypso_router.get("/v1/semantic/scheduler_state")
async def get_scheduler_state(raw_request: Request):
    try:
        scheduler_state = await asyncio.wait_for(
            raw_request.app.state.engine_client.engine_core.call_utility_async(
                "get_scheduler_state"
            ),
            timeout=2.0,
        )
    except asyncio.TimeoutError:
        return JSONResponse(
            status_code=504,
            content={"error": "engine_unresponsive"},
        )
    return scheduler_state


@kalypso_router.post("/v1/semantic/pinned/unpin")
async def unpin_pinned_requests(
    payload: UnpinPinnedRequestsRequest,
    raw_request: Request,
):
    current_pinned = PinnedRequestRegistry.instance().list()
    current_ids = [item["request_id"] for item in current_pinned]
    current_id_set = set(current_ids)

    request_ids = payload.request_ids if payload.request_ids is not None else current_ids
    request_ids = [request_id for request_id in request_ids if request_id in current_id_set]

    if not request_ids:
        return {
            "unpinned_count": 0,
            "unpinned_request_ids": [],
            "remaining_pinned_requests": current_pinned,
        }

    try:
        await asyncio.wait_for(
            raw_request.app.state.engine_client.engine_core.call_utility_async(
                "unpin_requests",
                request_ids,
            ),
            timeout=2.0,
        )
    except asyncio.TimeoutError:
        return JSONResponse(
            status_code=504,
            content={
                "error": "engine_unresponsive",
                "unpinned_count": 0,
                "requested_request_ids": request_ids,
                "remaining_pinned_requests": PinnedRequestRegistry.instance().list(),
            },
        )

    for request_id in request_ids:
        PinnedRequestRegistry.instance().remove(request_id)
    remaining_pinned = PinnedRequestRegistry.instance().list()

    return {
        "unpinned_count": len(request_ids),
        "unpinned_request_ids": request_ids,
        "remaining_pinned_requests": remaining_pinned,
    }


@kalypso_router.post("/v1/semantic/query")
async def semantic_query(
    sem_request: interface.SemanticQueryRequest,
    raw_request: Request,
):
    started = asyncio.get_running_loop().time()
    print("=== Semantic Execute Request ===")
    print("Query:")
    print(sem_request.ops)
    print("data_path:")
    print(sem_request.data_path)
    print("================================")
    _query = query.Query(sem_request.ops, sem_request.data_path)

    processor = raw_request.app.state.query_processor
    if processor is None:
        return JSONResponse(status_code=503, content={"error": "kalypso_disabled"})
    out_ctxs = await processor.execute(
        raw_request,
        _query,
        blocking=sem_request.blocking,
    )

    results = []
    for ctx in out_ctxs:
        outputs = []
        for item in ctx.output:
            if isinstance(item, dict) and len(item) == 1:
                op_name, value = next(iter(item.items()))
                outputs.append({"op": op_name, "value": value})
            else:
                outputs.append({"op": "unknown", "value": item})

        results.append(
            {
                "idx": getattr(ctx.state, "idx", None),
                "input_context": getattr(ctx.input, "data", None),
                "right_input_context": getattr(ctx.input, "right_data", None),
                "outputs": outputs,
            }
        )

    elapsed = asyncio.get_running_loop().time() - started
    return {
        "request_id": uuid.uuid4().hex,
        "model_name": processor.model_name,
        "data_path": sem_request.data_path,
        "ops": sem_request.ops,
        "blocking": sem_request.blocking,
        "num_output_rows": len(out_ctxs),
        "latency_sec": round(elapsed, 3),
        "results": results,
    }
