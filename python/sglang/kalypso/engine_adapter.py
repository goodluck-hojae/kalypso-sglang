"""vLLM engine-client surface for Kalypso on SGLang.

Kalypso's query processor and HTTP endpoints reach the engine through
``app.state.engine_client.engine_core.call_utility_async(name, *args)``, the
surface of vLLM's AsyncLLM. This adapter answers those utility names from SGLang:
the KV budget comes from the scheduler's token capacity, and pin control goes
through the ``KalypsoPinControlReqInput`` scheduler message.
"""
from sglang.srt.managers.io_struct import KalypsoPinControlReqInput


class _EngineCore:
    def __init__(self, adapter: "SGLangEngineAdapter"):
        self._adapter = adapter

    async def call_utility_async(self, name: str, *args):
        return await self._adapter.call_utility(name, *args)


class SGLangEngineAdapter:
    def __init__(self, *, tokenizer_manager, kv_budget_bytes: int):
        self.tokenizer_manager = tokenizer_manager
        self.kv_budget_bytes = kv_budget_bytes
        self.engine_core = _EngineCore(self)

    @property
    def errored(self) -> bool:
        return self.tokenizer_manager.gracefully_exit

    async def abort(self, request_id: str) -> None:
        self.tokenizer_manager.abort_request(rid=request_id)

    async def _pin_control(self, action: str, rids=None):
        outputs = await self.tokenizer_manager.kalypso_pin_control(
            KalypsoPinControlReqInput(action=action, rids=rids)
        )
        return outputs[0]

    async def call_utility(self, name: str, *args):
        if name == "get_kv_cache_budget":
            return self.kv_budget_bytes
        if name == "unpin_request":
            return (await self._pin_control("unpin", rids=[args[0]])).unpinned
        if name == "unpin_requests":
            return (await self._pin_control("unpin", rids=list(args[0]))).unpinned
        if name == "get_pinned_requests":
            return (await self._pin_control("list")).pinned
        if name == "get_scheduler_state":
            return (await self._pin_control("list")).state
        if name == "get_prefill_tokens_scheduled":
            # SGLang keeps no such counter; the query stats skip it when None.
            return None
        raise ValueError(f"unsupported engine utility on SGLang: {name}")
