# execution/sglang_executor.py
"""SGLang backend for Kalypso's ``LLMExecutor``.

Same surface as the vLLM executor it replaces: LLM calls go in-process through
SGLang's OpenAI serving handlers on ``app.state``, and pin/unpin goes through the
engine adapter on ``app.state.engine_client`` (see ``sglang.kalypso.engine_adapter``).
"""
import json
import os
from uuid import uuid4

from fastapi import Request
from pydantic import BaseModel
from starlette.responses import Response

from sglang.kalypso import budget as _budget
from sglang.kalypso import op_usage
from sglang.kalypso.pin_registry import PinnedRequestRegistry
from sglang.srt.entrypoints.openai.protocol import (
    ChatCompletionRequest,
    CompletionRequest,
    ErrorResponse,
)

from .executor import CompletionResult, LLMExecutor


class ClientDisconnectedError(RuntimeError):
    """The semantic query's HTTP client disconnected, so the LLM call was cancelled."""


class EngineDeadError(RuntimeError):
    """Stands in for vLLM's EngineDeadError in Kalypso's stuck monitor; never raised here."""


class SGLangExecutor(LLMExecutor):

    UNPIN_FUNCTION = "unpin_request"
    LOG = False
    MAX_TOKENS = 16384

    @classmethod
    def _log(cls, message: str):
        if cls.LOG:
            print(message)

    @staticmethod
    def _owner_key(raw_request: Request) -> str:
        return str(id(raw_request))

    def __init__(self, model: str):
        self.model = model

    @staticmethod
    def _repetition_penalty() -> float:
        # Paper setting is 1.3, except 1.0 for MEDEC and Qwen ContractNLI (runaway outputs).
        return float(os.environ.get("KALYPSO_REPPEN", "1.3"))

    @staticmethod
    def _sglang_priority(priority: int):
        # Kalypso follows vLLM, where a lower value is more urgent; SGLang schedules
        # higher values first by default, so the sign flips here.
        # KALYPSO_PRIORITY=off sends no priority at all (same class as any other
        # client request); =flat sends a constant 0 for every Kalypso request.
        mode = os.environ.get("KALYPSO_PRIORITY", "on").lower()
        if mode == "off":
            return None
        if mode == "flat":
            return 0
        return -int(priority)

    @staticmethod
    def _tag_admit_entry(rid: str):
        """Live-memory admission: name the task's first request so its admission entry is dropped once the engine has it."""
        entry = _budget._ADMIT_ENTRY.get()
        if entry is not None and entry in _budget._UNSEEN and _budget._UNSEEN[entry][1] is None:
            _budget._UNSEEN[entry][1] = rid
            return entry
        return None

    def _build_chat_request(self, message, max_tokens, pin, priority, rid):
        return ChatCompletionRequest(
            model=self.model,
            messages=message,
            max_tokens=min(max_tokens, self.MAX_TOKENS),
            temperature=0.0,
            seed=42,
            top_p=1.0,
            frequency_penalty=0.5,
            repetition_penalty=self._repetition_penalty(),
            priority=self._sglang_priority(priority),
            pinned=pin,
            rid=rid,
        )

    def _build_request(self, prompt, max_tokens, pin, priority, rid):
        return CompletionRequest(
            model=self.model,
            prompt=prompt,
            max_tokens=min(max_tokens, self.MAX_TOKENS),
            temperature=0.0,
            seed=42,
            top_p=1.0,
            frequency_penalty=0.5,
            repetition_penalty=self._repetition_penalty(),
            priority=self._sglang_priority(priority),
            pinned=pin,
            rid=rid,
        )

    async def execute(
        self,
        raw_request: Request,
        prompt,
        max_tokens: int,
        pin: bool = False,
        priority: int = 0,
    ) -> CompletionResult:
        llm_func = self.complete if type(prompt) is str else self.chatcomplete
        return await llm_func(
            raw_request=raw_request,
            prompt=prompt,
            max_tokens=max_tokens,
            pin=pin,
            priority=priority,
        )

    @staticmethod
    async def _decode(result, raw_request: Request) -> dict:
        """The JSON body of a serving handler's reply, or the error it stands for."""
        if isinstance(result, ErrorResponse):
            if await raw_request.is_disconnected():
                raise ClientDisconnectedError("client disconnected; LLM call cancelled")
            raise RuntimeError(f"sglang request failed: {result.message}")
        if isinstance(result, Response):
            return json.loads(result.body)
        if isinstance(result, BaseModel):
            return result.model_dump()
        raise TypeError(f"unexpected serving reply type {type(result).__name__}")

    async def chatcomplete(
        self,
        raw_request: Request,
        prompt,
        max_tokens: int,
        pin: bool = False,
        priority: int = 0,
    ) -> CompletionResult:
        rid = f"chatcmpl-{uuid4().hex}"
        req = self._build_chat_request(prompt, max_tokens, pin, priority, rid)
        entry = self._tag_admit_entry(rid)
        prompt_items = len(prompt) if isinstance(prompt, list) else 1
        self._log(
            "[sglang-exec] "
            f"submit kind=chat "
            f"max_tokens={max_tokens} "
            f"pin={pin} "
            f"priority={priority} "
            f"prompt_items={prompt_items}"
        )

        try:
            result = await raw_request.app.state.openai_serving_chat.handle_request(
                req, raw_request
            )
        finally:
            _budget.drop_admit_entry(entry)

        data = await self._decode(result, raw_request)
        op_usage.record(data.get("usage"))
        request_id = data["id"]
        self._log(
            "[sglang-exec] "
            f"decoded kind=chat "
            f"request_id={request_id} "
            f"finish_reason={data['choices'][0].get('finish_reason', '')}"
        )
        if pin:
            PinnedRequestRegistry.instance().add(
                request_id,
                kind="chat",
                max_tokens=max_tokens,
                owner_key=self._owner_key(raw_request),
            )

        return CompletionResult(
            text=data["choices"][0]["message"]["content"],
            request_id=request_id,
            finish_reason=data["choices"][0].get("finish_reason", ""),
        )

    async def complete(
        self,
        *,
        raw_request: Request,
        prompt,
        max_tokens: int,
        pin: bool = False,
        priority: int = 0,
    ) -> CompletionResult:
        rid = f"cmpl-{uuid4().hex}"
        req = self._build_request(prompt, max_tokens, pin, priority, rid)
        entry = self._tag_admit_entry(rid)
        prompt_len = len(prompt) if isinstance(prompt, str) else 1
        self._log(
            "[sglang-exec] "
            f"submit kind=completion "
            f"max_tokens={max_tokens} "
            f"pin={pin} "
            f"priority={priority} "
            f"prompt_len={prompt_len}"
        )

        try:
            result = await raw_request.app.state.openai_serving_completion.handle_request(
                req, raw_request
            )
        finally:
            _budget.drop_admit_entry(entry)

        data = await self._decode(result, raw_request)
        op_usage.record(data.get("usage"))
        request_id = data["id"]
        self._log(
            "[sglang-exec] "
            f"decoded kind=completion "
            f"request_id={request_id} "
            f"finish_reason={data['choices'][0].get('finish_reason', '')}"
        )
        if pin:
            PinnedRequestRegistry.instance().add(
                request_id,
                kind="completion",
                max_tokens=max_tokens,
                owner_key=self._owner_key(raw_request),
            )

        return CompletionResult(
            text=data["choices"][0]["text"],
            request_id=request_id,
            finish_reason=data["choices"][0].get("finish_reason", ""),
        )

    async def unpin(self, raw_request: Request, request_id: str):
        engine = raw_request.app.state.engine_client
        self._log(f"[sglang-exec] unpin submit request_id={request_id}")
        await engine.engine_core.call_utility_async(
            SGLangExecutor.UNPIN_FUNCTION,
            request_id,
        )
        self._log(f"[sglang-exec] unpin done request_id={request_id}")
        PinnedRequestRegistry.instance().remove(request_id)

    async def abort(self, raw_request: Request, request_id: str):
        engine = raw_request.app.state.engine_client
        await engine.abort(request_id)
