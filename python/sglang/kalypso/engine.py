import json
import os
from uuid import uuid4

from pydantic import BaseModel
from starlette.responses import Response

from kalypso.engine import CompletionResult, Engine
from sglang.srt.entrypoints.openai.protocol import (
    ChatCompletionRequest,
    CompletionRequest,
    ErrorResponse,
)
from sglang.srt.managers.io_struct import KalypsoPinControlReqInput

MAX_TOKENS = 16384


class ClientDisconnectedError(RuntimeError):
    pass


def _repetition_penalty() -> float:
    return float(os.environ.get("KALYPSO_REPPEN", "1.3"))


def _priority(priority: int):
    # SGLang runs higher values first; Kalypso uses lower = more urgent.
    mode = os.environ.get("KALYPSO_PRIORITY", "on").lower()
    if mode == "off":
        return None
    if mode == "flat":
        return 0
    return -int(priority)


class SGLangEngine(Engine):
    name = "sglang"

    def __init__(self, tokenizer_manager, model: str):
        self.tokenizer_manager = tokenizer_manager
        self.model = model

    async def generate(self, raw_request, prompt, max_tokens, pin=False, priority=0):
        sampling = dict(
            model=self.model,
            max_tokens=min(max_tokens, MAX_TOKENS),
            temperature=0.0,
            seed=42,
            top_p=1.0,
            frequency_penalty=0.5,
            repetition_penalty=_repetition_penalty(),
            priority=_priority(priority),
            pinned=pin,
        )
        if isinstance(prompt, str):
            req = CompletionRequest(prompt=prompt, rid=f"cmpl-{uuid4().hex}", **sampling)
            handler = raw_request.app.state.openai_serving_completion
        else:
            req = ChatCompletionRequest(messages=prompt, rid=f"chatcmpl-{uuid4().hex}", **sampling)
            handler = raw_request.app.state.openai_serving_chat
        data = await self._decode(await handler.handle_request(req, raw_request), raw_request)
        choice = data["choices"][0]
        return CompletionResult(
            text=choice["text"] if isinstance(prompt, str) else choice["message"]["content"],
            request_id=data["id"],
            finish_reason=choice.get("finish_reason", ""),
            usage=data.get("usage") or {},
        )

    async def unpin(self, request_ids):
        await self._pin_control("unpin", rids=list(request_ids))

    async def pinned_requests(self):
        return (await self._pin_control("list")).pinned

    async def scheduler_state(self):
        return (await self._pin_control("list")).state

    @property
    def errored(self):
        return self.tokenizer_manager.gracefully_exit

    async def _pin_control(self, action, rids=None):
        outputs = await self.tokenizer_manager.kalypso_pin_control(
            KalypsoPinControlReqInput(action=action, rids=rids)
        )
        return outputs[0]

    @staticmethod
    async def _decode(result, raw_request) -> dict:
        if isinstance(result, ErrorResponse):
            if await raw_request.is_disconnected():
                raise ClientDisconnectedError("client disconnected; LLM call cancelled")
            raise RuntimeError(f"sglang request failed: {result.message}")
        if isinstance(result, Response):
            return json.loads(result.body)
        if isinstance(result, BaseModel):
            return result.model_dump()
        raise TypeError(f"unexpected serving reply type {type(result).__name__}")
