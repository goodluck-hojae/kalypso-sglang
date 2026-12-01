"""SGLang adapter for the Kalypso core (the `kalypso` package from the root repo, installed separately).

server.py          /v1/semantic/* routes and init_kalypso (hooked in from srt/entrypoints/http_server.py)
engine_adapter.py  SGLangEngineAdapter: the vLLM-style engine_client surface the core calls
executor.py        SGLangExecutor: Kalypso's LLMExecutor on SGLang's OpenAI serving handlers
"""
