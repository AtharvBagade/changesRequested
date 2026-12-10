"""Local model adapter, for Ollama or vLLM through their OpenAI-compatible API.

Local servers need no key, so the client gets a placeholder. Structured output
uses `response_format` with a JSON schema; if a server ignores it, the text
still goes through validation and a mismatch is reported as a failure.

The context window is a server setting: Ollama's OpenAI-compatible API ignores
`num_ctx`, so start the server with OLLAMA_CONTEXT_LENGTH set (see
docs/local-model.md). Quantization is not exposed by this API either; Ollama
reports it under `details.quantization_level` from its native `/api/show`.
"""

import time

import openai
from pydantic import BaseModel

from changesrequested.config import CloudModel, LocalModel
from changesrequested.models.base import BaseAdapter, RawCompletion, Usage
from changesrequested.models.cache import ResponseCache

MAX_TOKENS = 16000
PLACEHOLDER_KEY = "not-needed"
UNFINISHED = ("length", "content_filter")


class LocalAdapter(BaseAdapter):
    def __init__(
        self,
        entry: CloudModel | LocalModel,
        cache: ResponseCache | None = None,
        client: openai.OpenAI | None = None,
    ) -> None:
        super().__init__(entry, cache)
        self._client = client

    @property
    def client(self) -> openai.OpenAI:
        # Created on first use, so a cache hit never needs the server.
        if self._client is None:
            if not isinstance(self.entry, LocalModel):
                raise TypeError(f"'{self.entry.name}' is not a local model entry")
            self._client = openai.OpenAI(
                base_url=self.entry.endpoint, api_key=PLACEHOLDER_KEY
            )
        return self._client

    def _complete(self, prompt: str, schema: type[BaseModel]) -> RawCompletion:
        start = time.perf_counter()
        response = self.client.chat.completions.create(
            model=self.entry.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=MAX_TOKENS,
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": schema.__name__,
                    "schema": schema.model_json_schema(),
                },
            },
        )
        latency_s = time.perf_counter() - start
        choice = response.choices[0]
        error = None
        if choice.finish_reason in UNFINISHED:
            error = f"finish_reason={choice.finish_reason}"
        usage = response.usage
        return RawCompletion(
            text=choice.message.content or "",
            usage=Usage(
                tokens_in=usage.prompt_tokens if usage else 0,
                tokens_out=usage.completion_tokens if usage else 0,
            ),
            latency_s=latency_s,
            error=error,
        )
