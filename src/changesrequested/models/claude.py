"""Claude adapter, using the Anthropic SDK's structured outputs.

The SDK reads ANTHROPIC_API_KEY from the environment. No temperature is sent:
current Anthropic API versions reject sampling parameters, so the provider
default is the lowest setting available (see docs/spec/agent.md).
"""

import time

import anthropic
from anthropic import transform_schema
from pydantic import BaseModel

from changesrequested.config import CloudModel, LocalModel
from changesrequested.models.base import BaseAdapter, RawCompletion, Usage
from changesrequested.models.cache import ResponseCache

MAX_TOKENS = 16000


class ClaudeAdapter(BaseAdapter):
    def __init__(
        self,
        entry: CloudModel | LocalModel,
        cache: ResponseCache | None = None,
        client: anthropic.Anthropic | None = None,
    ) -> None:
        super().__init__(entry, cache)
        self._client = client

    @property
    def client(self) -> anthropic.Anthropic:
        # Created on first use, so a cache hit never needs a key.
        if self._client is None:
            self._client = anthropic.Anthropic()
        return self._client

    def _complete(self, prompt: str, schema: type[BaseModel]) -> RawCompletion:
        start = time.perf_counter()
        response = self.client.messages.create(
            model=self.entry.model,
            max_tokens=MAX_TOKENS,
            messages=[{"role": "user", "content": prompt}],
            output_config={
                "format": {"type": "json_schema", "schema": transform_schema(schema)}
            },
        )
        latency_s = time.perf_counter() - start
        text = "".join(block.text for block in response.content if block.type == "text")
        error = None
        if response.stop_reason in ("refusal", "max_tokens"):
            error = f"stop_reason={response.stop_reason}"
        return RawCompletion(
            text=text,
            usage=Usage(
                tokens_in=response.usage.input_tokens,
                tokens_out=response.usage.output_tokens,
            ),
            latency_s=latency_s,
            error=error,
        )
