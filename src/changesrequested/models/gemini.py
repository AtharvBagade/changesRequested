"""Gemini adapter, using the Google GenAI SDK's JSON response mode.

The key comes from GEMINI_API_KEY in the environment only. Temperature is 0
and the output limit matches the Claude adapter. Thinking tokens count in
`tokens_out`, as they do for Claude (see docs/spec/agent.md).
"""

import os
import time
from typing import Any

from google import genai
from google.genai import types
from pydantic import BaseModel

from changesrequested.config import CloudModel, LocalModel
from changesrequested.models.base import BaseAdapter, RawCompletion, Usage
from changesrequested.models.cache import ResponseCache

MAX_TOKENS = 16000
KEY_ENV = "GEMINI_API_KEY"


class MissingKeyError(Exception):
    """GEMINI_API_KEY is not set."""


class GeminiAdapter(BaseAdapter):
    def __init__(
        self,
        entry: CloudModel | LocalModel,
        cache: ResponseCache | None = None,
        client: genai.Client | None = None,
    ) -> None:
        super().__init__(entry, cache)
        self._client = client

    @property
    def client(self) -> genai.Client:
        # Created on first use, so a cache hit never needs a key. The key is
        # passed explicitly so GOOGLE_API_KEY or Vertex settings can't win.
        if self._client is None:
            key = os.environ.get(KEY_ENV)
            if not key:
                raise MissingKeyError(f"{KEY_ENV} is not set")
            self._client = genai.Client(api_key=key, vertexai=False)
        return self._client

    def _complete(self, prompt: str, schema: type[BaseModel]) -> RawCompletion:
        start = time.perf_counter()
        response = self.client.models.generate_content(
            model=self.entry.model,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.0,
                max_output_tokens=MAX_TOKENS,
                response_mime_type="application/json",
                response_json_schema=schema.model_json_schema(),
            ),
        )
        latency_s = time.perf_counter() - start
        text, error = _text_and_error(response)
        return RawCompletion(
            text=text, usage=_usage(response), latency_s=latency_s, error=error
        )


def _text_and_error(response: Any) -> tuple[str, str | None]:
    """The answer text, and an error if the call was blocked or unfinished."""
    if not response.candidates:
        feedback = response.prompt_feedback
        reason = feedback.block_reason if feedback is not None else None
        return "", f"block_reason={_name(reason)}"
    candidate = response.candidates[0]
    parts = candidate.content.parts if candidate.content is not None else None
    text = "".join(
        part.text for part in parts or [] if part.text and not part.thought
    )
    reason = candidate.finish_reason
    error = None if _name(reason) == "STOP" else f"finish_reason={_name(reason)}"
    return text, error


def _usage(response: Any) -> Usage:
    meta = response.usage_metadata
    if meta is None:
        return Usage()
    answer = meta.candidates_token_count or 0
    thoughts = meta.thoughts_token_count or 0
    return Usage(tokens_in=meta.prompt_token_count or 0, tokens_out=answer + thoughts)


def _name(value: Any) -> str:
    return getattr(value, "name", None) or str(value)
