"""On-disk response cache, so reruns of the same call are free.

One JSON file per call at `<directory>/<key>.json`. The key is a SHA-256 of the
prompt, the schema's JSON schema and the full model entry from config.yaml.
The cache stores the raw completion, not the parsed object, so a changed
schema or validator never reads a stale parse.
"""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

from pydantic import BaseModel

from changesrequested.config import CloudModel, LocalModel
from changesrequested.models.base import RawCompletion, Usage

# Relative to the working directory. Gitignored.
DEFAULT_CACHE_DIR = Path(".chreq-cache/responses")


class ResponseCache:
    def __init__(self, directory: Path = DEFAULT_CACHE_DIR) -> None:
        self.directory = directory

    @staticmethod
    def key(
        prompt: str, schema: type[BaseModel], entry: CloudModel | LocalModel
    ) -> str:
        payload = {
            "prompt": prompt,
            "schema": schema.model_json_schema(),
            "entry": entry.model_dump(mode="json"),
        }
        blob = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def _path(self, key: str) -> Path:
        return self.directory / f"{key}.json"

    def get(self, key: str) -> RawCompletion | None:
        path = self._path(key)
        if not path.exists():
            return None
        data = json.loads(path.read_text())
        return RawCompletion(
            text=data["text"],
            usage=Usage(**data["usage"]),
            latency_s=data["latency_s"],
            error=data["error"],
        )

    def put(self, key: str, raw: RawCompletion) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self._path(key)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(raw), ensure_ascii=False))
        tmp.replace(path)
