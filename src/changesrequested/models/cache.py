"""On-disk response cache, so reruns of the same call are free.

One JSON file per call at `<directory>/<key>.json`. The key is a SHA-256 of the
prompt, the schema's JSON schema and the full model entry from config.yaml
(minus its prices, which do not change a response). A cache may carry a `salt`
that also goes into the key: the Study B runner salts each run with its run
index, so the 3 runs per case are separate calls while a rerun of the same run
index is still a hit. With no salt the key is unchanged.
The cache stores the raw completion, not the parsed object, so a changed
schema or validator never reads a stale parse.
"""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

from pydantic import BaseModel

from changesrequested.config import PRICE_FIELDS, AnyModel
from changesrequested.models.base import RawCompletion, Usage

# Relative to the working directory. Gitignored.
DEFAULT_CACHE_DIR = Path(".chreq-cache/responses")


class ResponseCache:
    def __init__(
        self, directory: Path = DEFAULT_CACHE_DIR, salt: str | None = None
    ) -> None:
        self.directory = directory
        self.salt = salt

    @staticmethod
    def key(
        prompt: str,
        schema: type[BaseModel],
        entry: AnyModel,
        salt: str | None = None,
    ) -> str:
        payload = {
            "prompt": prompt,
            "schema": schema.model_json_schema(),
            "entry": entry.model_dump(mode="json", exclude=set(PRICE_FIELDS)),
        }
        if salt is not None:
            payload["salt"] = salt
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
