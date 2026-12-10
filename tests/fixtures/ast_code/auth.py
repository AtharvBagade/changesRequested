"""Token cache fixture for the AST chunker tests."""

import time
from dataclasses import dataclass

DEFAULT_TTL = 60


def now() -> float:
    return time.time()


@dataclass
class TokenCache:
    """Caches one token until it expires."""

    token: str
    expires_at: float

    @property
    def expired(self) -> bool:
        return self.expires_at <= now()

    def refresh(
        self,
        token: str,
        ttl: float = DEFAULT_TTL,
    ) -> None:
        self.token = token
        self.expires_at = now() + ttl

    class Error(Exception):
        """Raised when a refresh fails."""

        code = 1


async def fetch(url: str) -> str:
    return url


if __name__ == "__main__":
    print(TokenCache("t", now()).expired)
