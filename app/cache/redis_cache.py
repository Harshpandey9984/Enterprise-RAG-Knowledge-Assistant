from __future__ import annotations

import hashlib
import json
import logging
from typing import Any, Protocol

logger = logging.getLogger(__name__)


class CacheBackend(Protocol):
    def get_corpus_version(self) -> int: ...

    def bump_corpus_version(self) -> int: ...

    def get_json(self, key: str) -> dict[str, Any] | None: ...

    def set_json(self, key: str, value: dict[str, Any], ttl_seconds: int) -> None: ...

    def make_query_key(
        self,
        *,
        corpus_version: int,
        mode: str,
        top_k: int,
        query: str,
        document_ids: list[str] | None = None,
        general_fallback: bool = False,
    ) -> str: ...

    def health_check(self) -> bool: ...


def build_query_cache_key(
    *,
    corpus_version: int,
    mode: str,
    top_k: int,
    query: str,
    document_ids: list[str] | None = None,
    general_fallback: bool = False,
) -> str:
    normalized_query = " ".join(query.strip().lower().split())
    doc_scope = ",".join(sorted(document_ids)) if document_ids else "*"
    raw = f"p2|v{corpus_version}|{mode}|{top_k}|{doc_scope}|gf={int(general_fallback)}|{normalized_query}"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    return f"rag:v{corpus_version}:q:{digest}"


class RedisCacheBackend:
    """Redis cache using atomic corpus-version key namespacing for O(1) invalidation."""

    VERSION_KEY = "rag:corpus_version"

    def __init__(self, redis_url: str) -> None:
        import redis

        self._client = redis.Redis.from_url(
            redis_url,
            decode_responses=True,
            socket_connect_timeout=2.0,
            socket_timeout=2.0,
        )

    def get_corpus_version(self) -> int:
        try:
            self._client.setnx(self.VERSION_KEY, 1)
            val = self._client.get(self.VERSION_KEY)
            return int(val) if val is not None else 1
        except Exception as exc:
            logger.warning("Redis get_corpus_version fallback to 1: %s", exc)
            return 1

    def bump_corpus_version(self) -> int:
        try:
            self._client.setnx(self.VERSION_KEY, 1)
            return int(self._client.incr(self.VERSION_KEY))
        except Exception as exc:
            logger.warning("Redis bump_corpus_version failed: %s", exc)
            return 1

    def get_json(self, key: str) -> dict[str, Any] | None:
        try:
            raw = self._client.get(key)
            if raw is None:
                return None
            return json.loads(raw)
        except Exception as exc:
            logger.warning("Redis get_json failed: %s", exc)
            return None

    def set_json(self, key: str, value: dict[str, Any], ttl_seconds: int) -> None:
        try:
            self._client.setex(key, ttl_seconds, json.dumps(value))
        except Exception as exc:
            logger.warning("Redis set_json failed: %s", exc)

    def make_query_key(
        self,
        *,
        corpus_version: int,
        mode: str,
        top_k: int,
        query: str,
        document_ids: list[str] | None = None,
        general_fallback: bool = False,
    ) -> str:
        return build_query_cache_key(
            corpus_version=corpus_version,
            mode=mode,
            top_k=top_k,
            query=query,
            document_ids=document_ids,
            general_fallback=general_fallback,
        )

    def health_check(self) -> bool:
        try:
            return bool(self._client.ping())
        except Exception:
            return False


class InMemoryCacheBackend:
    """In-memory corpus-versioned cache for unit tests and local dev without Redis."""

    def __init__(self) -> None:
        self._version = 1
        self._store: dict[str, dict[str, Any]] = {}

    def get_corpus_version(self) -> int:
        return self._version

    def bump_corpus_version(self) -> int:
        self._version += 1
        return self._version

    def get_json(self, key: str) -> dict[str, Any] | None:
        return self._store.get(key)

    def set_json(self, key: str, value: dict[str, Any], ttl_seconds: int) -> None:
        self._store[key] = value

    def make_query_key(
        self,
        *,
        corpus_version: int,
        mode: str,
        top_k: int,
        query: str,
        document_ids: list[str] | None = None,
        general_fallback: bool = False,
    ) -> str:
        return build_query_cache_key(
            corpus_version=corpus_version,
            mode=mode,
            top_k=top_k,
            query=query,
            document_ids=document_ids,
            general_fallback=general_fallback,
        )

    def health_check(self) -> bool:
        return True
