"""Caché en disco compartido por todo el proyecto."""
from pathlib import Path
import diskcache as dc

CACHE_DIR = Path(".cache/llm")
CACHE_DIR.mkdir(parents=True, exist_ok=True)

llm_cache = dc.Cache(str(CACHE_DIR))


def clear_cache() -> None:
    llm_cache.clear()


def cache_stats() -> dict:
    return {"size": len(llm_cache), "volume_bytes": llm_cache.volume()}
