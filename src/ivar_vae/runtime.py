"""Process-level setup shared by the scripts and the tests."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def configure_jax(cache_dir: str | Path | None = None) -> Path:
    """Turn on JAX's persistent compilation cache.

    Compilation is the dominant cost of a short run, and every run of one model
    configuration compiles the same programs. With the cache, they are compiled once and
    reused by every later process. Set ``IVAR_VAE_JAX_CACHE`` to move the cache.
    """
    import jax

    cache = Path(cache_dir or os.environ.get("IVAR_VAE_JAX_CACHE", ROOT / ".jax_cache"))
    cache.mkdir(parents=True, exist_ok=True)
    jax.config.update("jax_compilation_cache_dir", str(cache))
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
    return cache
