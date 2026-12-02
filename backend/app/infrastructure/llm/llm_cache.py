"""
Deterministic Record/Replay Cache for LLM Responses (CHATQA_LLM_CACHE=record|replay).

Modes (via CHATQA_LLM_CACHE env var):
  - unset / "off" : disabled (normal live calls)
  - "record"      : executes live call and writes response to cache directory
  - "replay"      : reads cached response without any network calls, pacing waits,
                    or quota ledger increments; raises RuntimeError on cache miss.
"""
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Optional, Type, TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


def get_llm_cache_mode() -> str:
    mode = os.environ.get("CHATQA_LLM_CACHE", "").strip().lower()
    if mode in ("record", "replay"):
        return mode
    return "off"


def get_llm_cache_dir() -> Path:
    explicit = os.environ.get("CHATQA_LLM_CACHE_DIR", "").strip()
    if explicit:
        return Path(explicit)
    env_ev = os.environ.get("CHATQA_EVIDENCE_DIR", "").strip()
    if env_ev:
        return Path(env_ev) / "llm_cache"
    return Path("evidence") / "llm_cache"


def compute_cache_key(
    method: str,
    model: str,
    prompt: str,
    system_prompt: Optional[str] = None,
    response_model_name: Optional[str] = None,
) -> str:
    payload = {
        "method": method,
        "model": model,
        "response_model": response_model_name or "",
        "system_prompt": system_prompt or "",
        "prompt": prompt or "",
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def load_cached_structured(
    model: str,
    prompt: str,
    response_model: Type[T],
    system_prompt: Optional[str] = None,
) -> Optional[T]:
    key = compute_cache_key(
        method="generate_structured",
        model=model,
        prompt=prompt,
        system_prompt=system_prompt,
        response_model_name=response_model.__name__,
    )
    cache_file = get_llm_cache_dir() / f"{key}.json"
    if not cache_file.is_file():
        return None
    data = json.loads(cache_file.read_text(encoding="utf-8"))
    return response_model.model_validate(data["response"])


def save_cached_structured(
    model: str,
    prompt: str,
    response_model: Type[T],
    result: T,
    system_prompt: Optional[str] = None,
) -> Path:
    key = compute_cache_key(
        method="generate_structured",
        model=model,
        prompt=prompt,
        system_prompt=system_prompt,
        response_model_name=response_model.__name__,
    )
    cache_dir = get_llm_cache_dir()
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"{key}.json"
    payload = {
        "key": key,
        "method": "generate_structured",
        "model": model,
        "response_model": response_model.__name__,
        "system_prompt": system_prompt or "",
        "prompt": prompt,
        "response": result.model_dump() if hasattr(result, "model_dump") else result,
    }
    cache_file.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return cache_file


def load_cached_text(
    model: str,
    prompt: str,
    system_prompt: Optional[str] = None,
) -> Optional[str]:
    key = compute_cache_key(
        method="generate_text",
        model=model,
        prompt=prompt,
        system_prompt=system_prompt,
        response_model_name="str",
    )
    cache_file = get_llm_cache_dir() / f"{key}.json"
    if not cache_file.is_file():
        return None
    data = json.loads(cache_file.read_text(encoding="utf-8"))
    return str(data["response"])


def save_cached_text(
    model: str,
    prompt: str,
    result: str,
    system_prompt: Optional[str] = None,
) -> Path:
    key = compute_cache_key(
        method="generate_text",
        model=model,
        prompt=prompt,
        system_prompt=system_prompt,
        response_model_name="str",
    )
    cache_dir = get_llm_cache_dir()
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"{key}.json"
    payload = {
        "key": key,
        "method": "generate_text",
        "model": model,
        "response_model": "str",
        "system_prompt": system_prompt or "",
        "prompt": prompt,
        "response": str(result),
    }
    cache_file.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return cache_file
