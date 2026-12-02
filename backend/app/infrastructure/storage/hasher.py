import hashlib
import json
from typing import Any, Union


def compute_sha256(data: Union[str, bytes, dict[str, Any]]) -> str:
    """
    Computes a SHA-256 hash for content integrity auditing.
    Explicitly noted: this is a content integrity hash, not a digital signature.
    """
    if isinstance(data, dict):
        # Deterministic canonical JSON serialization
        raw_bytes = json.dumps(data, sort_keys=True, ensure_ascii=False).encode("utf-8")
    elif isinstance(data, str):
        raw_bytes = data.encode("utf-8")
    elif isinstance(data, bytes):
        raw_bytes = data
    else:
        raw_bytes = str(data).encode("utf-8")

    return hashlib.sha256(raw_bytes).hexdigest()
