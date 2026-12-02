import pytest
from backend.app.infrastructure.storage.hasher import compute_sha256


def test_sha256_computation():
    hash1 = compute_sha256("hello world")
    assert len(hash1) == 64
    # Deterministic output
    assert hash1 == compute_sha256("hello world")
    assert hash1 != compute_sha256("hello world!")


def test_sha256_dict_serialization():
    data_a = {"b": 2, "a": 1}
    data_b = {"a": 1, "b": 2}
    # Keys sorted canonically: both should yield identical hash
    assert compute_sha256(data_a) == compute_sha256(data_b)
