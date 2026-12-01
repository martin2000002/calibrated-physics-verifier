"""SHA-256 hex digests of files and text."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Final

CHUNK_BYTES = 1 << 20
SHA256_PATTERN: Final = r"^[0-9a-f]{64}$"
"""A lowercase hex SHA-256 digest, as a pydantic ``Field(pattern=...)``."""


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_if_file(path: Path) -> str | None:
    return file_sha256(path) if path.is_file() else None


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def bytes_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()
