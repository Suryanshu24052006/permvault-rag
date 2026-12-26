"""Models load only from the revision and checksums pinned in models.lock.json."""

import hashlib
import json
import os
from pathlib import Path
from typing import TypedDict

LOCK_PATH = Path(os.environ.get("PERMVAULT_MODELS_LOCK", "models.lock.json"))
MODELS_DIR = Path(os.environ.get("PERMVAULT_MODELS_DIR", "data/models"))


class ModelLock(TypedDict):
    repo: str
    revision: str
    license: str
    files: dict[str, str]


class ChecksumError(RuntimeError):
    """A model file does not match its pinned checksum."""


def load_lock(path: Path = LOCK_PATH) -> dict[str, ModelLock]:
    lock: dict[str, ModelLock] = json.loads(path.read_text("utf-8"))
    return lock


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def verify_files(folder: Path, files: dict[str, str]) -> None:
    for name, expected in files.items():
        path = folder / name
        if not path.is_file():
            raise ChecksumError(f"{path} is missing")
        if sha256(path) != expected:
            raise ChecksumError(f"{path} does not match its pinned checksum")


def ensure_model(name: str) -> Path:
    """Download at the pinned revision if needed, verify every file, return the folder."""
    entry = load_lock()[name]
    folder = MODELS_DIR / name
    if not all((folder / f).is_file() for f in entry["files"]):
        from huggingface_hub import snapshot_download

        snapshot_download(
            entry["repo"],
            revision=entry["revision"],
            allow_patterns=list(entry["files"]),
            local_dir=folder,
        )
    verify_files(folder, entry["files"])
    return folder
