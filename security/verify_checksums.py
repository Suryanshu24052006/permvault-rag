"""Check that everything we download is pinned, and that local model files match (OWASP LLM04).

Usage: python -m security.verify_checksums [--require-models NAME ...]
"""

import argparse
import re
import sys
from pathlib import Path

from pipelines.models import MODELS_DIR, ChecksumError, load_lock, verify_files

ROOT = Path(__file__).parents[1]
SHA256 = re.compile(r"[0-9a-f]{64}")
SHA1 = re.compile(r"[0-9a-f]{40}")
USES = re.compile(r"^\s*-?\s*uses:\s*(\S+)", re.MULTILINE)
IMAGE = re.compile(r"^\s*(?:image:|FROM)\s+(\S+)(?:\s+AS\s+(\S+))?", re.MULTILINE | re.IGNORECASE)


def lock_problems() -> list[str]:
    problems = []
    for name, entry in load_lock(ROOT / "models.lock.json").items():
        if not SHA1.fullmatch(entry["revision"]):
            problems.append(f"models.lock.json: {name} is not pinned to a commit")
        if not entry["files"]:
            problems.append(f"models.lock.json: {name} lists no files")
        for file, digest in entry["files"].items():
            if not SHA256.fullmatch(digest):
                problems.append(f"models.lock.json: {name}/{file} has no SHA-256")
            if Path(file).suffix in {".bin", ".pt", ".pkl", ".pickle"}:
                problems.append(f"models.lock.json: {name}/{file} is a pickle, which can run code")
    return problems


def action_problems(text: str, where: str) -> list[str]:
    return [
        f"{where}: {use} is not pinned to a commit"
        for use in USES.findall(text)
        if not use.startswith("./") and not SHA1.fullmatch(use.rpartition("@")[2])
    ]


def image_problems(text: str, where: str) -> list[str]:
    problems, stages = [], set()
    for image, stage in IMAGE.findall(text):
        if image not in stages and not re.search(r"@sha256:[0-9a-f]{64}$", image):
            problems.append(f"{where}: {image} is not pinned to a digest")
        stages.add(stage)
    return problems


def repository_problems() -> list[str]:
    problems = lock_problems()
    for path in sorted((ROOT / ".github" / "workflows").glob("*.yml")):
        text = path.read_text("utf-8")
        problems += action_problems(text, path.name) + image_problems(text, path.name)
    dockerfiles = [*sorted((ROOT / "apps").glob("*/Dockerfile")), ROOT / "deploy" / "Dockerfile"]
    for path in [ROOT / "docker-compose.yml", *dockerfiles]:
        problems += image_problems(path.read_text("utf-8"), str(path.relative_to(ROOT)))
    for name in ("uv.lock", "pnpm-lock.yaml"):
        if not (ROOT / name).is_file():
            problems.append(f"{name} is missing")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-models", nargs="*", default=[])
    args = parser.parse_args()
    problems = repository_problems()
    checked = []
    for name, entry in load_lock(ROOT / "models.lock.json").items():
        folder = MODELS_DIR / name
        if folder.is_dir() or name in args.require_models:
            try:
                verify_files(folder, entry["files"])
                checked.append(name)
            except ChecksumError as exc:
                problems.append(str(exc))
    print("\n".join(problems) or "Supply-chain check passed.")
    print(f"Model files verified: {', '.join(checked) or 'none present locally'}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
