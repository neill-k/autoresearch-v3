from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path


def _atomic_write_text(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as handle:
        handle.write(text)
        temp_path = Path(handle.name)
    os.replace(temp_path, path)
    return path


def write_json(path: str | Path, payload: object) -> Path:
    target = Path(path)
    return _atomic_write_text(target, json.dumps(payload, indent=2, sort_keys=True) + "\n")


def write_text(path: str | Path, text: str) -> Path:
    target = Path(path)
    return _atomic_write_text(target, text)


def append_jsonl(path: str | Path, payload: object) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a") as handle:
        handle.write(json.dumps(payload, sort_keys=True) + "\n")
    return target


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def file_metadata(root: Path, path: Path) -> dict[str, object]:
    rel = path.relative_to(root).as_posix()
    text = path.read_text()
    return {
        "path": rel,
        "bytes": len(text.encode("utf-8")),
        "sha256": sha256_text(text),
    }


def contract_snapshot(root: str | Path) -> dict[str, object]:
    repo_root = Path(root).resolve()
    files: dict[str, dict[str, object]] = {}
    for rel in ("AGENTS.md", ".codex/config.toml"):
        path = repo_root / rel
        if path.exists():
            files[rel] = file_metadata(repo_root, path)

    for skill_base in (repo_root / ".codex" / "skills", repo_root / ".agents" / "skills"):
        if not skill_base.exists():
            continue
        for skill_path in sorted(skill_base.rglob("SKILL.md")):
            files[skill_path.relative_to(repo_root).as_posix()] = file_metadata(repo_root, skill_path)

    home = Path.home()
    for rel in (".codex/config.toml",):
        path = home / rel
        if path.exists():
            files[f"~/{rel}"] = {
                "path": f"~/{rel}",
                "bytes": len(path.read_text().encode("utf-8")),
                "sha256": sha256_text(path.read_text()),
            }
    for skill_base in (home / ".codex" / "skills", home / ".agents" / "skills"):
        if not skill_base.exists():
            continue
        for skill_path in sorted(skill_base.rglob("SKILL.md")):
            home_rel = f"~/{skill_path.relative_to(home).as_posix()}"
            files[home_rel] = {
                "path": home_rel,
                "bytes": len(skill_path.read_text().encode("utf-8")),
                "sha256": sha256_text(skill_path.read_text()),
            }

    return {"files": files}
