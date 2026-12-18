"""Finished works live outside the removable transcription queue."""

from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path


def work_dir(root: Path, work_id: str) -> Path:
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", work_id):
        raise FileNotFoundError("作品编号无效")
    directory = root / work_id
    if directory.resolve() != root.resolve() / work_id:
        raise FileNotFoundError("作品路径无效")
    return directory


def for_run(run: Path) -> Path:
    run = run.resolve()
    return work_dir(run.parent.parent / "works", run.name)


def _file(directory: Path, name: str) -> Path:
    path = directory / name
    if path.resolve().parent != directory.resolve() or not path.is_file():
        raise FileNotFoundError(name)
    return path


def _manifest(directory: Path) -> dict:
    data = json.loads(_file(directory, "preview.json").read_text(encoding="utf-8-sig"))
    if data.get("id") != directory.name or not isinstance(data.get("rows"), list):
        raise ValueError("作品索引无效")
    return data


def work_asset(directory: Path, asset: str) -> Path:
    data = _manifest(directory)
    if asset == "srt":
        asset = data["srt"]
        if asset not in {"bilingual.srt", "source.srt", "english.srt"}:
            raise FileNotFoundError(asset)
    elif asset == "media":
        asset = "output.mp4" if data["burned"] else data.get("proof_media", "")
        if asset != "output.mp4" and not re.fullmatch(r"source\.[a-z0-9]{1,8}", asset):
            raise FileNotFoundError(asset)
    elif asset == "cover":
        asset = "cover.jpg"
    elif asset == "output.mp4":
        if not data["burned"]:
            raise FileNotFoundError(asset)
    elif asset not in {"reviewed.ass", "reviewed.json"}:
        raise FileNotFoundError(asset)
    return _file(directory, asset)


def work_info(directory: Path, *, with_rows: bool = False) -> dict:
    data = _manifest(directory)
    stat = (directory / "preview.json").stat()
    info = {k: v for k, v in data.items() if k not in {"rows", "proof_media", "source_ref"}}
    media = _file(directory, "output.mp4" if data["burned"] else data.get("proof_media", ""))
    info.update(version=f"{stat.st_mtime_ns}-{stat.st_size}", updated_at=stat.st_mtime,
                poster=(directory / "cover.jpg").is_file(), cue_count=len(data["rows"]),
                size_bytes=media.stat().st_size)
    if with_rows:
        info["rows"] = data["rows"]
    return info


def list_works(root: Path) -> list[dict]:
    works = []
    for index in root.glob("*/preview.json"):
        try:
            works.append(work_info(work_dir(root, index.parent.name)))
        except (OSError, ValueError, KeyError, TypeError):
            # Drafts, interrupted first deliveries and broken albums are not previews.
            continue
    return sorted(works, key=lambda w: w["updated_at"], reverse=True)


def link_or_copy(source: Path, dest: Path) -> None:
    """Preserve the independent directory entry if a rough job is removed."""
    try:
        os.link(source, dest)
    except OSError:
        if dest.exists():
            raise
        # E.g. an imported original on another volume.
        shutil.copy2(source, dest)


def record_metadata(directory: Path, job: dict, title: str | None, source: Path, data: dict) -> None:
    source_title = job.get("media_name") or source.name
    data.update(id=directory.name, title=title or source_title, source_title=source_title,
                source_ref=str(source.resolve()), source_url=job.get("source_url") or "")


def save_files(directory: Path, stage: Path, data: dict, previous: dict) -> None:
    # Only our named media/subtitle artifacts are replaced. cover.jpg and
    # publication receipts are owned independently of the subtitle revision.
    if data["burned"]:
        (stage / "output.mp4").replace(directory / "output.mp4")
    for item in stage.iterdir():
        if item.name not in {"preview.json", "cover.jpg"}:
            item.replace(directory / item.name)
    cover = stage / "cover.jpg"
    if cover.is_file() and not (directory / "cover.jpg").exists():
        cover.replace(directory / "cover.jpg")
    index = stage / "preview.json"
    index.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    index.replace(directory / "preview.json")
    # Keep only the video needed to play the current revision.
    obsolete = (previous.get("proof_media") if data["burned"]
                else "output.mp4" if previous.get("burned") else None)
    if obsolete and (obsolete == "output.mp4" or re.fullmatch(r"source\.[a-z0-9]{1,8}", obsolete)):
        (directory / obsolete).unlink(missing_ok=True)
