"""Prepare a time-coded source for an agent, then export its edited subtitles."""

from __future__ import annotations

import argparse
import filecmp
import json
import math
import os
import shutil
import sys
from bisect import bisect_right
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from ..subtitle.export import format_ass_time, format_srt_time
from . import works
from .ffmpeg import burn_ass_subtitles, burn_ass_subtitles_clip, probe_media_duration, probe_video_size

SPEAKER_COLORS = {
    "Vedal": "C2FAC0", "Neuro": "D9BEFF", "Camila": "FFCEF4",
    "Evil": "B49FFF", "Cerber": "D8D9FF", "SmugAlana": "FFDFBE",
}


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def checked_rows(payload: list) -> list[dict]:
    if not isinstance(payload, list) or not payload:
        raise ValueError("字幕稿应为非空 JSON 数组")
    result = []
    ids = set()
    for index, item in enumerate(payload, 1):
        if not isinstance(item, dict):
            raise ValueError(f"第 {index} 条字幕应为对象")
        # The first two published reviews predate stable IDs. Never rewrite them on export.
        cue_id = item.get("id", f"cue_{index:04d}")
        if not isinstance(cue_id, str) or not cue_id.strip() or cue_id in ids:
            raise ValueError(f"第 {index} 条字幕的 ID 为空或重复：{cue_id!r}")
        ids.add(cue_id)
        start, end = item.get("start"), item.get("end")
        if not all(type(t) in (float, int) and math.isfinite(t) for t in (start, end)) or not 0 <= start < end:
            raise ValueError(f"{cue_id} 的 start/end 必须为有效秒数且结束晚于开始")
        if not isinstance(item.get("en"), str) or not item["en"].strip():
            raise ValueError(f"{cue_id} 缺少原话 en")
        if not isinstance(item.get("zh", ""), str):
            raise ValueError(f"{cue_id} 的 zh 应为字符串")
        who = item.get("who")
        if who is not None and not isinstance(who, str):
            raise ValueError(f"{cue_id} 的 who 应为说话人名称或空值")
        lane = item.get("lane", "bottom")
        if lane not in ("top", "bottom"):
            raise ValueError(f"{cue_id} 的 lane 应为 top 或 bottom")
        source = item.get("source")
        if not isinstance(source, list) or not all(type(n) is int and n >= 1 for n in source):
            raise ValueError(f"{cue_id} 的 source 应为从 1 起算的原分段序号数组，补句可用 []")
        result.append(dict(item, id=cue_id, who=(who or "").strip(), lane=lane, en=item["en"].strip(), zh=item.get("zh", "").strip()))
    return result


def source_segments(run: Path) -> tuple[Path, list[dict]]:
    candidates = [run / name for name in ("segments.source.json", "segments_original.json", "segments.json")]
    source = next((p for p in candidates if p.is_file()), None)
    if source is None:
        raise ValueError(f"{run} 下未找到转录分段，请先转录")
    raw = read_json(source)
    if not isinstance(raw, list) or not all(isinstance(item, dict) for item in raw):
        raise ValueError(f"{source} 应为转录分段数组")
    return source, raw


def prepare(run: Path, output: Path) -> None:
    source, raw = source_segments(run)
    job_file = run / "job.json"
    job = read_json(job_file) if job_file.is_file() else {}
    names = (job.get("subtitle_style") or {}).get("speaker_names") or {}
    rows = []
    for index, item in enumerate(raw, 1):
        speaker = item.get("speaker") or ""
        rows.append({
            "id": item.get("id") or f"seg_{index:04d}", "start": item.get("start"), "end": item.get("end"),
            "who": names.get(speaker) or (speaker if speaker != "S00" else ""),
            "en": item.get("text"), "zh": "", "lane": "bottom", "source": [index],
        })
    checked_rows(rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        with output.open("x", encoding="utf-8") as handle:
            json.dump(rows, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
    except FileExistsError:
        raise ValueError(f"请继续编辑已有审校稿，或另选输出位置：{output}") from None
    print(f"{source} → {output} ({len(rows)})")
    if job.get("input_path"):
        print(f"原片：{job['input_path']}")


def review_hints(run: Path, review: Path | None) -> dict:
    """Locate evidence already on disk. A missing score is not an ASR warning."""
    _, source = source_segments(run)
    if review:
        rows = checked_rows(read_json(review))
    else:
        rows = checked_rows([
            dict(id=r.get("id") or f"seg_{n:04d}", start=r.get("start"), end=r.get("end"),
                 who=r.get("speaker"), en=r.get("text"), source=[n])
            for n, r in enumerate(source, 1)
        ])
    intervals = []
    findings = []
    active = []
    for row in sorted(rows, key=lambda r: r["start"]):
        start, end = row["start"], row["end"]
        if intervals and start <= intervals[-1][1]:
            intervals[-1][1] = max(end, intervals[-1][1])
        else:
            intervals.append([start, end])
        active = [r for r in active if r["end"] > start]
        others = [r for r in active if r["who"] != row["who"] or r["lane"] != row["lane"]]
        if others:
            findings.append(dict(kind="overlap", start=start, end=min(end, max(r["end"] for r in others)),
                                 cues=[r["id"] for r in others] + [row["id"]]))
        active.append(row)
        flags = set()
        for n in row["source"]:
            if n <= len(source):
                flags.update(source[n - 1].get("quality_flags") or ())
        flags.discard("quality_unavailable")
        if flags:
            findings.append(dict(kind="asr_flag", start=start, end=end, cues=[row["id"]], flags=sorted(flags), text=row["en"]))

    words_file = run / "raw_words.json"
    words = read_json(words_file) if words_file.is_file() else []
    starts = [a for a, _ in intervals]
    by_start = sorted(rows, key=lambda r: r["start"])
    by_end = sorted(rows, key=lambda r: r["end"])
    cue_starts = [r["start"] for r in by_start]
    cue_ends = [r["end"] for r in by_end]
    gap = []
    last_interval = None
    # A 100 ms allowance at each cue boundary avoids reporting timestamp rounding
    # as missing speech. Keep separate silent stretches even if both lack cues.
    for a, b, text in sorted(words, key=lambda w: w[0]):
        if not text.strip():
            continue
        mid = (a + b) / 2
        index = bisect_right(starts, mid + .1) - 1
        if index >= 0 and mid <= intervals[index][1] + .1:
            continue
        if gap and (index != last_interval or a - gap[-1][1] > .65):
            findings.append(gap_hint(gap))
            gap = []
        gap.append((a, b, text))
        last_interval = index
    if gap:
        findings.append(gap_hint(gap))
    for finding in findings:
        if finding["kind"] != "uncovered_words":
            continue
        left = bisect_right(cue_ends, finding["start"]) - 1
        right = bisect_right(cue_starts, finding["end"])
        finding["before"] = by_end[left]["id"] if left >= 0 else None
        finding["after"] = by_start[right]["id"] if right < len(by_start) else None
    return {"cue_count": len(rows), "word_timestamps_available": bool(words),
            "windows": sorted(findings, key=lambda r: (r["start"], r["end"]))}


def gap_hint(words: list[tuple]) -> dict:
    return {"kind": "uncovered_words", "start": words[0][0], "end": max(w[1] for w in words),
            "text": "".join(w[2] for w in words).strip()}


def apply_translations(review: Path, patch: Path) -> int:
    """Apply a batch once. Conflicting or stale rows abort the whole patch."""
    before = review.read_bytes()
    payload = json.loads(before.decode("utf-8-sig"))
    rows = checked_rows(payload)
    positions = {row["id"]: i for i, row in enumerate(rows)}
    edits = read_json(patch)
    if not isinstance(edits, list) or not edits:
        raise ValueError("译文补丁应为非空数组")
    seen = set()
    changed = 0
    for edit in edits:
        if not isinstance(edit, dict) or set(edit) != {"id", "en", "old_zh", "zh"}:
            raise ValueError("译文补丁每条需要 id、en、old_zh、zh")
        key = edit["id"]
        if not all(isinstance(value, str) for value in edit.values()) or not edit["zh"].strip():
            raise ValueError("译文补丁字段须为文本，zh 不能为空")
        if key in seen or key not in positions:
            raise ValueError(f"重复或不存在的字幕 ID：{key}")
        seen.add(key)
        index = positions[key]
        row = rows[index]
        if row["en"] != edit["en"].strip() or row["zh"] not in (edit["old_zh"].strip(), edit["zh"].strip()):
            raise ValueError(f"{key} 的原话或已有译文已变，请读取当前稿再应用")
        if row["zh"] != edit["zh"].strip():
            payload[index]["zh"] = edit["zh"].strip()
            changed += 1
    if not changed:
        return 0
    # Keep old-format records intact (including absent IDs and unknown fields).
    with TemporaryDirectory(dir=review.parent) as temp:
        updated = Path(temp) / "review.json"
        updated.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        # Serialize concurrent patch publishers. An interrupted process can leave
        # the marker, but cannot publish a partial JSON. Editors outside this CLI
        # do not take the lock; also compare bytes before replacing.
        marker = review.with_name(f".{review.name}.lock")
        try:
            lock_fd = os.open(marker, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            raise ValueError(f"另一编辑正在提交；稍后重试。若已确认编辑进程退出，可移除 {marker}") from None
        try:
            if review.read_bytes() != before:
                raise ValueError("审校稿同时发生变化，请重新读取后重试")
            updated.replace(review)
        finally:
            os.close(lock_fd)
            marker.unlink()
    return changed


def srt_texts(rows: list[dict]) -> tuple[str, str]:
    # Re-slice overlaps at each boundary. Players that replace the previous SRT
    # cue then still display both the dialogue and the simultaneous alert.
    starts = defaultdict(list)
    ends = defaultdict(list)
    for row in rows:
        start = round(row["start"] * 1000)
        end = max(start + 1, round(row["end"] * 1000))
        starts[start].append(row)
        ends[end].append(row["id"])
    times = sorted(starts.keys() | ends.keys())
    active = {}
    source_blocks, bilingual_blocks = [], []
    for a, b in zip(times, times[1:]):
        for cue_id in ends.get(a, ()):
            active.pop(cue_id)
        for row in starts.get(a, ()):
            active[row["id"]] = row
        if not active:
            continue
        timing = f"{len(source_blocks) + 1}\n{format_srt_time(a / 1000)} --> {format_srt_time(b / 1000)}\n"
        original, bilingual = [], []
        for row in sorted(active.values(), key=lambda r: r["lane"] != "top"):
            prefix = f"【{row['who']}】" if row["who"] else ""
            en = " ".join(row["en"].split())
            original.append(prefix + en)
            if row["zh"]:
                bilingual.extend((prefix + " ".join(row["zh"].split()), en))
            else:
                bilingual.append(prefix + en)
        source_blocks.append(timing + "\n".join(original))
        bilingual_blocks.append(timing + "\n".join(bilingual))
    return "\n\n".join(source_blocks) + "\n", "\n\n".join(bilingual_blocks) + "\n"


def ass_text(rows: list[dict], size: tuple[int, int], bottom_margin: int | None) -> str:
    width, height = size
    font = max(12, round(height * .043))
    top = max(4, round(height * .035))
    bottom = round(height * 48 / 1080) if bottom_margin is None else bottom_margin
    if not 0 <= bottom < height:
        raise ValueError(f"--bottom-margin 应在 0 到 {height - 1} 像素之间")
    side = round(width * .05)
    lines = [
        "[Script Info]", "ScriptType: v4.00+", f"PlayResX: {width}", f"PlayResY: {height}", "WrapStyle: 0",
        "ScaledBorderAndShadow: yes", "", "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, "
        "Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
    ]
    for name, alignment, margin in (("Dialogue", 2, bottom), ("Background", 8, top)):
        lines.append(f"Style: {name},Microsoft YaHei,{font},&H00FFFFFF,&H00FFFFFF,&H00141414,&H80101010,"
                     f"-1,0,0,0,100,100,0,0,1,{max(1, round(font / 16))},1,{alignment},{side},{side},{margin},1")
    lines.extend(("", "[Events]", "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text"))
    default_font = font
    for row in rows:
        # Per-cue override in source-frame pixels; keep the choice on a re-burn.
        font = row.get("font_size", default_font)
        if type(font) is not int or not 1 <= font <= height:
            raise ValueError(f"{row['id']} 的 font_size 超出画面")
        small_font = max(10, round(font * .74))
        who = row["who"]
        label = (rf"{{\fs{small_font}\c&H{SPEAKER_COLORS.get(who, 'EBDAC4')}&}}" + ass_literal(who) + "  ") if who else ""
        content = label + rf"{{\fs{font}\c&HFFFFFF&}}" + ass_literal(row["zh"] or row["en"])
        if row["zh"]:
            content += rf"\N{{\fs{small_font}\b0\c&HF9F6F4&}}" + ass_literal(row["en"])
        start = round(row["start"] * 100)
        end = max(start + 1, round(row["end"] * 100))
        style = "Background" if row["lane"] == "top" else "Dialogue"
        override = row.get("margin_v", 0)
        if type(override) is not int or not 0 <= override < height:
            raise ValueError(f"{row['id']} 的 margin_v 超出画面")
        lines.append(f"Dialogue: 0,{format_ass_time(start / 100)},{format_ass_time(end / 100)},{style},{who.replace(',', '，')},0,0,{override},,{content}")
    return "\n".join(lines) + "\n"


def ass_literal(text: str) -> str:
    return " ".join(text.split()).translate(str.maketrans({"\\": "＼", "{": "｛", "}": "｝"}))


def export(
    review: Path, directory: Path, video: Path | None, burn: Path | None, lang: str,
    margin: int | None, *, clip: tuple[float, float] | None = None, workbench: bool = False,
) -> None:
    rows = checked_rows(read_json(review))
    if video is not None and not video.is_file():
        raise ValueError(f"找不到原片：{video}")
    if burn and (video is None or burn.suffix.lower() != ".mp4"):
        raise ValueError("烧录需要 --video 原片和扩展名为 .mp4 的 --burn 输出路径")
    if clip is not None:
        start, end = clip
        if video is None or not all(map(math.isfinite, clip)) or start < 0 or end - start < 0.1:
            raise ValueError("剪辑需要原片和至少 0.1 秒的有效起止时间")
        duration = probe_media_duration(video)
        if duration is not None and end > duration + 0.05:
            raise ValueError("剪辑结束时间超出原片")
        rows = [
            dict(row, start=max(row["start"], start) - start, end=min(row["end"], end) - start)
            for row in rows if row["start"] < end and row["end"] > start
        ]
        if not rows:
            raise ValueError("选定时间范围内没有字幕")
    if workbench and burn and any(not row["zh"] for row in rows):
        raise ValueError("交付双语成片前，请补全选段内的译文，或明确指定 --clip 起止秒")
    src, bilingual = srt_texts(rows)
    name = "english.srt" if lang.lower().split("-")[0] == "en" else "source.srt"
    files = {name: src, "reviewed.ass": ass_text(rows, probe_video_size(video) if video else (1920, 1080), margin)}
    if any(row["zh"] for row in rows):
        files["bilingual.srt"] = bilingual
        missing = [row["id"] for row in rows if not row["zh"]]
        if missing:
            limit = "（仅列前 20 个 ID，可在稿中查找空白 zh）" if len(missing) > 20 else ""
            print(f"{len(missing)} 条暂无译文，保留原话{limit}：{', '.join(missing[:20])}", file=sys.stderr)
    if workbench:
        # Snapshot the exact rendered rows, including the clip's local time base.
        # Make the index visible last. The editor's source timeline remains intact.
        files["preview.json"] = json.dumps({
            "clip": clip, "bottom_margin": margin, "burned": bool(burn),
            "srt": "bilingual.srt" if "bilingual.srt" in files else name,
            "rows": [{k: r[k] for k in ("id", "start", "end", "who", "en", "zh", "lane")} for r in rows],
        }, ensure_ascii=False)
    inputs = {review.resolve()}
    if video:
        inputs.add(video.resolve())
    outputs = [directory / filename for filename in files]
    if burn:
        outputs.append(burn)
    if any(path.resolve() in inputs for path in outputs) or len(set(p.resolve() for p in outputs)) != len(outputs):
        raise ValueError("输出路径与原片、审校稿或其他输出重合")
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory) as stage:
        subtitles = Path(stage)
        for filename, data in files.items():
            (subtitles / filename).write_text(data, encoding="utf-8" if filename.endswith(".json") else "utf-8-sig")
        if burn:
            burn.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=burn.parent) as render_stage:
                rendered = Path(render_stage) / "output.mp4"
                if clip is None:
                    burn_ass_subtitles(video, subtitles / "reviewed.ass", rendered)
                else:
                    burn_ass_subtitles_clip(
                        video, subtitles / "reviewed.ass", rendered,
                        start=clip[0], end=clip[1], size_conscious=True,
                    )
                rendered.replace(burn)
        for filename in files:
            (subtitles / filename).replace(directory / filename)
    if not workbench:
        for path in outputs:
            print(path)


def _job_source(run: Path, job: dict) -> Path:
    path = Path(job["input_path"])
    return path if path.is_absolute() else run.parent.parent / path


def _preserve_media(path: Path, stage: Path, data: dict) -> None:
    if not data["burned"]:
        from re import fullmatch
        suffix = path.suffix.lower()
        if not fullmatch(r"\.[a-z0-9]{1,8}", suffix):
            raise ValueError("需有扩展名的原片以保留校订预览")
        data["proof_media"] = "source" + suffix
        works.link_or_copy(path, stage / data["proof_media"])


def _preserve_cover(run: Path, job: dict, directory: Path, stage: Path) -> None:
    source = Path(job.get("thumbnail_path") or "")
    if not source.is_absolute():
        source = run.parent.parent / source
    if (not (directory / "cover.jpg").exists() and source.is_file()
            and source.suffix.lower() in {".jpg", ".jpeg"}):
        shutil.copy2(source, stage / "cover.jpg")


def _same_data(a: Path, b: Path) -> bool:
    return b.is_file() and (a.samefile(b) or filecmp.cmp(a, b, shallow=False))


def migrate_work(run: Path, title: str | None = None) -> Path:
    """Move *only* a registered whole delivery, preserving its exact bytes and clip clock."""
    run = run.resolve()
    directory = works.for_run(run)
    index = directory / "preview.json"
    legacy = run / "agent"
    old_index = legacy / "preview.json"
    if not old_index.is_file():
        if index.is_file():
            works.work_info(directory)
            return directory
        raise ValueError(f"{run.name} 尚无已登记的旧交付")
    if legacy.resolve().parent != run or old_index.resolve().parent != legacy:
        raise ValueError("旧交付路径超出任务目录")
    data = read_json(old_index)
    if type(data.get("burned")) is not bool or not isinstance(data.get("rows"), list) or not data["rows"]:
        raise ValueError("旧交付缺少已校订的时间轴")
    if data.get("srt") not in {"english.srt", "bilingual.srt", "source.srt"}:
        raise ValueError("旧交付缺少有效 SRT")
    names = {"reviewed.json", "reviewed.ass", data["srt"]}
    if data["burned"]:
        names.add("output.mp4")
    for lang in ("english.srt", "source.srt"):
        if (legacy / lang).is_file():
            names.add(lang)
    if index.is_file():
        # A retry can finish cleaning an interrupted migration, never displace
        # an independently modified or newer production work.
        info = works.work_info(directory, with_rows=True)
        if any(info.get(k) != data.get(k) for k in ("rows", "srt", "burned", "clip")):
            raise ValueError(f"{directory} 已有不同版本；保留两边以供核对")
        for name in names:
            old = legacy / name
            if old.is_file() and not _same_data(old, directory / name):
                raise ValueError(f"旧交付与成片库的 {name} 不一致，未覆盖")
    else:
        for name in names:
            old = legacy / name
            if not old.is_file() or old.resolve().parent != legacy:
                raise ValueError(f"旧交付缺少独立的 {name}")
            if (directory / name).is_file() and not _same_data(old, directory / name):
                raise ValueError(f"成片目录已有不同的 {name}，取消迁移")
        job = read_json(run / "job.json")
        source = _job_source(run, job)
        directory.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=directory) as scratch:
            stage = Path(scratch)
            for name in names:
                if name == "output.mp4":
                    works.link_or_copy(legacy / name, stage / name)
                else:
                    shutil.copy2(legacy / name, stage / name)
            _preserve_media(source, stage, data)
            _preserve_cover(run, job, directory, stage)
            works.record_metadata(directory, job, title, source, data)
            works.save_files(directory, stage, data, {})
    # Recheck all data before removing any legacy name. Leave user-created
    # notes and other clips under agent/ alone. The index goes last for retry.
    for name in names:
        old = legacy / name
        if old.is_file() and not _same_data(old, directory / name):
            raise ValueError(f"迁移期间 {name} 已变化，未清理旧文件")
    for name in names:
        (legacy / name).unlink(missing_ok=True)
    old_index.unlink()
    if not any(legacy.iterdir()):
        legacy.rmdir()
    return directory


def deliver_work(args) -> Path:
    target = args.run.resolve()
    if target.parent.name == "works":
        directory = works.work_dir(target.parent, target.name)
        run = target.parent.parent / "runs" / target.name
    else:
        run = target
        directory = works.for_run(run)
    legacy_review = run / "agent" / "reviewed.json"
    if (run / "agent" / "preview.json").is_file():
        migrate_work(run)
    review = args.review.resolve() if args.review else directory / "reviewed.json"
    if not review.is_file():
        if review == legacy_review and (directory / "reviewed.json").is_file():
            review = directory / "reviewed.json"
        elif not args.review and legacy_review.is_file():
            review = legacy_review
    index = directory / "preview.json"
    previous = read_json(index) if index.is_file() else {}
    if (run / "job.json").is_file():
        job = read_json(run / "job.json")
        source = _job_source(run, job)
    elif target == directory and previous:
        job = {"media_name": previous.get("source_title"), "source_url": previous.get("source_url")}
        source = Path(previous.get("source_ref") or "")
    else:
        raise ValueError("找不到原任务或已登记的作品")
    if args.video:
        source = args.video.resolve()
    elif not source.is_file() and previous and not previous.get("burned", True):
        source = works.work_asset(directory, "media")
    if not source.is_file() or source.resolve() == (directory / "output.mp4").resolve():
        raise ValueError("重新交付需要原片，请加 --video <原片路径>；请勿使用已烧录的成片")
    clip = args.clip if args.clip is not None or args.full else previous.get("clip")
    margin = args.bottom_margin if args.bottom_margin is not None else previous.get("bottom_margin")
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory) as scratch:
        stage = Path(scratch)
        # Export uses this exact snapshot even when an editor revises the
        # manuscript during encoding. Never replace the newer edited document.
        manuscript = stage / "reviewed.json"
        shutil.copyfile(review, manuscript)
        export(manuscript, stage, source, stage / "output.mp4" if args.burn else None,
               args.source_lang, margin, clip=tuple(clip) if clip else None, workbench=True)
        if not _same_data(manuscript, review):
            raise ValueError("编码期间审校稿已被修改，本次未更新成片")
        data = read_json(stage / "preview.json")
        _preserve_media(source, stage, data)
        _preserve_cover(run, job, directory, stage)
        works.record_metadata(directory, job, args.title or previous.get("title"), source, data)
        works.save_files(directory, stage, data, previous)
    return directory


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare", help="从任务的原文分段创建可编辑 JSON，不覆盖已有稿")
    prep.add_argument("run", type=Path)
    prep.add_argument("--output", type=Path, help="默认在独立成片目录中准备审校稿")
    hints = commands.add_parser("hints", help="列出已有识别标记、字幕未覆盖的词和叠话，按秒定位取证")
    hints.add_argument("run", type=Path)
    hints.add_argument("--review", type=Path, help="改用现有审校稿的时间范围和分段来源")
    patch = commands.add_parser("apply-translations", help="按 ID 及原稿校验，只修改补丁中指定的译文")
    patch.add_argument("review", type=Path)
    patch.add_argument("patch", type=Path, help="JSON 数组，每条含 id、en、old_zh、zh")
    exp = commands.add_parser("export", help="导出 ASS / SRT，可选烧录；无需重转录")
    exp.add_argument("review", type=Path)
    exp.add_argument("--output-dir", type=Path, required=True)
    exp.add_argument("--source-lang", default="en", help="原片语言代码，默认 en")
    exp.add_argument("--video", type=Path, help="原片，用于按画面尺寸排版及烧录")
    exp.add_argument("--burn", type=Path, help="烧录到指定 MP4")
    exp.add_argument("--clip", nargs=2, type=float, metavar=("START", "END"),
                     help="按原片秒数截取并将字幕归零，可与 --burn 一次完成")
    exp.add_argument("--bottom-margin", type=int, help="下方字幕距画面底部的像素数")
    delivery = commands.add_parser("deliver", help="将审校稿或双语成片交付到独立成片库，不依赖粗转录的存留")
    delivery.add_argument("run", type=Path)
    delivery.add_argument("--review", type=Path)
    delivery.add_argument("--source-lang", default="en")
    delivery.add_argument("--burn", action="store_true")
    scope = delivery.add_mutually_exclusive_group()
    scope.add_argument("--clip", nargs=2, type=float, metavar=("START", "END"))
    scope.add_argument("--full", action="store_true", help="将此前的选段交付改为整片")
    delivery.add_argument("--bottom-margin", type=int)
    delivery.add_argument("--title", help="成片库中展示的标题")
    delivery.add_argument("--video", type=Path, help="粗任务删除或原片移位后，指定原片重新烧录")
    migration = commands.add_parser("migrate", help="将旧任务 agent/ 中已登记的成片迁入独立成片库，无需重新编码")
    migration.add_argument("run", type=Path)
    migration.add_argument("--title", help="首次迁移时的展示标题")
    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            prepare(args.run, args.output or works.for_run(args.run) / "reviewed.json")
        elif args.command == "hints":
            print(json.dumps(review_hints(args.run, args.review), ensure_ascii=False, indent=2))
        elif args.command == "apply-translations":
            print(f"已修改 {apply_translations(args.review, args.patch)} 条译文")
        elif args.command == "deliver":
            print(f"已交付：{deliver_work(args)}")
        elif args.command == "migrate":
            print(f"已迁移：{migrate_work(args.run, args.title)}")
        else:
            export(args.review, args.output_dir, args.video, args.burn, args.source_lang, args.bottom_margin,
                   clip=tuple(args.clip) if args.clip is not None else None)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
