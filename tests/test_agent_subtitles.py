import json

import pytest

from moss_transcribe_diarize.app.agent_subtitles import main


def put(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8-sig")


def test_review_workflow_uses_source_and_only_retranslates_one_cue(tmp_path):
    run = tmp_path / "task"
    run.mkdir()
    put(run / "segments.source.json", [
        {"id": "a", "start": 0, "end": 2, "speaker": "S01", "text": "Wait."},
        {"id": "b", "start": 1, "end": 3, "speaker": "S02", "text": "Hello!"},
    ])
    put(run / "segments.json", [{"text": "an old translation"}])
    put(run / "job.json", {"subtitle_style": {"speaker_names": {"S01": "A"}}})
    folder = tmp_path / "deliverables"
    review = folder / "reviewed.json"
    prepare = ["prepare", str(run), "--output", str(review)]
    export = ["export", str(review), "--output-dir", str(folder)]
    main(prepare)
    records = json.loads(review.read_text(encoding="utf-8"))
    assert [(r["id"], r["source"], r["en"], r["who"]) for r in records] == [
        ("a", [1], "Wait.", "A"), ("b", [2], "Hello!", "S02")
    ]
    records[0]["zh"] = "等等。"
    records[1]["lane"] = "top"
    put(review, records)
    before = review.read_bytes()
    with pytest.raises(SystemExit):
        main(prepare)
    main(export)
    assert review.read_bytes() == before
    en = (folder / "english.srt").read_bytes()
    bi = (folder / "bilingual.srt").read_text(encoding="utf-8-sig")
    assert "00:00:01,000 --> 00:00:02,000\n【S02】Hello!\n【A】等等。\nWait." in bi
    records[0]["zh"] = "等一下。"
    put(review, records)
    main(export)
    assert (folder / "english.srt").read_bytes() == en
    bi = (folder / "bilingual.srt").read_text(encoding="utf-8-sig")
    assert "等一下。" in bi and "等等。" not in bi
    assert ",Background,S02," in (folder / "reviewed.ass").read_text(encoding="utf-8-sig")


def test_legacy_rows_and_invalid_edit_preserve_outputs(tmp_path):
    review = tmp_path / "old.json"
    cue = {"en": "おはよう", "zh": "", "lane": "bottom", "source": [], "start": 0, "end": 1}
    put(review, [cue])
    command = ["export", str(review), "--output-dir", str(tmp_path), "--source-lang", "ja"]
    main(command)
    assert "おはよう" in (tmp_path / "source.srt").read_text(encoding="utf-8-sig")
    assert not (tmp_path / "bilingual.srt").exists()
    old_ass = (tmp_path / "reviewed.ass").read_bytes()
    put(review, [dict(cue, id="x"), dict(cue, id="x")])
    with pytest.raises(SystemExit):
        main(command)
    assert (tmp_path / "reviewed.ass").read_bytes() == old_ass


def test_workbench_delivery_keeps_clip_clock_and_replaces_one_video(tmp_path, monkeypatch):
    from moss_transcribe_diarize.app import agent_subtitles as agent
    run = tmp_path / "runs" / "job"
    run.mkdir(parents=True)
    directory = tmp_path / "works" / "job"
    directory.mkdir(parents=True)
    video = run / "original.mp4"
    video.write_bytes(b"source")
    put(run / "job.json", {"input_path": str(video)})
    source = run / "segments.json"
    put(source, [{"text": "untouched initial transcript"}])
    ref = source.read_bytes()
    review = directory / "reviewed.json"
    cue = {"id": "a", "start": 9., "end": 12., "en": "Yes", "zh": "对", "who": "Neuro", "source": [1]}
    put(review, [cue, dict(cue, id="b", start=20., end=21., zh="")])
    monkeypatch.setattr(agent, "probe_media_duration", lambda p: 30.)
    monkeypatch.setattr(agent, "probe_video_size", lambda p: (1920, 1080))
    def render(original, subtitles, out, *, start, end, size_conscious):
        assert original.read_bytes() == b"source" and (start, end, size_conscious) == (10, 15, True)
        out.write_bytes(subtitles.read_bytes())
    monkeypatch.setattr(agent, "burn_ass_subtitles_clip", render)
    cmd = ["deliver", str(run)]
    main(cmd + ["--burn", "--clip", "10", "15", "--bottom-margin", "200"])
    index, mp4 = directory / "preview.json", directory / "output.mp4"
    data = json.loads(index.read_text(encoding="utf-8"))
    assert data["burned"] and data["bottom_margin"] == 200
    assert [(r["start"], r["end"]) for r in data["rows"]] == [(0., 2.)]
    assert list(run.rglob("*.mp4")) == [video]
    assert not (directory / "source.mp4").exists()
    before = mp4.read_bytes(), index.read_bytes()
    with pytest.raises(SystemExit):
        main(cmd + ["--full", "--burn"])
    assert before == (mp4.read_bytes(), index.read_bytes())
    main(cmd)
    data = json.loads(index.read_text(encoding="utf-8"))
    assert not data["burned"] and data["clip"] == [10, 15]
    assert source.read_bytes() == ref
    assert not mp4.exists()
    from shutil import rmtree
    rmtree(run)
    assert (directory / "source.mp4").read_bytes() == b"source"
    main(["deliver", str(directory), "--burn"])
    assert mp4.is_file() and not (directory / "source.mp4").exists()
    with pytest.raises(SystemExit):
        main(["deliver", str(directory), "--burn"])
    assert json.loads(index.read_text(encoding="utf-8"))["burned"] is True


def test_hints_report_words_outside_the_union_of_overlapping_cues(tmp_path, capsys):
    segments = [{"id": "A", "start": 1, "end": 4, "speaker": "S01", "text": "First.", "quality_flags": ["quality_unavailable"]},
                {"id": "B", "start": 2, "end": 3, "speaker": "S02", "text": "Second.", "quality_flags": ["low_confidence"]}]
    put(tmp_path / "segments.json", segments)
    put(tmp_path / "raw_words.json", [[3.4, 3.5, " covered"], [4.04, 4.05, " close"], [5, 5.2, " Hello"], [5.2, 5.5, " there!"]])
    main(["hints", str(tmp_path)])
    hints = json.loads(capsys.readouterr().out)["windows"]
    assert {"kind": "overlap", "start": 2, "end": 3, "cues": ["A", "B"]} in hints
    assert {"kind": "uncovered_words", "start": 5, "end": 5.5, "text": "Hello there!", "before": "A", "after": None} in hints
    assert [w["flags"] for w in hints if w["kind"] == "asr_flag"] == [["low_confidence"]]
    assert len(hints) == 3


def test_translation_patch_checks_old_values_and_is_atomic(tmp_path):
    review, patch = tmp_path / "review.json", tmp_path / "patch.json"
    cue = {"start": 0, "end": 1, "en": "Hi!", "zh": "", "source": [], "note": "Keep."}
    put(review, [cue, dict(cue, id="b", start=2, end=3, zh="嗨。")])
    edit = {"id": "cue_0001", "en": "Hi!", "old_zh": "", "zh": "你好！"}
    other = dict(edit, id="b")
    put(patch, [edit, other])
    original = review.read_bytes()
    with pytest.raises(SystemExit):
        main(["apply-translations", str(review), str(patch)])
    assert review.read_bytes() == original
    put(patch, [edit, dict(other, old_zh="嗨。")])
    main(["apply-translations", str(review), str(patch)])
    assert json.loads(review.read_text(encoding="utf8")) == [dict(cue, zh="你好！"), dict(cue, id="b", start=2, end=3, zh="你好！")]
    stamp = review.stat().st_mtime_ns
    main(["apply-translations", str(review), str(patch)])
    assert stamp == review.stat().st_mtime_ns
