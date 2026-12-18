"""Flag source audio to inspect. Never assign names or edit subtitles."""
import argparse
import json
import math
import os
import subprocess
from pathlib import Path

import numpy as np
import torch

from moss_transcribe_diarize.app.agent_subtitles import checked_rows, read_json
from moss_transcribe_diarize.app.ffmpeg import detect_ffmpeg
from moss_transcribe_diarize.app import speaker_labeler

RATE = 16000


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("video", "review", "anchors"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--clip", type=float, nargs=2, required=True, metavar=("START", "END"))
    args = parser.parse_args()
    start, end = args.clip
    if not 0 <= start < end or not math.isfinite(end):
        parser.error("--clip expects a finite source interval in seconds")
    rows = [r for r in checked_rows(read_json(args.review)) if r["end"] > start and r["start"] < end]
    if not rows:
        parser.error("no subtitles in this interval")
    refs = read_json(args.anchors)
    if len(refs) < 2 or any(len(spans) < 2 for spans in refs.values()):
        parser.error("provide at least two verified solo phrases per speaker")

    ffmpeg = detect_ffmpeg().ffmpeg
    if not ffmpeg:
        raise RuntimeError("ffmpeg unavailable")

    def audio(a, b):
        if not 0 <= a < b or not math.isfinite(b):
            raise ValueError(f"invalid source time {a}, {b}")
        cmd = [ffmpeg, "-v", "error", "-nostdin", "-ss", str(a), "-i", str(args.video),
               "-t", str(b-a), "-map", "0:a:0", "-ac", "1", "-ar", str(RATE), "-f", "f32le", "-"]
        return np.frombuffer(subprocess.check_output(cmd), dtype="float32")

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["PYANNOTE_METRICS_ENABLED"] = "0"
    model = speaker_labeler._load_pipeline("pyannote/speaker-diarization-3.1", None)
    model.to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))

    @torch.inference_mode()
    def embedding(samples):
        if len(samples) < RATE * 0.25 or np.max(np.abs(samples)) < 0.003:
            return None
        repeated = np.tile(samples, max(1, math.ceil(RATE * 1.5 / len(samples))))
        vec = model._embedding(torch.from_numpy(repeated)[None, None, :])[0]
        norm = np.linalg.norm(vec)
        return vec / norm if np.isfinite(norm) and norm > 0 else None

    bank = {}
    for name, spans in refs.items():
        vectors = [embedding(audio(a, b)) for a, b in spans]
        if any(v is None for v in vectors):
            raise ValueError(f"unusable reference for {name}")
        bank[name] = np.stack(vectors)
    clip = audio(start, end)
    if len(clip) / RATE + 0.15 < end - start:
        raise ValueError("audio ends before the requested clip")

    flags = []
    for row in rows:
        a, b = max(start, row["start"]), min(end, row["end"])
        speaker = row["who"]

        def flag(reason, t, u, **extra):
            flags.append(dict(id=row["id"], who=speaker, reason=reason,
                              clip_seconds=[round(t-start, 2), round(u-start, 2)], **extra))

        if speaker not in bank:
            flag("署名缺失、待定或没有同场声线样本", a, b)
        # Include the last window so a short reply at the tail is not swallowed.
        windows = [(a, b)]
        if b-a > 1.8:
            starts = sorted({a, b-1.25, *np.arange(a, b-1.25, 0.75)})
            windows.extend((t, t+1.25) for t in starts)
        heard = False
        for t, u in windows:
            vec = embedding(clip[round((t-start)*RATE):round((u-start)*RATE)])
            if vec is None:
                continue
            scores = {k: float(np.sort(v @ vec)[-3:].mean()) for k, v in bank.items()}
            first, second = sorted(scores, key=scores.get, reverse=True)[:2]
            # Ranking heuristics for the review queue, not identity probabilities.
            if scores[first] >= 0.35 and scores[first] - scores[second] >= 0.15:
                heard = True
                if first != speaker:
                    flag("声线与署名不符，检查换人或叠话", t, u, candidate=first)
        if not heard:
            flag("声线不足以区分，请复听", a, b)
    print(json.dumps(dict(clip=args.clip, checked=len(rows), flags=flags),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
