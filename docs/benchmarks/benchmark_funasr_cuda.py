"""Compare local Fun-ASR-Nano and the project Whisper runner, without changing app defaults."""

import argparse
import csv
import functools
import io
import json
import os
import random
import re
import statistics
import sys
import tarfile
import time
import unicodedata
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "artifacts" / "funasr-cuda"
LANGUAGES = {"cmn_hans_cn": ("zh", "中文"), "ja_jp": ("ja", "日文"), "en_us": ("en", "英文")}


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def prepare(count):
    import soundfile

    manifest = {}
    for name in LANGUAGES:
        base = WORK / "fleurs" / name
        with (base / "test.tsv").open(encoding="utf-8", newline="") as source:
            rows = list(csv.reader(source, delimiter="\t", quoting=csv.QUOTE_NONE))
        # Fixed seed, one recording per sentence, no transcript-content filtering.
        random.Random(2512).shuffle(rows)
        selected = {}
        sentence_ids = set()
        for row in rows:
            if row[0] not in sentence_ids and 64000 <= int(row[5]) <= 320000:
                selected[row[1]] = {"id": row[0], "file": row[1], "reference": row[2]}
                sentence_ids.add(row[0])
                if len(selected) == count:
                    break
        if len(selected) != count:
            raise RuntimeError(f"Insufficient eligible recordings: {name}")
        samples = base / "sample"
        samples.mkdir(exist_ok=True)
        remaining = set(selected)
        with tarfile.open(base / "test.tar.gz", "r|gz") as archive:
            for member in archive:
                filename = Path(member.name).name
                if member.isfile() and filename in remaining:
                    with archive.extractfile(member) as source:
                        pcm, rate = soundfile.read(io.BytesIO(source.read()), dtype="float32")
                    if rate != 16000 or pcm.ndim != 1:
                        raise RuntimeError(f"Unexpected source format: {name}/{filename}")
                    temporary = samples / f".{filename}"
                    soundfile.write(temporary, pcm, rate, format="WAV", subtype="PCM_16")
                    temporary.replace(samples / filename)
                    remaining.remove(filename)
                    if not remaining:
                        break
        if remaining:
            raise RuntimeError(f"Missing {len(remaining)} recordings: {name}")
        manifest[name] = list(selected.values())
        print(f"Prepared {name}: {len(selected)} recordings", flush=True)
    save(WORK / "manifest.json", manifest)


def seconds(path):
    with wave.open(str(path), "rb") as source:
        return source.getnframes() / source.getframerate()


def load_nano():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    sys.path[:0] = [str(WORK / "upstream"), str(WORK / "runtime")]
    upstream = __import__("model")  # Registers the pinned official Fun-ASR implementation.
    import torch
    from funasr import AutoModel

    if not torch.cuda.is_available():
        raise RuntimeError("Nano benchmark requires CUDA")
    # FunASR 1.4.28's VAD path adds fs, but Nano's frontend already passes fs.
    # This is argument plumbing only; the input and the frontend both use 16 kHz.
    original_loader = upstream.FunASRNano.data_load_speech

    @functools.wraps(original_loader)
    def load_speech(*args, **kwargs):
        kwargs.pop("fs", None)
        return original_loader(*args, **kwargs)

    upstream.FunASRNano.data_load_speech = load_speech
    model_path = ROOT / "models" / "Fun-ASR-Nano-2512"
    segmenter = ROOT / "models" / "fsmn-vad-funasr"
    start = time.perf_counter()
    nano = AutoModel(
        model=str(model_path), vad_model=str(segmenter),
        vad_kwargs={"max_single_segment_time": 30000}, device="cuda:0",
        llm_dtype="bf16", disable_update=True, disable_pbar=True,
    )
    torch.cuda.synchronize()
    load_time = time.perf_counter() - start
    if any(next(model.parameters()).device.type != "cuda" for model in (nano.model, nano.vad_model)):
        raise RuntimeError("Nano or its VAD is not on CUDA")

    def transcribe(path, language=None, *, real=False):
        options = dict(llm_dtype="bf16", itn=True, batch_size=1, disable_pbar=True)
        if language:
            options["language"] = language
        if real:
            result = nano.generate(input=str(path), **options)
        else:
            # FLEURS utterances already have boundaries; neither model uses VAD here.
            result = nano.inference(str(path), model=nano.model, kwargs=nano.kwargs, **options)
        torch.cuda.synchronize()
        return {
            "text": " ".join(item.get("text", "").strip() for item in result).strip(),
            "timestamps": sum(len(item.get("timestamps") or []) for item in result),
        }

    return transcribe, load_time, {
        "device": str(next(nano.model.parameters()).device),
        "vad_device": str(next(nano.vad_model.parameters()).device),
        "encoder_dtype": str(next(nano.model.audio_encoder.parameters()).dtype),
        "decoder_dtype": str(next(nano.model.llm.parameters()).dtype),
        "torch": torch.__version__,
    }


def load_whisper():
    sys.path.insert(0, str(ROOT))
    from moss_transcribe_diarize.app.whisper_runner import WhisperRunner

    start = time.perf_counter()
    runner = WhisperRunner(ROOT / "models" / "faster-whisper-large-v3-turbo", device="cuda", dtype="float16")
    runner._ensure_loaded()
    load_time = time.perf_counter() - start
    runtime = runner.runtime_info()
    if runtime["engine"] != "faster-whisper" or runner._model.model.device != "cuda":
        raise RuntimeError(f"Expected faster-whisper CUDA: {runtime}")

    def transcribe(path, language=None, *, real=False):
        if real:
            result = runner.transcribe(path, prompt="", status_callback=None)
            return {"text": result.text, "timestamps": len(result.words), "language": result.language}
        parts, _ = runner._model.transcribe(
            str(path), language=language, beam_size=5, vad_filter=False, word_timestamps=True,
            repetition_penalty=1.05, no_repeat_ngram_size=3, hallucination_silence_threshold=2.0,
        )
        segments = list(parts)
        return {
            "text": " ".join(segment.text.strip() for segment in segments),
            "timestamps": sum(len(segment.words or []) for segment in segments),
        }

    return transcribe, load_time, runtime


def timed(function, *args, **kwargs):
    start = time.perf_counter()
    output = function(*args, **kwargs)
    return {**output, "elapsed_s": time.perf_counter() - start}


def benchmark(engine, repeats, mode):
    manifest = json.loads((WORK / "manifest.json").read_text(encoding="utf-8"))
    transcribe, load_time, runtime = (load_nano if engine == "nano" else load_whisper)()
    print(f"{engine} model load: {load_time:.2f}s, {runtime}", flush=True)
    first = manifest["ja_jp"][0]["file"]
    warmup_path = WORK / "fleurs" / "ja_jp" / "sample" / first
    warmup = timed(transcribe, warmup_path, LANGUAGES["ja_jp"][engine == "nano"])
    print(f"{engine} first decode: {warmup['elapsed_s']:.2f}s", flush=True)
    output = {"engine": engine, "runtime": runtime, "load_s": load_time, "first_decode": warmup, "real": {}, "fleurs": {}}
    outpath = WORK / f"{engine}-{mode}.json"
    if mode in ("all", "real"):
        for path in sorted((WORK / "inputs").glob("*.wav")):
            info = {"audio_s": seconds(path), "trials": []}
            for index in range(repeats):
                trial = timed(transcribe, path, real=True)
                info["trials"].append(trial)
                print(f"{engine} {path.stem} {index + 1}: {trial['elapsed_s']:.2f}s", flush=True)
            info["median_s"] = statistics.median(trial["elapsed_s"] for trial in info["trials"])
            output["real"][path.stem] = info
            save(outpath, output)
    if mode in ("all", "fleurs"):
        for name, samples in manifest.items():
            rows = []
            for sample in samples:
                path = WORK / "fleurs" / name / "sample" / sample["file"]
                trial = timed(transcribe, path, LANGUAGES[name][engine == "nano"])
                rows.append({**sample, **trial, "audio_s": seconds(path)})
            output["fleurs"][name] = rows
            print(f"{engine} {name}: {len(rows)} recordings, {sum(row['elapsed_s'] for row in rows):.2f}s", flush=True)
            save(outpath, output)


def score():
    sys.path.insert(0, str(WORK / "runtime"))
    from opencc import OpenCC
    from rapidfuzz.distance.Levenshtein import distance

    simplified = OpenCC("t2s")

    def units(text, language):
        text = unicodedata.normalize("NFKC", text).casefold()
        if language == "en_us":
            return re.findall(r"[^\W_]+(?:['’][^\W_]+)*", text.replace("’", "'"))
        if language == "cmn_hans_cn":
            text = simplified.convert(text)
        return [char for char in text if unicodedata.category(char)[0] in "LMN"]

    summary = {}
    for engine in ("whisper", "nano"):
        results = json.loads((WORK / f"{engine}-all.json").read_text(encoding="utf-8"))
        if set(results["fleurs"]) != set(LANGUAGES):
            results["fleurs"] = json.loads((WORK / f"{engine}-fleurs.json").read_text(encoding="utf-8"))["fleurs"]
        entry = {
            "runtime": results["runtime"], "load_s": results["load_s"],
            "first_decode_s": results["first_decode"]["elapsed_s"], "fleurs": {}, "real": {},
        }
        for language, rows in results["fleurs"].items():
            ref = [units(row["reference"], language) for row in rows]
            hyp = [units(row["text"], language) for row in rows]
            total_units = sum(map(len, ref))
            errors = sum(distance(r, h) for r, h in zip(ref, hyp, strict=True))
            audio_s = sum(row["audio_s"] for row in rows)
            elapsed_s = sum(row["elapsed_s"] for row in rows)
            entry["fleurs"][language] = dict(
                clips=len(rows), audio_s=audio_s, elapsed_s=elapsed_s, rtf=elapsed_s / audio_s,
                units=total_units, errors=errors, error_rate=errors / total_units,
            )
        for name, info in results["real"].items():
            entry["real"][name] = {
                "audio_s": info["audio_s"], "median_s": info["median_s"],
                "rtf": info["median_s"] / info["audio_s"],
                "trials_s": [trial["elapsed_s"] for trial in info["trials"]],
                "timestamp_counts": [trial["timestamps"] for trial in info["trials"]],
            }
        summary[engine] = entry
    save(WORK / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "nano", "whisper", "score"])
    parser.add_argument("--count", type=int, default=24)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--mode", choices=["all", "real", "fleurs"], default="all")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.count)
    elif args.command == "score":
        score()
    else:
        benchmark(args.command, args.repeats, args.mode)


if __name__ == "__main__":
    main()
