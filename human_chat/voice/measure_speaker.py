"""Offline CAM++ gate measurements. Does not read or write the owner template."""

import argparse
import json
import wave
from pathlib import Path
from time import perf_counter

from human_chat.voice.speaker import OwnerSpeaker


def read_pcm(path):
    with wave.open(str(path), "rb") as f:
        if (f.getnchannels(), f.getframerate(), f.getsampwidth()) != (1, 16000, 2):
            raise ValueError(f"Expected mono 16 kHz PCM16 WAV: {path.name}")
        return f.readframes(f.getnframes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--enrollment", type=Path, required=True)
    parser.add_argument("--owner", nargs="+", type=Path, required=True)
    parser.add_argument("--other", nargs="+", type=Path, required=True)
    parser.add_argument("--prefix-ms", type=int, required=True)
    parser.add_argument("--cutoffs", type=float, nargs=2, metavar=("PREFIX", "FINAL"))
    args = parser.parse_args()
    paths = [args.enrollment, *args.owner, *args.other]
    if len({p.resolve() for p in paths}) != len(paths) or args.prefix_ms <= 0:
        parser.error("Use separate recordings and a positive prefix duration.")
    if args.cutoffs and not all(-1 <= n <= 1 for n in args.cutoffs):
        parser.error("Cosine cutoffs must be between -1 and 1.")
    model = OwnerSpeaker()
    reference = model.embedding(read_pcm(args.enrollment))
    prefix_size = args.prefix_ms * 32
    for label, trials in (("owner", args.owner), ("other", args.other)):
        accepted = 0
        for path in trials:
            pcm = read_pcm(path)
            start = perf_counter()
            row = {"file": path.name, "role": label, "prefix": None, "final": None}
            try:
                if len(pcm) >= prefix_size:
                    row["prefix"] = float(reference @ model.embedding(pcm[:prefix_size]))
                row["prefix_compute_ms"] = round((perf_counter() - start) * 1000, 1)
                row["final"] = float(reference @ model.embedding(pcm))
            except ValueError as exc:
                row["error"] = str(exc)
            if args.cutoffs:
                row["accepted"] = all(row[k] is not None and row[k] >= cutoff
                                      for k, cutoff in zip(("prefix", "final"), args.cutoffs))
                accepted += row["accepted"]
            print(json.dumps(row, ensure_ascii=False))
        if args.cutoffs:
            key, errors = ("false_rejects", len(trials) - accepted) if label == "owner" else (
                "false_accepts", accepted)
            print(json.dumps({key: errors, "trials": len(trials), "rate": errors / len(trials)}))


if __name__ == "__main__":
    main()
