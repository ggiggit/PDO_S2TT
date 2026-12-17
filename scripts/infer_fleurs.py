#!/usr/bin/env python3
"""Run the released PDO policy on a prepared FLEURS manifest."""

from __future__ import annotations

import argparse
from dataclasses import asdict, is_dataclass
import hashlib
import json
from pathlib import Path
import time

from pdo_s2tt.audio import packets, read_wav
from pdo_s2tt.languages import LANGUAGE_NAMES
from pdo_s2tt.model import PDOS2TT


def event_dict(event) -> dict:
    if is_dataclass(event):
        return asdict(event)
    if isinstance(event, dict):
        return dict(event)
    return dict(vars(event))


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


DEFAULT_TARGET_NO_REPEAT_NGRAM_SIZE = 3


def load_verified_resume_cache(
    output: Path,
    rows: list[dict],
    *,
    target: str,
    checkpoint_sha256: str,
    manifest_sha256: str,
    execution_mode: str,
    target_no_repeat_ngram_size: int = DEFAULT_TARGET_NO_REPEAT_NGRAM_SIZE,
    resume: bool,
    overwrite: bool,
) -> dict[str, dict]:
    """Fail closed on existing output unless --overwrite or verified --resume is passed."""
    if not output.exists():
        return {}
    if overwrite and resume:
        raise ValueError("--resume and --overwrite are mutually exclusive")
    if overwrite:
        output.unlink()
        return {}
    if not resume:
        raise FileExistsError(
            f"prediction file already exists: {output} "
            "(pass --resume to reuse SHA-256 verified rows or --overwrite to replace)"
        )
    saved = read_jsonl(output)
    if any(row.get("target_lang") != target for row in saved):
        raise ValueError("existing predictions were produced for another target language")
    for row in saved:
        saved_ckpt = row.get("checkpoint_sha256")
        if not saved_ckpt:
            raise ValueError(
                "existing predictions lack checkpoint_sha256 provenance; refusing cross-checkpoint resume"
            )
        if saved_ckpt != checkpoint_sha256:
            raise ValueError(
                f"checkpoint_sha256 mismatch on resume: cached={saved_ckpt} != current={checkpoint_sha256}"
            )
        saved_manifest = row.get("manifest_sha256")
        if saved_manifest != manifest_sha256:
            raise ValueError(
                f"manifest_sha256 mismatch on resume: cached={saved_manifest} != current={manifest_sha256}"
            )
        if row.get("execution_mode") != execution_mode:
            raise ValueError(
                f"execution_mode mismatch on resume: cached={row.get('execution_mode')} != current={execution_mode}"
            )
        saved_ngram = row.get("target_no_repeat_ngram_size")
        if saved_ngram is None:
            raise ValueError(
                "existing predictions lack target_no_repeat_ngram_size provenance; refusing resume"
            )
        if int(saved_ngram) != int(target_no_repeat_ngram_size):
            raise ValueError(
                f"target_no_repeat_ngram_size mismatch on resume: cached={saved_ngram} != current={target_no_repeat_ngram_size}"
            )
    completed = {row["id"]: row for row in saved}
    if len(completed) != len(saved):
        raise ValueError("prediction file contains duplicate IDs")
    unknown = set(completed) - {row["id"] for row in rows}
    if unknown:
        raise ValueError("existing prediction IDs do not match this manifest")
    return completed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", default="zh", choices=sorted(LANGUAGE_NAMES))
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--base-model", help="local Qwen3-ASR-1.7B directory or HF repo id")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--execution-mode",
        choices=("cuda_graphs", "eager"),
        default="cuda_graphs",
        help="decoder execution mode; cuda_graphs is the default and eager is the fallback",
    )
    parser.add_argument("--execution-stats-output", type=Path)
    parser.add_argument("--limit", type=int, help="run only the first N examples")
    parser.add_argument(
        "--target-no-repeat-ngram-size",
        type=int,
        default=None,
        help="optional override for decoder target_no_repeat_ngram_size (e.g. 2 for legacy baseline comparison)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="resume an existing prediction file only if checkpoint_sha256, manifest_sha256, target, and execution_mode match",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="delete any existing prediction file before starting",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    manifest = args.manifest or Path(f"data/fleurs/en-{args.target}/test.jsonl")
    output = args.output or Path(f"results/fleurs/en-{args.target}/predictions.jsonl")
    checkpoint = args.checkpoint or repo_root / "checkpoints" / "pdo_s2tt.pt"
    rows = read_jsonl(manifest)
    if args.limit is not None:
        rows = rows[: args.limit]
    if not rows or any(row.get("target_lang") != args.target for row in rows):
        raise ValueError("manifest is empty or does not match --target")

    checkpoint_sha256 = file_sha256(checkpoint)
    manifest_sha256 = file_sha256(manifest)
    output.parent.mkdir(parents=True, exist_ok=True)
    effective_ngram = (
        DEFAULT_TARGET_NO_REPEAT_NGRAM_SIZE
        if args.target_no_repeat_ngram_size is None
        else int(args.target_no_repeat_ngram_size)
    )
    completed = load_verified_resume_cache(
        output,
        rows,
        target=args.target,
        checkpoint_sha256=checkpoint_sha256,
        manifest_sha256=manifest_sha256,
        execution_mode=args.execution_mode,
        target_no_repeat_ngram_size=effective_ngram,
        resume=args.resume,
        overwrite=args.overwrite,
    )
    pending = [row for row in rows if row["id"] not in completed]
    if not pending:
        print(f"Already complete: {len(completed)} predictions in {output}")
        return

    model = PDOS2TT(
        checkpoint, args.target, args.base_model, args.device,
        execution_mode=args.execution_mode,
        target_no_repeat_ngram_size=args.target_no_repeat_ngram_size,
    )
    with output.open("a", encoding="utf-8", newline="\n") as stream:
        for index, row in enumerate(pending, 1):
            model.reset()
            audio_path = Path(row["audio"])
            if not audio_path.is_absolute():
                audio_path = manifest.parent / audio_path
            pcm = read_wav(audio_path)
            started = time.perf_counter()
            events = []
            for packet, final in packets(pcm):
                emitted = list(model.accept_pcm(packet, final=final))
                cumulative_compute = time.perf_counter() - started
                for event in emitted:
                    item = event_dict(event)
                    item.setdefault("input_audio_end_time", item.get("audio_time", 0.0))
                    item.setdefault("wall_time_sec", cumulative_compute)
                    item.setdefault("display_wall_time_sec", cumulative_compute)
                    item.setdefault("display_target_prefix", item.get("target_prefix", ""))
                    events.append(item)
            elapsed = time.perf_counter() - started
            if not events:
                raise RuntimeError(f"no translation events for {row['id']}")
            hypothesis = str(events[-1].get("target_prefix", "")).strip()
            result = {
                "id": row["id"],
                "target_lang": args.target,
                "target_language": LANGUAGE_NAMES[args.target],
                "checkpoint_sha256": checkpoint_sha256,
                "manifest_sha256": manifest_sha256,
                "audio": str(audio_path),
                "audio_duration_sec": float(row["audio_duration_sec"]),
                "source_text": row["source_text"],
                "reference": row["target_text"],
                "translation": hypothesis,
                "hypothesis": hypothesis,
                "events": events,
                "event_count": len(events),
                "compute_time_sec": elapsed,
                "compute_rtf": elapsed / float(row["audio_duration_sec"]),
                "execution_mode": args.execution_mode,
                "target_no_repeat_ngram_size": int(model.translator.decoder.target_no_repeat_ngram_size),
                "window_stats": model.window_stats(),
            }
            stream.write(json.dumps(result, ensure_ascii=False) + "\n")
            stream.flush()
            print(f"[{len(completed) + index}/{len(rows)}] {row['id']}", flush=True)
    execution_stats = model.execution_stats()
    model.close_execution_graphs()
    if args.execution_stats_output is not None:
        args.execution_stats_output.parent.mkdir(parents=True, exist_ok=True)
        args.execution_stats_output.write_text(
            json.dumps(execution_stats, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    print(f"Saved {len(rows)} predictions: {output}")


if __name__ == "__main__":
    main()
