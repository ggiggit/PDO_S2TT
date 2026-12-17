import importlib.util
import json
import os
import subprocess
from pathlib import Path
import pytest
import torch

from pdo_s2tt.model import CHECKPOINT_FORMAT, SFT_CHECKPOINT_FORMAT, load_checkpoint


def _load_infer_module():
    spec = importlib.util.spec_from_file_location("infer_fleurs", "scripts/infer_fleurs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_infer_cache_fail_closed_by_default(tmp_path):
    mod = _load_infer_module()
    output = tmp_path / "preds.jsonl"
    output.write_text(json.dumps({"id": "u1", "target_lang": "zh"}) + "\n", encoding="utf-8")
    rows = [{"id": "u1", "target_lang": "zh"}]
    with pytest.raises(FileExistsError):
        mod.load_verified_resume_cache(
            output,
            rows,
            target="zh",
            checkpoint_sha256="aaa",
            manifest_sha256="mmm",
            execution_mode="eager",
            target_no_repeat_ngram_size=3,
            resume=False,
            overwrite=False,
        )


def test_infer_cache_resume_requires_matching_sha256_mode_and_ngram(tmp_path):
    mod = _load_infer_module()
    output = tmp_path / "preds.jsonl"
    rows = [{"id": "u1", "target_lang": "zh"}, {"id": "u2", "target_lang": "zh"}]
    good_row = {
        "id": "u1",
        "target_lang": "zh",
        "checkpoint_sha256": "ckpt_new",
        "manifest_sha256": "man_1",
        "execution_mode": "cuda_graphs",
        "target_no_repeat_ngram_size": 3,
    }
    output.write_text(json.dumps(good_row) + "\n", encoding="utf-8")

    # Matching provenance succeeds
    cached = mod.load_verified_resume_cache(
        output,
        rows,
        target="zh",
        checkpoint_sha256="ckpt_new",
        manifest_sha256="man_1",
        execution_mode="cuda_graphs",
        target_no_repeat_ngram_size=3,
        resume=True,
        overwrite=False,
    )
    assert list(cached) == ["u1"]

    # Different checkpoint SHA-256 fails closed
    with pytest.raises(ValueError, match="checkpoint_sha256 mismatch"):
        mod.load_verified_resume_cache(
            output,
            rows,
            target="zh",
            checkpoint_sha256="ckpt_other",
            manifest_sha256="man_1",
            execution_mode="cuda_graphs",
            target_no_repeat_ngram_size=3,
            resume=True,
            overwrite=False,
        )

    # Different execution_mode fails closed
    with pytest.raises(ValueError, match="execution_mode mismatch"):
        mod.load_verified_resume_cache(
            output,
            rows,
            target="zh",
            checkpoint_sha256="ckpt_new",
            manifest_sha256="man_1",
            execution_mode="eager",
            target_no_repeat_ngram_size=3,
            resume=True,
            overwrite=False,
        )

    # Different target_no_repeat_ngram_size fails closed
    with pytest.raises(ValueError, match="target_no_repeat_ngram_size mismatch"):
        mod.load_verified_resume_cache(
            output,
            rows,
            target="zh",
            checkpoint_sha256="ckpt_new",
            manifest_sha256="man_1",
            execution_mode="cuda_graphs",
            target_no_repeat_ngram_size=2,
            resume=True,
            overwrite=False,
        )

    # Cached row missing target_no_repeat_ngram_size fails closed
    no_ngram = {k: v for k, v in good_row.items() if k != "target_no_repeat_ngram_size"}
    output.write_text(json.dumps(no_ngram) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="lack target_no_repeat_ngram_size"):
        mod.load_verified_resume_cache(
            output,
            rows,
            target="zh",
            checkpoint_sha256="ckpt_new",
            manifest_sha256="man_1",
            execution_mode="cuda_graphs",
            target_no_repeat_ngram_size=3,
            resume=True,
            overwrite=False,
        )

    # Legacy cache missing checkpoint_sha256 fails closed
    output.write_text(json.dumps({"id": "u1", "target_lang": "zh", "execution_mode": "eager"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="lack checkpoint_sha256"):
        mod.load_verified_resume_cache(
            output,
            rows,
            target="zh",
            checkpoint_sha256="ckpt_new",
            manifest_sha256="man_1",
            execution_mode="eager",
            target_no_repeat_ngram_size=3,
            resume=True,
            overwrite=False,
        )


def test_infer_cache_overwrite_clears_stale_file(tmp_path):
    mod = _load_infer_module()
    output = tmp_path / "preds.jsonl"
    output.write_text(json.dumps({"id": "stale", "target_lang": "zh"}) + "\n", encoding="utf-8")
    cached = mod.load_verified_resume_cache(
        output,
        [{"id": "u1", "target_lang": "zh"}],
        target="zh",
        checkpoint_sha256="ckpt_new",
        manifest_sha256="man_1",
        execution_mode="eager",
        target_no_repeat_ngram_size=3,
        resume=False,
        overwrite=True,
    )
    assert cached == {}
    assert not output.exists()


def test_load_checkpoint_accepts_both_pdo_and_sft_formats(tmp_path):
    llm = {f"k{i}": torch.zeros(1) for i in range(368)}
    hist = {f"h{i}": torch.zeros(1) for i in range(24)}
    sft_path = tmp_path / "pdo_s2tt_sft.pt"
    torch.save({
        "format": SFT_CHECKPOINT_FORMAT,
        "model_id": "Qwen/Qwen3-ASR-1.7B",
        "config": {},
        "llm_adapter": llm,
        "history": hist,
        "history_architecture": {"layer_names": ["l0"], "blocks": [{}], "init_seed": 1},
    }, sft_path)
    loaded = load_checkpoint(sft_path)
    assert loaded["format"] == SFT_CHECKPOINT_FORMAT
    assert loaded["rounds"] == 0
    assert loaded["adam_updates"] == 0

    pdo_path = tmp_path / "pdo_s2tt.pt"
    torch.save({
        "format": CHECKPOINT_FORMAT,
        "model_id": "Qwen/Qwen3-ASR-1.7B",
        "rounds": 407,
        "adam_updates": 1625,
        "config": {},
        "llm_adapter": llm,
        "history": hist,
        "history_architecture": {"layer_names": ["l0"], "blocks": [{}], "init_seed": 1},
        "source_artifacts": {},
    }, pdo_path)
    loaded_pdo = load_checkpoint(pdo_path)
    assert loaded_pdo["format"] == CHECKPOINT_FORMAT
    assert loaded_pdo["rounds"] == 407


def test_run_pdo_single_line_enforces_nproc_per_node():
    env = dict(os.environ)
    env.update({
        "SFT_CHECKPOINT": "/tmp/sft.pt",
        "TRAIN_MANIFEST": "/tmp/train.jsonl",
        "OUTPUT_DIR": "/tmp/out",
        "NPROC_PER_NODE": "2",
    })
    res = subprocess.run(
        ["bash", "scripts/run_pdo_single_line.sh"],
        env=env,
        capture_output=True,
        text=True,
    )
    assert res.returncode == 2
    assert "NPROC_PER_NODE=4" in res.stderr
