"""Load the released PDO policy and run revision-capable streaming inference."""

from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import torch

from .history import PrivateHistoryAdapter, install_private_runtime
from .execution_graphs import QueryOneExecutionGraphs
from .delivery_ledger import install_causal_window
from .languages import instructions
from .revisions import QWEN3_ASR_REVISION


CHECKPOINT_FORMAT = "pdo-s2tt-inference-v1"
SFT_CHECKPOINT_FORMAT = "pdo-s2tt-sft-v1"


def load_checkpoint(path: str | Path) -> dict:
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    infer_required = {
        "format", "model_id", "rounds", "adam_updates", "config",
        "llm_adapter", "history", "history_architecture", "source_artifacts",
    }
    sft_required = {
        "format", "model_id", "config", "llm_adapter", "history",
        "history_architecture",
    }
    fmt = payload.get("format")
    if fmt == CHECKPOINT_FORMAT:
        if set(payload) != infer_required:
            raise ValueError("checkpoint fields do not match the public inference format")
    elif fmt == SFT_CHECKPOINT_FORMAT:
        if set(payload) != sft_required:
            raise ValueError("checkpoint fields do not match the public SFT checkpoint format")
        payload = {
            **payload,
            "rounds": 0,
            "adam_updates": 0,
            "source_artifacts": {"sft_checkpoint": str(Path(path))},
        }
    else:
        raise ValueError("expected the released PDO or SFT checkpoint format")
    if len(payload["llm_adapter"]) != 368 or len(payload["history"]) != 24:
        raise ValueError("checkpoint tensor inventory is incomplete")
    return payload


def _history_adapter(llm, payload: dict) -> PrivateHistoryAdapter:
    architecture = payload["history_architecture"]
    blocks = architecture["blocks"]
    if not blocks or any(block != blocks[0] for block in blocks):
        raise ValueError("unsupported non-uniform history architecture")
    adapter = PrivateHistoryAdapter(
        architecture["layer_names"], **blocks[0],
        init_seed=architecture["init_seed"],
    ).to(device=llm.get_input_embeddings().weight.device)
    adapter.load_state_dict(payload["history"], strict=True)
    adapter.requires_grad_(False).eval().attach(llm)
    return adapter


@contextmanager
def _install_before_initial_cache(payload: dict, target_code: str):
    from streaming_s2tt.native_true_dual_stream import NativeTrueDualQwenDecoder

    original = NativeTrueDualQwenDecoder.__init__
    created = []
    target, system, user = instructions(target_code)

    def initialize(decoder, *args, **kwargs):
        original(decoder, *args, **kwargs)
        if decoder.state is not None:
            raise ValueError("history must be installed before the initial cache")
        decoder.target_system_instruction = system
        decoder.target_user_instruction = user
        decoder.target_user_instruction_ids = decoder.tokenizer(
            user, add_special_tokens=False
        )["input_ids"]
        adapter = _history_adapter(decoder.llm, payload)
        stats, remove = install_private_runtime(decoder, adapter)
        decoder._pdo_history_adapter = adapter
        decoder._pdo_history_stats = stats
        decoder._pdo_history_remove = remove
        decoder._pdo_target_language = target
        created.append(decoder)

    NativeTrueDualQwenDecoder.__init__ = initialize
    try:
        yield created
    finally:
        NativeTrueDualQwenDecoder.__init__ = original


class PDOS2TT:
    """One loaded English-to-X PDO streaming translator."""

    def __init__(self, checkpoint: str | Path, target_language: str,
                 base_model: str | None = None,
                 device: str = "cuda:0",
                 execution_mode: str = "eager",
                 target_no_repeat_ngram_size: int | None = None) -> None:
        from qwen_asr import Qwen3ASRModel
        from streaming_s2tt.qwen_asr_streaming_runtime import PersistentQwenASRTranslator

        execution_mode = str(execution_mode)
        if execution_mode not in {"eager", "cuda_graphs"}:
            raise ValueError("execution_mode must be eager or cuda_graphs")
        self.payload = load_checkpoint(checkpoint)
        target, _, _ = instructions(target_language)
        local_base = Path("checkpoints/Qwen3-ASR-1.7B")
        model_id = base_model or (
            str(local_base) if local_base.is_dir() else self.payload["model_id"]
        )
        load_options = {
            "dtype": torch.bfloat16,
            "device_map": device,
            "max_new_tokens": 64,
        }
        if not Path(model_id).is_dir():
            load_options["revision"] = QWEN3_ASR_REVISION
        runtime = Qwen3ASRModel.from_pretrained(model_id, **load_options)
        with _install_before_initial_cache(self.payload, target_language) as created:
            self.translator = PersistentQwenASRTranslator(
                runtime, self.payload, max_source_tokens=48, max_target_tokens=128,
                chunk_seconds=2.0, temperature=0.0, device=device,
                target_latent_mode="full", target_source_mode="none",
                target_output_lag_chunks=0, target_source_lag_chunks=0,
                source_decode=False, source_language="English", target_language=target,
            )
        if len(created) != 1 or created[0] is not self.translator.decoder:
            raise RuntimeError("the history-conditioned decoder was not installed exactly once")
        self._window_config = self.payload["config"].get("finite_window_runtime")
        self._window_controller = None
        if target_no_repeat_ngram_size is not None:
            self.translator.decoder.target_no_repeat_ngram_size = max(0, int(target_no_repeat_ngram_size))
        self._install_window()
        self.execution_mode = execution_mode
        self._execution_graphs = None
        if execution_mode == "cuda_graphs":
            adapter = created[0]._pdo_history_adapter
            self._execution_graphs = QueryOneExecutionGraphs(
                self.translator.llm,
                lambda: adapter._context.get() is not None,
            )

    def _install_window(self) -> None:
        if self._window_config is None:
            return
        config = self._window_config
        self._window_controller = install_causal_window(
            self.translator,
            window_blocks=int(config["event_cap"]),
            retire_blocks=int(config["retire_events"]),
            source_frame_cap=int(config["source_frame_cap"]),
        )

    def reset(self) -> None:
        if self._window_controller is not None:
            self._window_controller.uninstall(self.translator)
        self.translator.reset()
        self._window_controller = None
        self._install_window()

    def accept_pcm(self, pcm: bytes, final: bool = False):
        return self.translator.accept_pcm(pcm, final=final)

    def execution_stats(self) -> dict:
        if self._execution_graphs is None:
            return {"mode": "eager", "resources": {}}
        return {
            "mode": "cuda_graphs",
            "resources": self._execution_graphs.stats(),
            "signatures": self._execution_graphs.signature_stats(),
        }

    def window_stats(self) -> dict:
        if self._window_controller is None:
            return {"enabled": False}
        return {"enabled": True, **self._window_controller.stats()}

    def close_execution_graphs(self) -> None:
        if self._execution_graphs is not None:
            self._execution_graphs.close()
            self._execution_graphs = None

    def stream(self, packets: Iterator[tuple[bytes, bool]]):
        for pcm, final in packets:
            yield from self.accept_pcm(pcm, final=final)
