"""Evaluate a lineage-verified BossCrafts checkpoint on streamed task examples."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
PINNED_TOKENIZERS_SITE = PROJECT_ROOT / "vendor" / "tokenizers_runtime_0_23"
if not (PINNED_TOKENIZERS_SITE / "tokenizers" / "tokenizers.pyd").is_file():
    raise RuntimeError("project-contained tokenizers 0.23 runtime is missing")
if "tokenizers" in sys.modules:
    raise RuntimeError("tokenizers was imported before the pinned runtime was selected")
sys.path.insert(0, str(PINNED_TOKENIZERS_SITE))

import tokenizers

if tokenizers.__version__ != "0.23.2":
    raise RuntimeError("project-contained tokenizers runtime version mismatch")

from bosscrafts_model.config import ModelConfig
from bosscrafts_model.evaluation import evaluate_model
from bosscrafts_model.model import EngineeringModel
from bosscrafts_model.pantheon_stages import ARCHITECTURE, ThreeStagePantheon
from bosscrafts_model.resumable_task_packing import (
    ResumableTaskDataset,
    audit_task_database,
)
from bosscrafts_model.tokenizer import NativeTokenizerBinding, bound_native_65k_config
from bosscrafts_model.training_checkpoint import load_model_checkpoint_for_inference

DEFAULT_DATABASE = (
    PROJECT_ROOT
    / "artifacts"
    / "corpora"
    / "bcnlt-current-spec-65536-full-resumable-tasks-v1"
    / "tasks.sqlite"
)
DEFAULT_CHECKPOINT = (
    PROJECT_ROOT
    / "artifacts"
    / "checkpoints"
    / "bounded-training-trial-v1"
    / "checkpoint.pt"
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--database", type=Path, default=DEFAULT_DATABASE)
    parser.add_argument(
        "--checkpoint-database",
        type=Path,
        help="training database recorded by the checkpoint; defaults to --database",
    )
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument(
        "--baseline-evaluation",
        type=Path,
        help="completed evaluation JSON to use as the frozen baseline",
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32")
    parser.add_argument("--full-model", action="store_true")
    parser.add_argument("--architecture", choices=("engineering", ARCHITECTURE), default="engineering")
    parser.add_argument("--stage-devices", help="Three CPU or CUDA devices for staged Pantheon")
    parser.add_argument("--split", choices=("train", "validation", "test"), default="validation")
    parser.add_argument("--max-examples", type=int, default=100)
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args()
    placement = None
    if arguments.stage_devices:
        if arguments.architecture != ARCHITECTURE:
            parser.error("--stage-devices requires staged Pantheon")
        try:
            placement = tuple(torch.device(item.strip()) for item in arguments.stage_devices.split(","))
        except (RuntimeError, ValueError) as error:
            parser.error(f"invalid stage device: {error}")
        if len(placement) != 3 or placement[0].type != arguments.device:
            parser.error("three devices are required and the first must match --device")
        if any(item.type not in ("cpu", "cuda") for item in placement):
            parser.error("stage devices must be CPU or CUDA")
        if any(item.type == "cuda" for item in placement) and not torch.cuda.is_available():
            parser.error("CUDA stage requested but unavailable")
    if not 1 <= arguments.max_examples <= 10_000:
        parser.error("max-examples must be between 1 and 10000")
    if arguments.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable")
    if arguments.dtype == "bfloat16" and arguments.device == "cuda" and not torch.cuda.is_bf16_supported():
        parser.error("CUDA bfloat16 was requested but is unsupported")

    binding = NativeTokenizerBinding.load()
    task_audit = audit_task_database(binding, arguments.database)
    checkpoint_task_audit = (
        audit_task_database(binding, arguments.checkpoint_database)
        if arguments.checkpoint_database is not None
        else task_audit
    )
    dataset = ResumableTaskDataset(binding, arguments.database)
    split_example_count = dataset.example_count(split=arguments.split)
    torch.manual_seed(7)
    if arguments.full_model:
        config = bound_native_65k_config(binding)
    else:
        config = ModelConfig.tiny(
            vocab_size=binding.vocab_size,
            tokenizer_manifest=binding.binding_sha256,
        )
    device = torch.device(arguments.device)
    dtype = torch.float32 if arguments.dtype == "float32" else torch.bfloat16
    if arguments.architecture == ARCHITECTURE:
        devices = placement or (device, device, device)
        model = ThreeStagePantheon.initialize_on_devices(
            config, (devices[0], devices[1], devices[2]), dtype
        )
        fingerprint = model.fingerprint()
    else:
        model = EngineeringModel(config).to(device=device, dtype=dtype)
        fingerprint = config.fingerprint()
    baseline_evaluation_sha256 = None
    if arguments.baseline_evaluation is None:
        baseline = evaluate_model(
            model,
            dataset.iter_examples(split=arguments.split),
            device=device,
            max_examples=arguments.max_examples,
        )
        baseline_source = "deterministic_random_initialization"
    else:
        baseline_path = arguments.baseline_evaluation.resolve()
        try:
            baseline_payload = json.loads(baseline_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError("baseline evaluation is unreadable") from error
        required_fields = (
            "mean_loss",
            "perplexity",
            "target_token_accuracy",
            "correct_target_token_count",
            "exact_match_count",
            "exact_match_rate",
            "language_mean_loss",
            "family_mean_loss",
            "cell_mean_loss",
        )
        if (
            type(baseline_payload) is not dict
            or baseline_payload.get("split") != arguments.split
            or baseline_payload.get("evaluation_complete") is not True
            or baseline_payload.get("example_count") != split_example_count
            or baseline_payload.get("split_example_count") != split_example_count
            or baseline_payload.get("task_database_identity_sha256")
            != task_audit.database_identity_sha256
            or baseline_payload.get("model_fingerprint") != fingerprint
            or any(field not in baseline_payload for field in required_fields)
        ):
            raise ValueError("baseline evaluation does not match the frozen evaluation split")
        baseline = SimpleNamespace(
            **{field: baseline_payload[field] for field in required_fields}
        )
        baseline_source = str(baseline_path)
        baseline_evaluation_sha256 = hashlib.sha256(
            baseline_path.read_bytes()
        ).hexdigest()
    state = load_model_checkpoint_for_inference(
        arguments.checkpoint,
        model,
        expected_task_database_identity_sha256=(
            checkpoint_task_audit.database_identity_sha256
        ),
        expected_binding_sha256=binding.binding_sha256,
        expected_model_fingerprint=fingerprint,
    )
    result = evaluate_model(
        model,
        dataset.iter_examples(split=arguments.split),
        device=device,
        max_examples=arguments.max_examples,
    )
    relative_improvement = (
        baseline.mean_loss - result.mean_loss
    ) / baseline.mean_loss
    language_regressions = sorted(
        language
        for language, loss in result.language_mean_loss.items()
        if language in baseline.language_mean_loss
        and loss > baseline.language_mean_loss[language]
    )
    family_regressions = sorted(
        family
        for family, loss in result.family_mean_loss.items()
        if family in baseline.family_mean_loss
        and loss > baseline.family_mean_loss[family]
    )
    cell_regressions = sorted(
        cell
        for cell, loss in result.cell_mean_loss.items()
        if cell in baseline.cell_mean_loss
        and loss > baseline.cell_mean_loss[cell]
    )
    promotion_threshold = 0.02
    payload = {
        **asdict(result),
        "baseline_correct_target_token_count": baseline.correct_target_token_count,
        "baseline_evaluation_sha256": baseline_evaluation_sha256,
        "baseline_source": baseline_source,
        "baseline_cell_mean_loss": baseline.cell_mean_loss,
        "baseline_exact_match_count": baseline.exact_match_count,
        "baseline_exact_match_rate": baseline.exact_match_rate,
        "baseline_family_mean_loss": baseline.family_mean_loss,
        "baseline_language_mean_loss": baseline.language_mean_loss,
        "baseline_mean_loss": baseline.mean_loss,
        "baseline_perplexity": baseline.perplexity,
        "baseline_target_token_accuracy": baseline.target_token_accuracy,
        "checkpoint_lineage_verified": True,
        "checkpoint_task_database_identity_sha256": (
            checkpoint_task_audit.database_identity_sha256
        ),
        "checkpoint_epoch_index": state.epoch_index,
        "checkpoint_step": state.step,
        "checkpoint_target_epochs": state.target_epochs,
        "checkpoint_training_complete": (
            state.epoch_index >= state.target_epochs
            and state.cursor_after_example_id is None
        ),
        "device": device.type,
        "dtype": str(dtype).removeprefix("torch."),
        "full_model": arguments.full_model,
        "model_fingerprint": fingerprint,
        "architecture": arguments.architecture,
        "family_regressions": family_regressions,
        "cell_regressions": cell_regressions,
        "language_regressions": language_regressions,
        "promotion_gate_passed": (
            relative_improvement >= promotion_threshold
            and not language_regressions
            and not family_regressions
            and not cell_regressions
        ),
        "promotion_threshold": promotion_threshold,
        "relative_loss_improvement": relative_improvement,
        "split": arguments.split,
        "split_example_count": split_example_count,
        "evaluated_fraction": result.example_count / split_example_count,
        "evaluation_complete": result.example_count == split_example_count,
        "target_token_accuracy_improved": (
            result.target_token_accuracy > baseline.target_token_accuracy
        ),
        "evaluation_task_database_identity_sha256": (
            task_audit.database_identity_sha256
        ),
        "task_database_identity_sha256": task_audit.database_identity_sha256,
    }
    rendered = json.dumps(payload, sort_keys=True)
    if arguments.output is not None:
        destination = arguments.output.resolve()
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(f".{destination.name}.tmp")
        temporary.write_text(rendered + "\n", encoding="utf-8")
        temporary.replace(destination)
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
