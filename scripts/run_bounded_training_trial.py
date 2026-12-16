"""Run at most 100 verified training steps and write an atomic resumable checkpoint."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import tempfile
import time
from itertools import chain
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from bosscrafts_model.config import ModelConfig  # noqa: E402
from bosscrafts_model.model import EngineeringModel  # noqa: E402
from bosscrafts_model.offloaded_adamw import OffloadedAdamW  # noqa: E402
from bosscrafts_model.pantheon_stages import (  # noqa: E402
    ARCHITECTURE,
    ThreeStagePantheon,
)
from bosscrafts_model.resumable_task_packing import (  # noqa: E402
    ResumableTaskDataset,
    TaskDatabaseAuditResult,
    audit_task_database,
)
from bosscrafts_model.tokenizer import (  # noqa: E402
    EXPECTED_RUNTIME_VERSION,
    NativeTokenizerBinding,
    bound_native_65k_config,
)
from bosscrafts_model.trainer import run_training_steps  # noqa: E402
from bosscrafts_model.training_checkpoint import (  # noqa: E402
    load_model_checkpoint_for_inference,
    load_training_checkpoint,
    save_training_checkpoint,
)
from bosscrafts_model.training_schedule import cosine_learning_rate  # noqa: E402


def _write_json_atomic(path: Path, payload: dict[str, object]) -> None:
    """Publish a complete UTF-8 JSON document without exposing partial writes."""
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _parameter_probe(model: torch.nn.Module) -> tuple[torch.Tensor, ...]:
    """Sample fixed positions from each tensor to detect a no-op update."""
    return tuple(
        parameter.detach().reshape(-1)[:: max(1, parameter.numel() // 64)]
        .float().cpu().clone()
        for parameter in model.parameters()
        if parameter.numel()
    )


def build_training_plan(
    *,
    dtype: str,
    epochs: int,
    full_model: bool,
    gradient_accumulation: int,
    gradient_checkpointing: bool,
    learning_rate: float,
    warmup_ratio: float,
    minimum_learning_rate_ratio: float,
    planned_optimizer_steps: int,
    initialization: dict[str, object],
    adamw_no_foreach: bool,
    architecture: str = "engineering",
    offloaded_adamw: bool = False,
) -> dict[str, object]:
    warmup_steps = min(
        planned_optimizer_steps - 1,
        int(planned_optimizer_steps * warmup_ratio),
    )
    plan: dict[str, object] = {
        "dtype": dtype,
        "epochs": epochs,
        "full_model": full_model,
        "gradient_accumulation": gradient_accumulation,
        "gradient_checkpointing": gradient_checkpointing,
        "optimizer": {
            "amsgrad": False,
            "betas": [0.9, 0.999],
            "eps": 1e-8,
            "learning_rate": learning_rate,
            "name": "AdamW",
            "weight_decay": 0.01,
            **({"foreach": False} if adamw_no_foreach else {}),
        },
        "schedule": {
            "minimum_learning_rate_ratio": minimum_learning_rate_ratio,
            "name": "linear_warmup_cosine_decay",
            "planned_optimizer_steps": planned_optimizer_steps,
            "warmup_ratio": warmup_ratio,
            "warmup_steps": warmup_steps,
        },
        "schema_version": "bosscrafts-training-plan-v2",
        "seed": 7,
        "split": "train",
        "initialization": initialization,
    }
    if architecture != "engineering":
        plan["architecture"] = architecture
    if offloaded_adamw:
        plan["offloaded_adamw"] = True
    return plan


def main(
    argv: list[str] | None = None,
    *,
    verified_task_audit: TaskDatabaseAuditResult | None = None,
    verified_dataset: ResumableTaskDataset | None = None,
) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--status-output", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32")
    parser.add_argument("--full-model", action="store_true")
    parser.add_argument("--architecture", choices=("engineering", ARCHITECTURE), default="engineering")
    parser.add_argument("--stage-devices", help="Three comma separated devices for staged Pantheon")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--adamw-no-foreach", action="store_true")
    parser.add_argument("--offloaded-adamw", action="store_true")
    parser.add_argument("--require-finite-checkpoint", action="store_true")
    parser.add_argument("--require-bf16-adamw-state", action="store_true")
    parser.add_argument("--require-parameter-update", action="store_true")
    parser.add_argument("--gradient-accumulation", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=0.0002)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--minimum-learning-rate-ratio", type=float, default=0.1)
    parser.add_argument("--max-steps", type=int, required=True)
    parser.add_argument("--planned-optimizer-steps", type=int)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--resume-from", type=Path, help="Read a checkpoint without replacing it")
    parser.add_argument("--initial-model-checkpoint", type=Path)
    parser.add_argument("--initial-checkpoint-database", type=Path)
    parser.add_argument("--initialization-checkpoint-sha256")
    parser.add_argument("--initialization-database-identity-sha256")
    arguments = parser.parse_args(argv)
    if arguments.resume_from is not None and (
        not arguments.resume or not arguments.resume_from.is_file()
        or arguments.resume_from.resolve() == arguments.checkpoint.resolve()
    ):
        parser.error("--resume-from requires --resume and a distinct existing checkpoint")
    if arguments.stage_devices and arguments.architecture != ARCHITECTURE:
        parser.error("--stage-devices requires the staged Pantheon architecture")
    if arguments.offloaded_adamw and (
        arguments.architecture != ARCHITECTURE or arguments.device != "cuda" or arguments.stage_devices
    ):
        parser.error("offloaded AdamW requires GPU-resident staged Pantheon")
    stage_devices = None
    if arguments.stage_devices:
        try:
            stage_devices = tuple(torch.device(item.strip()) for item in arguments.stage_devices.split(","))
        except (RuntimeError, ValueError) as error:
            parser.error(f"invalid stage device: {error}")
        if len(stage_devices) != 3 or stage_devices[0].type != arguments.device:
            parser.error("three stage devices are required and the first must match --device")
        if any(device.type not in ("cpu", "cuda") for device in stage_devices):
            parser.error("stage devices must be CPU or CUDA")
        if any(device.type == "cuda" for device in stage_devices) and not torch.cuda.is_available():
            parser.error("CUDA stage requested but unavailable")
    if not 1 <= arguments.max_steps <= 100:
        parser.error("bounded trial max-steps must be between 1 and 100")
    if arguments.gradient_accumulation < 1:
        parser.error("gradient accumulation must be positive")
    if not 1 <= arguments.epochs <= 100:
        parser.error("epochs must be between 1 and 100")
    if not math.isfinite(arguments.learning_rate) or arguments.learning_rate <= 0:
        parser.error("learning rate must be finite and positive")
    if not math.isfinite(arguments.warmup_ratio) or not 0 <= arguments.warmup_ratio < 1:
        parser.error("warmup ratio must be in [0, 1)")
    if (
        not math.isfinite(arguments.minimum_learning_rate_ratio)
        or not 0 < arguments.minimum_learning_rate_ratio <= 1
    ):
        parser.error("minimum learning-rate ratio must be in (0, 1]")
    if arguments.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable")
    if arguments.dtype == "bfloat16" and arguments.device == "cuda" and not torch.cuda.is_bf16_supported():
        parser.error("CUDA bfloat16 was requested but is unsupported")
    if (arguments.initial_model_checkpoint is None) != (
        arguments.initial_checkpoint_database is None
    ):
        parser.error(
            "initial-model-checkpoint and initial-checkpoint-database must be supplied together"
        )
    if (arguments.initialization_checkpoint_sha256 is None) != (
        arguments.initialization_database_identity_sha256 is None
    ):
        parser.error("both initialization SHA-256 identities must be supplied together")
    for name, value in (
        ("initialization-checkpoint-sha256", arguments.initialization_checkpoint_sha256),
        (
            "initialization-database-identity-sha256",
            arguments.initialization_database_identity_sha256,
        ),
    ):
        if value is not None and (
            len(value) != 64
            or any(character not in "0123456789abcdef" for character in value)
        ):
            parser.error(f"{name} must be a lowercase SHA-256 digest")
    if (
        arguments.initial_model_checkpoint is None
        and arguments.initialization_checkpoint_sha256 is not None
        and not arguments.resume
    ):
        parser.error("fingerprint-only initialization is allowed only when resuming")
    if (
        not arguments.resume
        and arguments.checkpoint.exists()
    ):
        parser.error("checkpoint already exists; use --resume or a new destination")
    if (
        arguments.initial_model_checkpoint is not None
        and arguments.initial_model_checkpoint.resolve() == arguments.checkpoint.resolve()
    ):
        parser.error("initial checkpoint and destination checkpoint must differ")

    torch.manual_seed(7)
    torch.set_num_threads(4 if stage_devices and "cpu" in stage_devices else 2)
    device = torch.device(arguments.device)
    dtype = torch.float32 if arguments.dtype == "float32" else torch.bfloat16
    cuda_devices = tuple(dict.fromkeys(
        item for item in (stage_devices or (device,)) if item.type == "cuda"
    ))
    for cuda_device in cuda_devices:
        torch.cuda.reset_peak_memory_stats(cuda_device)
    binding = NativeTokenizerBinding.load()
    if verified_task_audit is None:
        task_audit = audit_task_database(binding, arguments.database)
    else:
        # Only the in-process guarded controller supplies this after auditing
        # the database while holding a deny-write handle for the entire run.
        if (
            type(verified_task_audit) is not TaskDatabaseAuditResult
            or not verified_task_audit.audit_passed
            or verified_task_audit.database_path != arguments.database.resolve()
        ):
            raise ValueError("verified task audit does not match the database")
        task_audit = verified_task_audit
    if verified_dataset is None:
        dataset = ResumableTaskDataset(binding, arguments.database)
    else:
        if (
            type(verified_dataset) is not ResumableTaskDataset
            or verified_dataset.database_path != arguments.database.resolve()
            or verified_dataset.metadata.get("binding_sha256") != binding.binding_sha256
        ):
            raise ValueError("verified dataset does not match the database binding")
        dataset = verified_dataset
    train_example_count = dataset.example_count(split="train")
    if train_example_count < 1:
        raise ValueError("training database contains no train examples")
    optimizer_steps_per_epoch = math.ceil(
        train_example_count / arguments.gradient_accumulation
    )
    available_optimizer_steps = optimizer_steps_per_epoch * arguments.epochs
    planned_optimizer_steps = (
        available_optimizer_steps
        if arguments.planned_optimizer_steps is None
        else arguments.planned_optimizer_steps
    )
    if not 1 <= planned_optimizer_steps <= available_optimizer_steps:
        parser.error("planned optimizer steps must fit within the selected epochs")
    warmup_steps = min(
        planned_optimizer_steps - 1,
        int(planned_optimizer_steps * arguments.warmup_ratio),
    )
    if arguments.full_model:
        config = bound_native_65k_config(binding)
    else:
        config = ModelConfig.tiny(
            vocab_size=binding.vocab_size,
            tokenizer_manifest=binding.binding_sha256,
        )
    config.check_manifest(binding.binding_sha256)
    initialization: dict[str, object] = {"type": "random_seed_7"}
    initial_task_audit = None
    initial_checkpoint_path = None
    if arguments.initial_model_checkpoint is not None:
        initial_checkpoint_path = arguments.initial_model_checkpoint.resolve()
        if not initial_checkpoint_path.is_file():
            parser.error("initial model checkpoint does not exist")
        if arguments.initial_checkpoint_database is None:
            raise RuntimeError("validated initial checkpoint database is missing")
        initial_task_audit = audit_task_database(
            binding, arguments.initial_checkpoint_database.resolve()
        )
        observed_checkpoint_sha256 = _sha256_file(initial_checkpoint_path)
        if (
            arguments.initialization_checkpoint_sha256 is not None
            and arguments.initialization_checkpoint_sha256
            != observed_checkpoint_sha256
        ):
            raise ValueError("initial checkpoint SHA-256 mismatch")
        if (
            arguments.initialization_database_identity_sha256 is not None
            and arguments.initialization_database_identity_sha256
            != initial_task_audit.database_identity_sha256
        ):
            raise ValueError("initial checkpoint database identity mismatch")
        initialization = {
            "type": "verified_completed_checkpoint",
            "checkpoint_sha256": observed_checkpoint_sha256,
            "task_database_identity_sha256": (
                initial_task_audit.database_identity_sha256
            ),
        }
    elif arguments.initialization_checkpoint_sha256 is not None:
        initialization = {
            "type": "verified_completed_checkpoint",
            "checkpoint_sha256": arguments.initialization_checkpoint_sha256,
            "task_database_identity_sha256": (
                arguments.initialization_database_identity_sha256
            ),
        }
    training_plan = build_training_plan(
        dtype=arguments.dtype,
        epochs=arguments.epochs,
        full_model=arguments.full_model,
        gradient_accumulation=arguments.gradient_accumulation,
        gradient_checkpointing=arguments.gradient_checkpointing,
        learning_rate=arguments.learning_rate,
        warmup_ratio=arguments.warmup_ratio,
        minimum_learning_rate_ratio=arguments.minimum_learning_rate_ratio,
        planned_optimizer_steps=planned_optimizer_steps,
        initialization=initialization,
        adamw_no_foreach=arguments.adamw_no_foreach,
        architecture=arguments.architecture,
        offloaded_adamw=arguments.offloaded_adamw,
    )
    if stage_devices is not None:
        training_plan["stage_devices"] = [str(item) for item in stage_devices]
    training_plan_sha256 = hashlib.sha256(
        json.dumps(training_plan, separators=(",", ":"), sort_keys=True).encode("utf-8")
    ).hexdigest()
    if arguments.architecture == ARCHITECTURE:
        placement = stage_devices or (device, device, device)
        model = ThreeStagePantheon.initialize_on_devices(
            config, (placement[0], placement[1], placement[2]), dtype
        )
        model_fingerprint = model.fingerprint()
    else:
        model = EngineeringModel(config).to(device=device, dtype=dtype)
        model_fingerprint = config.fingerprint()
    if arguments.gradient_checkpointing:
        model.gradient_checkpointing_enable()
    def scheduled_learning_rate(step_index: int) -> float:
        return cosine_learning_rate(
            step_index,
            total_steps=planned_optimizer_steps,
            peak_learning_rate=arguments.learning_rate,
            warmup_steps=warmup_steps,
            minimum_ratio=arguments.minimum_learning_rate_ratio,
        )

    if arguments.offloaded_adamw:
        optimizer = OffloadedAdamW(model.parameters(), lr=scheduled_learning_rate(0))
    else:
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=scheduled_learning_rate(0), betas=(0.9, 0.999),
            eps=1e-8, weight_decay=0.01, amsgrad=False,
            foreach=False if arguments.adamw_no_foreach else None,
        )

    initial_steps = 0
    initial_examples = 0
    epoch_index = 0
    cursor: str | None = None
    last_example_id: str | None = None
    if arguments.resume:
        state = load_training_checkpoint(
            arguments.resume_from or arguments.checkpoint,
            model,
            optimizer,
            expected_task_database_identity_sha256=task_audit.database_identity_sha256,
            expected_binding_sha256=binding.binding_sha256,
            expected_model_fingerprint=model_fingerprint,
            expected_target_epochs=arguments.epochs,
            expected_training_plan_sha256=training_plan_sha256,
        )
        initial_steps = state.step
        initial_examples = state.examples_seen
        epoch_index = state.epoch_index
        cursor = state.cursor_after_example_id
        last_example_id = state.last_example_id
    elif initial_checkpoint_path is not None:
        if initial_task_audit is None:
            raise RuntimeError("initial checkpoint audit was not prepared")
        initial_state = load_model_checkpoint_for_inference(
            initial_checkpoint_path,
            model,
            expected_task_database_identity_sha256=(
                initial_task_audit.database_identity_sha256
            ),
            expected_binding_sha256=binding.binding_sha256,
            expected_model_fingerprint=model_fingerprint,
        )
        if not (
            initial_state.epoch_index >= initial_state.target_epochs
            and initial_state.cursor_after_example_id is None
        ):
            raise ValueError("initial model checkpoint training is incomplete")

    if initial_steps >= planned_optimizer_steps:
        raise ValueError("checkpoint already reached the planned optimizer steps")
    parameter_probe = _parameter_probe(model) if arguments.require_parameter_update else None
    remaining_steps = min(arguments.max_steps, planned_optimizer_steps - initial_steps)
    invocation_steps = 0
    invocation_examples = 0
    invocation_sequence_tokens = 0
    invocation_target_tokens = 0
    invocation_weighted_loss = 0.0
    gradients_finite = True
    last_learning_rate = float(optimizer.param_groups[0]["lr"])
    for cuda_device in cuda_devices:
        torch.cuda.synchronize(cuda_device)
    training_started = time.perf_counter()
    while remaining_steps and epoch_index < arguments.epochs:
        examples = dataset.iter_examples(split="train", after_example_id=cursor)
        first = next(examples, None)
        if first is None:
            epoch_index += 1
            cursor = None
            continue
        requested_steps = remaining_steps
        result = run_training_steps(
            model,
            optimizer,
            chain((first,), examples),
            device=device,
            max_steps=requested_steps,
            gradient_accumulation=arguments.gradient_accumulation,
            step_offset=initial_steps + invocation_steps,
            learning_rate_schedule=scheduled_learning_rate,
        )
        invocation_steps += result.optimizer_steps
        invocation_examples += result.examples_seen
        invocation_sequence_tokens += result.sequence_tokens_seen
        invocation_target_tokens += result.target_tokens_seen
        invocation_weighted_loss += result.mean_loss * result.examples_seen
        gradients_finite = gradients_finite and result.gradients_finite
        last_learning_rate = result.last_learning_rate
        remaining_steps -= result.optimizer_steps
        cursor = result.last_example_id
        last_example_id = result.last_example_id
        if result.optimizer_steps < requested_steps or next(examples, None) is None:
            epoch_index += 1
            cursor = None
    for cuda_device in cuda_devices:
        torch.cuda.synchronize(cuda_device)
    training_seconds = time.perf_counter() - training_started
    if last_example_id is None:
        raise ValueError("training database contains no train examples")
    total_steps = initial_steps + invocation_steps
    total_examples = initial_examples + invocation_examples
    mean_loss = (
        invocation_weighted_loss / invocation_examples
        if invocation_examples
        else 0.0
    )
    parameters_finite = None
    optimizer_state_finite = None
    optimizer_moments_bf16 = None
    sampled_parameters_changed = None
    if arguments.require_finite_checkpoint:
        parameters_finite = all(
            bool(torch.isfinite(parameter.detach()).all())
            for parameter in model.parameters()
        )
        optimizer_state_finite = bool(optimizer.state) and all(
            bool(torch.isfinite(value).all())
            for state in optimizer.state.values()
            for value in state.values()
            if isinstance(value, torch.Tensor)
        )
        if not parameters_finite or not optimizer_state_finite:
            raise RuntimeError("refusing to save non-finite model or optimizer state")
    if arguments.require_bf16_adamw_state:
        optimizer_moments_bf16 = bool(optimizer.state) and all(
            isinstance(state.get(name), torch.Tensor)
            and state[name].dtype == torch.bfloat16
            for state in optimizer.state.values()
            for name in ("exp_avg", "exp_avg_sq")
        )
        if not optimizer_moments_bf16:
            raise RuntimeError("AdamW moments exceed the approved BF16 resource plan")
    if parameter_probe is not None:
        current_probe = _parameter_probe(model)
        sampled_parameters_changed = any(
            not torch.equal(before, after)
            for before, after in zip(parameter_probe, current_probe, strict=True)
        )
        if not sampled_parameters_changed:
            raise RuntimeError("no sampled parameters changed during this training chunk")
    checkpoint_started = time.perf_counter()
    save_training_checkpoint(
        arguments.checkpoint,
        model,
        optimizer,
        step=total_steps,
        examples_seen=total_examples,
        epoch_index=epoch_index,
        target_epochs=arguments.epochs,
        last_example_id=last_example_id,
        cursor_after_example_id=cursor,
        task_database_identity_sha256=task_audit.database_identity_sha256,
        binding_sha256=binding.binding_sha256,
        model_fingerprint=model_fingerprint,
        training_plan_sha256=training_plan_sha256,
    )
    checkpoint_write_seconds = time.perf_counter() - checkpoint_started
    payload = {
        "schema_version": "bosscrafts-training-progress-v1",
        "binding_sha256": binding.binding_sha256,
        "checkpoint": str(arguments.checkpoint.resolve()),
        "checkpoint_size_bytes": arguments.checkpoint.stat().st_size,
        "checkpoint_written": True,
        "device": device.type,
        "dtype": str(dtype).removeprefix("torch."),
        "full_model": arguments.full_model,
        "gradient_checkpointing": model.gradient_checkpointing,
        "epoch_index": epoch_index,
        "target_epochs": arguments.epochs,
        "gradients_finite": gradients_finite,
        "parameters_finite": parameters_finite,
        "optimizer_state_finite": optimizer_state_finite,
        "optimizer_moments_bf16": optimizer_moments_bf16,
        "sampled_parameters_changed": sampled_parameters_changed,
        "invocation_examples_seen": invocation_examples,
        "invocation_optimizer_steps": invocation_steps,
        "invocation_sequence_tokens_seen": invocation_sequence_tokens,
        "invocation_target_tokens_seen": invocation_target_tokens,
        "last_example_id": last_example_id,
        "learning_rate": last_learning_rate,
        "max_cuda_memory_bytes": max(
            (int(torch.cuda.max_memory_allocated(item)) for item in cuda_devices), default=0
        ),
        "mean_loss": mean_loss,
        "model_fingerprint": model_fingerprint,
        "architecture": arguments.architecture,
        "planned_optimizer_steps": planned_optimizer_steps,
        "optimizer_steps_remaining": max(0, planned_optimizer_steps - total_steps),
        "optimizer_step_fraction": min(1.0, total_steps / planned_optimizer_steps),
        "task_database_identity_sha256": task_audit.database_identity_sha256,
        "training_seconds": training_seconds,
        "sequence_tokens_per_second": (
            invocation_sequence_tokens / training_seconds if training_seconds > 0 else 0.0
        ),
        "target_tokens_per_second": (
            invocation_target_tokens / training_seconds if training_seconds > 0 else 0.0
        ),
        "checkpoint_write_seconds": checkpoint_write_seconds,
        "tokenizer_sha256": binding.tokenizer_sha256,
        "tokenizers_version": EXPECTED_RUNTIME_VERSION,
        "training_plan_sha256": training_plan_sha256,
        "initialization": initialization,
        "total_examples_seen": total_examples,
        "total_optimizer_steps": total_steps,
        "planned_steps_complete": total_steps >= planned_optimizer_steps,
        "training_complete": epoch_index >= arguments.epochs,
    }
    if arguments.status_output is not None:
        _write_json_atomic(arguments.status_output, payload)
    print(json.dumps(payload, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
