"""Measure a disposable native model's CUDA forward/backward without updating weights."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
PINNED_TOKENIZERS = ROOT / "vendor" / "tokenizers_runtime_0_23"
if not (PINNED_TOKENIZERS / "tokenizers" / "tokenizers.pyd").is_file():
    raise RuntimeError("project-contained tokenizers runtime is missing")
if "tokenizers" in sys.modules:
    raise RuntimeError("tokenizers was imported before the pinned runtime")
sys.path[:0] = [str(ROOT), str(PINNED_TOKENIZERS)]

import tokenizers  # noqa: E402

from bosscrafts_model.model import EngineeringModel  # noqa: E402
from bosscrafts_model.offloaded_adamw import OffloadedAdamW  # noqa: E402
from bosscrafts_model.pantheon_stages import (  # noqa: E402
    ARCHITECTURE,
    ThreeStagePantheon,
)
from bosscrafts_model.tokenizer import (  # noqa: E402
    NativeTokenizerBinding,
    bound_native_65k_config,
)
from bosscrafts_model.training_resources import (  # noqa: E402
    available_host_bytes,
    guarded_stage_devices,
    placement_parameter_counts,
    process_memory_counters,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--architecture", choices=("engineering", ARCHITECTURE), default="engineering")
    parser.add_argument("--stage-devices", help="Guarded placement such as cuda,cpu,cpu")
    parser.add_argument("--offloaded-adamw", action="store_true")
    parser.add_argument("--optimizer-step-probe", action="store_true", help="Run one synthetic update without saving weights")
    parser.add_argument("--sequence-length", type=int, default=2048)
    parser.add_argument("--target-tokens", type=int, default=2047)
    parser.add_argument("--memory-fraction", type=float, default=0.65)
    parser.add_argument("--reserve-mib", type=int, default=512, help="Free VRAM to leave outside the probe")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.optimizer_step_probe and not args.offloaded_adamw:
        parser.error("optimizer step probe requires offloaded AdamW")
    placement = None
    if args.stage_devices:
        if args.architecture != ARCHITECTURE or args.device != 0:
            parser.error("stage placement requires staged Pantheon and CUDA device zero")
        try:
            placement = guarded_stage_devices(args.stage_devices.split(","))
        except ValueError as error:
            parser.error(str(error))
    if tokenizers.__version__ != "0.23.2":
        parser.error("pinned tokenizers version mismatch")
    if not 0 < args.memory_fraction <= 0.85 or not 128 <= args.reserve_mib <= 4096:
        parser.error("memory fraction must be in (0, 0.85] and reserve at least 128 MiB")
    if not torch.cuda.is_available() or not 0 <= args.device < torch.cuda.device_count():
        parser.error("requested CUDA device is unavailable")
    device = torch.device("cuda", args.device)
    with torch.cuda.device(device):
        if not torch.cuda.is_bf16_supported():
            parser.error("CUDA bfloat16 is unavailable")
    free, total = torch.cuda.mem_get_info(device)
    if free < total * args.memory_fraction + args.reserve_mib * 1024**2:
        parser.error("insufficient free VRAM for the requested cap and reserve")
    output = args.output.resolve() if args.output else None
    if output is not None and (not output.is_relative_to(ROOT) or output.exists()):
        parser.error("output must be a new file inside the BCNLT project")

    binding = NativeTokenizerBinding.load()
    config = bound_native_65k_config(binding)
    host_before = host_current = None
    if placement is not None or args.offloaded_adamw:
        if args.offloaded_adamw and placement is not None and "cpu" in placement:
            parser.error("offloaded AdamW requires GPU-resident stages")
        cpu_parameters = placement_parameter_counts(config, placement)[1] if placement else 0
        host_before = available_host_bytes()
        if host_before < 4 * cpu_parameters + 1024**3:
            parser.error("insufficient host memory for CPU weights, gradients and reserve")
        host_current = process_memory_counters()["committed"]
    if not 2 <= args.sequence_length <= config.max_sequence:
        parser.error("sequence length is outside the native model limit")
    if not 1 <= args.target_tokens < args.sequence_length:
        parser.error("target tokens must be between 1 and sequence length minus 1")
    torch.set_num_threads(4)
    torch.manual_seed(7)
    torch.cuda.set_per_process_memory_fraction(args.memory_fraction, device)
    torch.cuda.reset_peak_memory_stats(device)
    seed = binding.encode("def add(left, right):\n    return left + right\n")
    if not seed:
        raise RuntimeError("synthetic probe produced no tokens")
    token_ids = (seed * ((args.sequence_length + len(seed) - 1) // len(seed)))[
        : args.sequence_length
    ]
    if args.architecture == ARCHITECTURE:
        devices = tuple(torch.device(item) for item in placement) if placement else (device,) * 3
        model = ThreeStagePantheon.initialize_on_devices(
            config, (devices[0], devices[1], devices[2]), torch.bfloat16
        ).train()
        fingerprint = model.fingerprint()
        parameter_count = model.parameter_count()
    else:
        model = EngineeringModel(config).to(device=device, dtype=torch.bfloat16).train()
        fingerprint = config.fingerprint()
        parameter_count = config.parameter_count()
    model.gradient_checkpointing_enable()
    optimizer = OffloadedAdamW(model.parameters()) if args.offloaded_adamw else None
    ids = torch.tensor([token_ids], dtype=torch.long, device=device)
    start = args.sequence_length - args.target_tokens
    torch.cuda.synchronize(device)
    started = time.perf_counter()
    logits = model.forward_target_logits(ids, start)
    loss = torch.nn.functional.cross_entropy(
        logits.reshape(-1, config.vocab_size), ids[:, start:].reshape(-1)
    )
    loss.backward()
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    finite = bool(torch.isfinite(loss).item()) and (optimizer.gradients_finite() if optimizer else all(
        bool(torch.isfinite(parameter.grad).all().item())
        for parameter in model.parameters()
        if parameter.grad is not None
    ))
    if args.optimizer_step_probe and finite:
        optimizer.step()
        finite = all(
            bool(torch.isfinite(value).all())
            for state in optimizer.state.values()
            for value in state.values()
            if isinstance(value, torch.Tensor)
        )
    receipt = {
        "schema_version": "bosscrafts-native-resource-preflight-v1",
        "result": "pass" if finite else "fail",
        "device": torch.cuda.get_device_name(device),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "dtype": "bfloat16",
        "gradient_checkpointing": True,
        "memory_fraction": args.memory_fraction,
        "free_cuda_bytes_before": free,
        "total_cuda_bytes": total,
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(device),
        "sequence_length": args.sequence_length,
        "target_tokens": args.target_tokens,
        "forward_backward_seconds": round(elapsed, 3),
        "loss_finite": bool(torch.isfinite(loss).item()),
        "gradients_finite": finite,
        "parameter_count": parameter_count,
        "model_fingerprint": fingerprint,
        "binding_sha256": binding.binding_sha256,
        "tokenizer_sha256": binding.tokenizer_sha256,
        "tokenizers_version": tokenizers.__version__,
        "optimizer_steps": int(args.optimizer_step_probe and finite),
        "optimizer_state_measured": bool(args.optimizer_step_probe and finite),
        "checkpoint_written": False,
        "input": "synthetic_repeated_python_probe",
    }
    if args.architecture != "engineering":
        receipt["architecture"] = args.architecture
    if args.offloaded_adamw:
        receipt["offloaded_adamw"] = True
    if placement is not None or args.offloaded_adamw:
        counters = process_memory_counters()
        receipt.update({
            "host_free_bytes_before": host_before,
            "host_peak_working_set_bytes": counters["peak_working_set"],
            "host_peak_committed_increment_bytes": max(
                0, counters["peak_committed"] - int(host_current or 0)
            ),
        })
    if placement is not None:
        receipt["stage_devices"] = list(placement)
    encoded = json.dumps(receipt, indent=2, sort_keys=True) + "\n"
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(encoded)
    print(encoded, end="")
    return 0 if finite else 1


if __name__ == "__main__":
    raise SystemExit(main())
