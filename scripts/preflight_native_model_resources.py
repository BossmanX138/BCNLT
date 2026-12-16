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
from bosscrafts_model.pantheon_stages import (  # noqa: E402
    ARCHITECTURE,
    ThreeStagePantheon,
)
from bosscrafts_model.tokenizer import (  # noqa: E402
    NativeTokenizerBinding,
    bound_native_65k_config,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--architecture", choices=("engineering", ARCHITECTURE), default="engineering")
    parser.add_argument("--sequence-length", type=int, default=2048)
    parser.add_argument("--target-tokens", type=int, default=2047)
    parser.add_argument("--memory-fraction", type=float, default=0.65)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if tokenizers.__version__ != "0.23.2":
        parser.error("pinned tokenizers version mismatch")
    if not 0 < args.memory_fraction <= 0.75:
        parser.error("memory fraction must be in (0, 0.75]")
    if not torch.cuda.is_available() or not 0 <= args.device < torch.cuda.device_count():
        parser.error("requested CUDA device is unavailable")
    device = torch.device("cuda", args.device)
    with torch.cuda.device(device):
        if not torch.cuda.is_bf16_supported():
            parser.error("CUDA bfloat16 is unavailable")
    free, total = torch.cuda.mem_get_info(device)
    if free < total * args.memory_fraction + 512 * 1024**2:
        parser.error("insufficient free VRAM for the requested cap plus 512 MiB reserve")
    output = args.output.resolve() if args.output else None
    if output is not None and (not output.is_relative_to(ROOT) or output.exists()):
        parser.error("output must be a new file inside the BCNLT project")

    binding = NativeTokenizerBinding.load()
    config = bound_native_65k_config(binding)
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
        model = ThreeStagePantheon.initialize_on_devices(
            config, (device, device, device), torch.bfloat16
        ).train()
        fingerprint = model.fingerprint()
        parameter_count = model.parameter_count()
    else:
        model = EngineeringModel(config).to(device=device, dtype=torch.bfloat16).train()
        fingerprint = config.fingerprint()
        parameter_count = config.parameter_count()
    model.gradient_checkpointing_enable()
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
    finite = bool(torch.isfinite(loss).item()) and all(
        bool(torch.isfinite(parameter.grad).all().item())
        for parameter in model.parameters()
        if parameter.grad is not None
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
        "optimizer_steps": 0,
        "optimizer_state_measured": False,
        "checkpoint_written": False,
        "input": "synthetic_repeated_python_probe",
    }
    if args.architecture != "engineering":
        receipt["architecture"] = args.architecture
    encoded = json.dumps(receipt, indent=2, sort_keys=True) + "\n"
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(encoded)
    print(encoded, end="")
    return 0 if finite else 1


if __name__ == "__main__":
    raise SystemExit(main())
