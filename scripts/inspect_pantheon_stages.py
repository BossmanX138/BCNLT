"""Inspect full Pantheon dimensions and optionally run a small CPU gradient probe."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from bosscrafts_model.config import ModelConfig  # noqa: E402
from bosscrafts_model.pantheon_stages import (  # noqa: E402
    ARCHITECTURE,
    STAGE_NAMES,
    ThreeStagePantheon,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--full-cpu-probe", action="store_true",
                        help="Allocate full BF16 weights on CPU for a short forward pass")
    arguments = parser.parse_args()
    with torch.device("meta"):
        model = ThreeStagePantheon()
    actual = sum(parameter.numel() for parameter in model.parameters())
    if actual != model.parameter_count():
        raise RuntimeError("parameter formula does not match the model")
    report: dict[str, object] = {
        "architecture": ARCHITECTURE,
        "parameter_count": actual,
        "model_fingerprint": model.fingerprint(),
        "layers_per_stage": model.config.layers,
        "stage_parameters": {
            name: sum(parameter.numel() for parameter in model.stages[name].parameters())
            for name in STAGE_NAMES
        },
        "shared_embedding_parameters": model.embedding.weight.numel(),
        "bf16_weight_bytes": actual * 2,
        "optimizer_steps": 0,
    }
    if arguments.probe:
        torch.set_num_threads(2)
        torch.manual_seed(7)
        tiny = ThreeStagePantheon.initialize_on_devices(
            ModelConfig.tiny(layers=1), (torch.device("cpu"),) * 3, torch.float32
        )
        tiny.gradient_checkpointing_enable()
        ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
        logits, routes = tiny(ids)
        prefix, _ = tiny(ids[:, :2])
        causal = torch.allclose(logits[:, :2], prefix, atol=1e-5, rtol=1e-5)
        with torch.inference_mode():
            _, caches = tiny.generation_hidden(ids[:, :3])
            cached, _ = tiny.generation_hidden(ids[:, 3:], caches)
            cached_logits = torch.nn.functional.linear(cached, tiny.embedding.weight)
            cache_matches = torch.allclose(cached_logits, logits[:, 3:], atol=1e-5, rtol=1e-5)
        loss = torch.nn.functional.cross_entropy(
            tiny.forward_target_logits(ids, 2).reshape(-1, tiny.config.vocab_size),
            ids[:, 2:].reshape(-1),
        )
        loss.backward()
        finite = all(
            parameter.grad is not None and bool(torch.isfinite(parameter.grad).all())
            for parameter in tiny.parameters()
        )
        generated = tiny.generate(ids, max_new_tokens=2)
        report["tiny_probe"] = {
            "causal_prefix_matches": bool(causal),
            "cached_logits_match": bool(cache_matches),
            "finite_gradients": finite,
            "route_count": len(routes),
            "generated_tokens": generated.shape[1] - ids.shape[1],
        }
        if not causal or not cache_matches or not finite:
            raise RuntimeError("staged model probe failed")
    if arguments.full_cpu_probe:
        torch.set_num_threads(4)
        torch.manual_seed(7)
        full = ThreeStagePantheon.initialize_on_devices(
            ModelConfig(), (torch.device("cpu"),) * 3, torch.bfloat16
        ).eval()
        with torch.inference_mode():
            ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
            logits = full.forward_target_logits(ids, 2)
        finite = bool(torch.isfinite(logits).all())
        report["full_cpu_probe"] = {
            "logit_shape": list(logits.shape), "finite_logits": finite,
            "dtype": "bfloat16", "optimizer_steps": 0,
        }
        if not finite:
            raise RuntimeError("full CPU forward probe produced nonfinite logits")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
