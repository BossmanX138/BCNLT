import hashlib
import tempfile
import unittest
from pathlib import Path

import torch

from bosscrafts_model.config import ModelConfig
from bosscrafts_model.inference_bundle import (
    export_inference_bundle,
    load_inference_bundle,
)
from bosscrafts_model.pantheon_stages import (
    ThreeStagePantheon,
    pantheon_parameter_count,
)
from bosscrafts_model.tokenizer import NativeTokenizerBinding
from bosscrafts_model.training_checkpoint import (
    load_training_checkpoint,
    save_training_checkpoint,
)
from bosscrafts_model.training_resources import (
    guarded_stage_devices,
    placement_parameter_counts,
)


class PantheonStageTests(unittest.TestCase):
    def test_resumed_optimizer_does_not_modify_source_checkpoint(self):
        model = ThreeStagePantheon(ModelConfig.tiny(layers=1))
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, foreach=False)
        ids = torch.tensor([[1, 2, 3]], dtype=torch.long)
        model.forward_target_logits(ids, 2).float().square().mean().backward()
        optimizer.step()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "previous.pt"
            save_training_checkpoint(
                path, model, optimizer, step=1, examples_seen=1, epoch_index=0,
                target_epochs=2, last_example_id="a" * 64, cursor_after_example_id="a" * 64,
                task_database_identity_sha256="b" * 64, binding_sha256="c" * 64,
                model_fingerprint=model.fingerprint(), training_plan_sha256="d" * 64,
            )
            before = hashlib.sha256(path.read_bytes()).hexdigest()
            restored = ThreeStagePantheon(ModelConfig.tiny(layers=1))
            restored_optimizer = torch.optim.AdamW(restored.parameters(), lr=0.001, foreach=False)
            load_training_checkpoint(
                path, restored, restored_optimizer,
                expected_task_database_identity_sha256="b" * 64,
                expected_binding_sha256="c" * 64,
                expected_model_fingerprint=restored.fingerprint(),
                expected_target_epochs=2, expected_training_plan_sha256="d" * 64,
            )
            restored_optimizer.zero_grad(set_to_none=True)
            restored.forward_target_logits(ids, 2).float().square().mean().backward()
            restored_optimizer.step()
            self.assertEqual(before, hashlib.sha256(path.read_bytes()).hexdigest())

    def test_cached_logits_and_parameter_counts(self):
        config = ModelConfig.tiny(layers=1)
        model = ThreeStagePantheon.initialize_on_devices(
            config, (torch.device("cpu"),) * 3, torch.float32
        ).eval()
        self.assertEqual(sum(p.numel() for p in model.parameters()), pantheon_parameter_count(config))
        ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
        with torch.inference_mode():
            full, _ = model(ids)
            _, cache = model.generation_hidden(ids[:, :3])
            hidden, _ = model.generation_hidden(ids[:, 3:], cache)
            cached = torch.nn.functional.linear(hidden, model.embedding.weight)
        self.assertTrue(torch.allclose(full[:, 3:], cached, atol=1e-5, rtol=1e-5))
        placement = guarded_stage_devices(["cuda", "cpu", "cpu"])
        gpu, cpu = placement_parameter_counts(config, placement)
        self.assertEqual(gpu + cpu, pantheon_parameter_count(config))

    def test_staged_bundle_round_trip(self):
        binding = NativeTokenizerBinding.load()
        config = ModelConfig.tiny(
            vocab_size=binding.vocab_size, tokenizer_manifest=binding.binding_sha256,
            width=16, heads=2, layers=1, ff_width=32, module_width=8,
        )
        model = ThreeStagePantheon(config)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "checkpoint.pt"
            save_training_checkpoint(
                checkpoint, model, optimizer, step=1, examples_seen=1, epoch_index=1,
                target_epochs=1, last_example_id="a" * 64, cursor_after_example_id=None,
                task_database_identity_sha256="b" * 64, binding_sha256=binding.binding_sha256,
                model_fingerprint=model.fingerprint(), training_plan_sha256="c" * 64,
            )
            export_inference_bundle(
                checkpoint, root / "bundle", model, binding=binding,
                expected_task_database_identity_sha256="b" * 64,
                expected_model_fingerprint=model.fingerprint(),
            )
            restored = ThreeStagePantheon(config)
            load_inference_bundle(
                root / "bundle", restored, expected_task_database_identity_sha256="b" * 64,
                expected_binding_sha256=binding.binding_sha256,
                expected_model_fingerprint=restored.fingerprint(),
            )
            for name, value in model.state_dict().items():
                self.assertTrue(torch.equal(value, restored.state_dict()[name]), name)
