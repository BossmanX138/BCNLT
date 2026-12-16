# Guarded native training

The controller runs a CUDA BF16 native model in resumable chunks. It verifies calibration, the loss-mask audit, the resource preflight and the frozen database before issuing a gate. Training requires a gate tied to the existing user authorization and the selected plan.

## Plan contract

Supply a JSON object with exactly these fields.

| Field | Requirement |
| --- | --- |
| `schema_version` | `bosscrafts-native-training-plan-v1` |
| `database`, `database_file_sha256` | Absolute frozen training SQLite path and raw file SHA-256 |
| `loss_mask_receipt` | Absolute path to the audited loss-mask receipt |
| `calibration_promotion_manifest` | Absolute path to a successful promotion manifest with its calibrator, calibration artifact and strict receipt alongside it |
| `resource_preflight_receipt`, `resource_preflight_file_sha256` | Absolute path and raw SHA-256 of the maximum-length native no-update CUDA preflight |
| `initialization` | Object with `type` equal to `random_seed_7` |
| `device`, `dtype` | `cuda`, `bfloat16` |
| `gradient_checkpointing`, `adamw_no_foreach` | Both true |
| `target_optimizer_steps`, `steps_per_chunk` | Positive total and chunk size from 1 to 100 |
| `epochs`, `gradient_accumulation` | 1–100 epochs and positive examples per optimizer step |
| `learning_rate`, `warmup_ratio`, `minimum_learning_rate_ratio` | Finite values. Rate must be positive, warmup in [0, 1) and minimum ratio in (0, 1] |
| `resources` | Object containing positive byte limits for `minimum_free_cuda_bytes`, `maximum_cuda_allocated_bytes`, `minimum_free_host_bytes`, `minimum_free_disk_bytes` and `maximum_checkpoint_bytes` |

The CUDA limit must cover the preflight reserved peak, two BF16 AdamW moment tensors and a 512 MiB reserve. This estimates optimizer memory. The controller caps the CUDA allocator and checks the actual peak and checkpoint size after each chunk. The trainer verifies BF16 moment storage, finite model and optimizer tensors, and a change in sampled parameters. BF16 weights and moments can lose small updates to rounding. Disk checks reserve space for the next checkpoint. Published checkpoints are retained.

## Authorization and gate

Record the existing user request in a JSON object with exactly these fields.

- `schema_version` is `bosscrafts-training-authorization-v1`.
- `scope` is `native_training_after_calibration`.
- `source_reference` identifies the conversation and user message.
- `user_message` contains the original request.
- `plan_sha256` is the raw SHA-256 of the plan selected under that authorization.

The record preserves the request and the selected plan. Its source reference requires review because the controller cannot authenticate a conversation. `--describe-plan` prints candidate identities without issuing a gate.

```powershell
& $python scripts/run_guarded_native_training.py --plan $plan --describe-plan
& $python scripts/run_guarded_native_training.py --plan $plan --authorization-record $authorization --run-root $runRoot --output-gate $gate --build-gate
```

`--build-gate` verifies the promoted calibration and strict receipt, checks the plan and resource limits, and audits the locked database before writing a new gate. It does not start training. Record the raw SHA-256 of the plan and generated gate for the following commands.

```powershell
& $python scripts/run_guarded_native_training.py --plan $plan --plan-sha256 $planSha --gate $gate --gate-sha256 $gateSha --run-root $runRoot
& $python scripts/run_guarded_native_training.py --plan $plan --plan-sha256 $planSha --gate $gate --gate-sha256 $gateSha --run-root $runRoot --verify
& $python scripts/run_guarded_native_training.py --plan $plan --plan-sha256 $planSha --gate $gate --gate-sha256 $gateSha --run-root $runRoot --execute
```

The first command checks evidence. `--verify` also hashes and audits the database under a Windows deny-write handle. `--execute` repeats that verification once and reuses the result across chunks while holding the handle. The CUDA device name, memory size and PyTorch and CUDA versions must match the preflight. Add `--resume` to continue a run containing only its verified checkpoint and receipt chain. Unknown or interrupted files stop the controller for inspection.

The configured step horizon controls the learning rate schedule. Reaching a partial epoch produces a bounded training result. The existing bundle exporter requires completed epochs and independent acceptance. The resource preflight does not measure AdamW state or establish model quality.

## Three stage CPU offload

For `pantheon-three-stage-v1`, the plan may include `stage_devices` as
`["cuda", "cpu", "cpu"]`. The preflight must use the identical placement.
The first stage and shared embedding reside on CUDA device zero. The remaining
stages run on CPU. The guard budgets GPU and host memory for the measured
preflight and estimated BF16 AdamW states. Host memory also needs a 1 GiB
reserve. This placement can be slow.

Checkpoint resumes read the previous checkpoint through a private memory map
and write a separate checkpoint. Keep enough disk space for retained chunks.

### CPU AdamW with GPU-resident stages

For staged Pantheon, the optional plan field `"offloaded_adamw": true` selects
CPU gradient accumulation and CPU AdamW moments. Do not combine it with
`stage_devices`. Produce a matching maximum-length resource receipt with
`scripts/preflight_native_model_resources.py --architecture pantheon-three-stage-v1 --offloaded-adamw --optimizer-step-probe --sequence-length 2048 --target-tokens 2047 --memory-fraction 0.75`.
Specify a new `--output` path. The synthetic update is discarded. The guard
requires the measured optimizer step, adequate physical memory, Windows commit
headroom, and CUDA reserve. Calibration promotion and the other training
evidence remain required.
