# Three stage Pantheon

The experimental architecture `pantheon-three-stage-v1` connects three independently
weighted stacks. Each stack has 24 transformer layers, its own six processing
modules and router, and a learned trilinear fusion. The shared token embedding
also serves as the final output projection.

1. **Start** embeds token IDs and processes them through the first stack.
2. **Middle** processes the causal hidden states from the start stack.
3. **Final** processes the middle states, normalizes them and projects them to
   token scores for delivery.

Each fusion multiplies three projected streams from the stage input, the current
processed state and the previous token's processed state. The previous state
is zero at the first position. The factorized map is trilinear in its three
normalized inputs. The complete network also contains nonlinear operations.
Stage names describe their position. Specialized behavior requires training and
evaluation.

The production configuration has 1,453,495,058 parameters. Each stack has
456,536,326 parameters and the shared embedding has 83,886,080. Three separate
copies of the original 540M model would also duplicate the embedding tables.
The original single stack architecture remains available with its original
fingerprint.

## Inspect and verify

```powershell
& .\.venv\Scripts\python.exe scripts/inspect_pantheon_stages.py --probe
```

This counts the production model on the meta device and runs a small CPU
causality, gradient and generation probe. It performs no optimizer updates.
Add `--full-cpu-probe` to allocate the full BF16 model for a short CPU forward
pass. This requires roughly 3 GB for weights plus working memory.

## Training and inference

The existing guarded training controller accepts the optional plan field
`"architecture": "pantheon-three-stage-v1"`. Omit it for the original model.
The plan must reference a matching maximum length resource preflight. On a
CUDA device with sufficient free memory, generate that receipt using

```powershell
& .\.venv\Scripts\python.exe scripts/preflight_native_model_resources.py --architecture pantheon-three-stage-v1 --output artifacts/preflights/pantheon-three-stage.json
```

The guarded controller also supports CPU offload. Set `stage_devices` to
`["cuda", "cpu", "cpu"]` in the plan and generate a matching preflight with

```powershell
& $python scripts/preflight_native_model_resources.py --architecture pantheon-three-stage-v1 --stage-devices cuda,cpu,cpu --output $newReceipt
```

The first stage and shared embedding run on CUDA device zero. The other
stages run on CPU. The guard budgets GPU memory and host memory for their
respective parameters and estimated AdamW states. This placement can be slow.
The controller also requires promoted calibration and frozen training database
evidence described in [Guarded native training](guarded-native-training.md).
The original 540M preflight cannot establish resource readiness for this model.
At BF16, weights alone occupy about 2.91 GB. Gradients and AdamW moments bring
the minimum to about 11.63 GB before activations and temporary allocations.
The RTX 3070 cannot hold this training configuration on its own.

Checkpoint inference accepts `--architecture pantheon-three-stage-v1` and the
matching checkpoint and database arguments. Optional `--stage-devices` on the
bounded training and checkpoint inference commands accepts three CPU or CUDA
devices in start, middle and final order. The guarded controller currently
uses CUDA device zero plus optional CPU stages. Generation keeps separate attention caches and the previous
processed state for the trilinear fusion in each stage. The CPU probe compares
cached logits with a full causal forward pass.
## GPU-resident computation with CPU AdamW

The optional `--offloaded-adamw` path keeps all three stacks on CUDA and transfers
completed gradients to CPU. AdamW moments and gradient accumulation stay on CPU.
The optimizer uses BF16 moments with BF16 model weights. This mode requires a
separate resource receipt with `--optimizer-step-probe`, which performs one
synthetic update and discards the model. It does not produce trained weights.

On the RTX 3070, a 2,048-token synthetic probe completed forward/backward and
one optimizer step with finite values. Peak CUDA reservation was 4,917,821,440
bytes. The process reached a 10,787,434,496-byte working set and a
16,761,692,160-byte committed-memory increment. These measurements apply to the
tested Windows/PyTorch runtime and available resources. The training guard checks
physical memory and Windows commit availability again before launch.
