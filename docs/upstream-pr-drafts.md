# Draft pull requests for huggingface/picotron

Status: submitted on 2026-12-04 as huggingface/picotron #44 (E), #45 (A), #46 (B), #47 (C), #48 (D). Each PR is one branch off `59714b1`, one commit, and links back to
https://github.com/mercurybits/picotron-parity-lab for the full experiment. Suggested order: PR A, PR B, then C–E.

---

## PR A — fix: synchronise gradients across context-parallel ranks when dp_size == 1

Branch: `fix/cp-grad-sync` · Files: `train.py` (+4 −1)

**Problem**

`DataParallelBucket` averages gradients over the `cp_dp` group, but `train.py` only wraps the model when
`dp_size > 1`:

```python
if pgm.process_group_manager.dp_world_size > 1:
    model = DataParallelBucket(model)
```

With `cp_size > 1` and `dp_size == 1`, no gradient all-reduce happens. Each CP rank steps with the gradient of
its own part of the sequence, and the replicas drift apart. `train_step()` already uses `cp_dp_world_size` to
decide whether gradients need syncing, and `CheckpointManager` expects `model.module` whenever
`cp_dp_world_size > 1`, so saving a checkpoint in this setup also crashes with
`AttributeError: 'Llama' object has no attribute 'module'` (reproduced with `cp_size=2`, `save_frequency=2`;
it saves normally after the fix).

**Fix**

Wrap when `cp_dp_world_size > 1`.

**Validation** (CPU, gloo, 4-layer SmolLM-360M config, 20 steps, fixed data order)

| Run | Max abs. loss difference vs a single process |
| --- | ---: |
| CP=2, before | 3.6e-1 (step 1 identical, diverges from step 2) |
| CP=2, after | 9.5e-7 |
| TP=2 x PP=2 x CP=2, after | 9.5e-7 |

Communication counters confirm it: before the fix CP=2 exchanged only ring-attention KV (126 MB/step);
after the fix it also all-reduces gradients (about 1,065 MB/step for 133M parameters).

Full setup, scripts and per-step logs: https://github.com/mercurybits/picotron-parity-lab

---

## PR B — fix: average gradients over micro-batches in pipeline-parallel training

Branch: `fix/pp-loss-scale` · Files: `picotron/pipeline_parallel/pipeline_parallel.py`

**Problem**

`train_step()` divides each micro-batch loss by `grad_acc_steps` before `backward()`, so the accumulated
gradient is the mean over micro-batches. Both pipeline schedules (`train_step_pipeline_afab` and
`train_step_pipeline_1f1b`) divide only the logged loss:

```python
output_tensor = F.cross_entropy(..., reduction='mean')
logging_loss += output_tensor.item() / data_loader.grad_acc_steps
```

so the backward pass uses the unscaled loss and PP runs accumulate the *sum* of micro-batch gradients,
`grad_acc_steps` times larger than the same run without PP. The printed loss looks correct.

**Fix**

Scale the loss before backward and log it as is, in both schedules.

**Validation**

With `grad_acc_steps = 4`, the squared gradient norm of every parameter after step 1 is exactly 16x the
single-process value with PP=2 before the fix (gradients 4x too large), and identical after it. Loss parity
over 20 steps vs a single process:

| Run | Before | After |
| --- | ---: | ---: |
| PP=2 (AFAB) | 8.6e-4 | 0 (bitwise) |
| PP=2 (1F1B) | 8.6e-4 | 0 (bitwise) |
| PP=4 (1F1B) | 8.6e-4 | 0 (bitwise) |

(The "before" numbers are with the TP-init and layout-independent seeding applied, to isolate this issue.)
AdamW mostly hides a constant gradient scale, which is why the loss gap is small; SGD, gradient clipping
or any scale-sensitive setting is affected directly.

Full setup and gradient dumps: https://github.com/mercurybits/picotron-parity-lab

---

## PR C — fix: keep weight init independent of tensor-parallel size

Branch: `fix/tp-init-scale` · Files: `picotron/model.py`

**Problem**

`Attention.reset_parameters()` and `MLP.reset_parameters()` initialise `q/k/v/out/up/gate/down` through
`module.weight`. Under TP that tensor is the local shard, so for row-parallel layers (`out_proj`,
`down_proj`) the bound `sqrt(1 / tensor.size(1))` uses `in_features / tp_size`, and the init range grows by
`sqrt(tp_size)`. The TP layers' own `reset_parameters()`, which initialise the full weight and keep their
shard, is never used for these modules.

**Fix**

For non-`nn.Linear` modules (the TP layers), call the module's own `reset_parameters()`.

**Validation** (std of the initialised weight, pooled over shards, divided by the tp_size=1 value)

| Run | out_proj | down_proj | q_proj |
| --- | ---: | ---: | ---: |
| TP=2, before | 1.417 | 1.414 | 1.000 |
| TP=4, before | 1.999 | 2.000 | 1.000 |
| TP=2 / TP=4, after | 1.000 | 1.000 | 1.000 |

With the fix, TP=2 and TP=4 also produce identical loss curves (9.5e-7).

---

## PR D — fix: resume training from the next unseen batch after loading a checkpoint

Branch: `fix/resume-data-position` · Files: `train.py` (+5)

**Problem**

`load_checkpoint()` restores weights, optimizer state and the step counter, but the data loader position is
not part of the checkpoint, so a resumed run starts again from the first batch.

**Fix**

After loading, skip `step * grad_acc_steps` micro-batches. With the existing unshuffled
`DistributedSampler` and the same topology this lines up exactly.

**Validation** (train 10 steps, save, resume to step 20; compare with an uninterrupted 20-step run)

| Run | Max abs. loss difference, steps 11–20 |
| --- | ---: |
| 1 process, before | 1.73 (resumed loss is lower: it re-trains on seen data) |
| 1 process, after | 0 (bitwise) |
| DP=2 x TP=2 x PP=2, before | 1.72 |
| DP=2 x TP=2 x PP=2, after | 0 (bitwise) |

---

## PR E — fix: make the documented CPU example run on machines without CUDA

Branch: `fix/cpu-support` · Files: `picotron/model.py`, `picotron/utils.py`,
`picotron/pipeline_parallel/pp_communications.py`, `picotron/context_parallel/cp_communications.py`,
`train.py` · Fixes #36

**Problem**

The README's "CPU (expect it to be slow)" example fails on machines without CUDA:

1. `flash_attn` is imported at module level (#36).
2. `pp_communications.py` and `cp_communications.py` call `torch.cuda.synchronize()` unconditionally.
3. `get_num_params()` creates its reduction tensor on `cuda`.
4. Separately, `get_cos_sin()` reads a `DTYPE` env var that is never set, so float32 CPU runs build
   bfloat16 RoPE tables (small effect: 8e-6 loss difference over 20 steps).

**Fix**

Import flash-attn lazily and fall back to the existing PyTorch attention / `LlamaRMSNorm` path; guard
`torch.cuda.synchronize()` with `torch.cuda.is_available()`; reduce parameter counts on CPU when CUDA is
unavailable; set `DTYPE` from the training dtype.

**Validation**

The README's 3D CPU example (`--dp 2 --tp 2 --pp 2 --use_cpu`) runs on an Apple M2 Pro with a CPU-only
PyTorch 2.2.2 build; all parallel configurations in the linked lab run on CPU.
