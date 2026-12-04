# picotron-parity-lab: parity and resume checks for distributed training

English ｜ [中文](README.zh.md)

[picotron](https://github.com/huggingface/picotron) is Hugging Face's educational Llama pre-training framework with 4D parallelism: data (DP), tensor (TP), pipeline (PP) and context (CP) parallelism.

This project runs controlled experiments on a Mac (Apple M2 Pro, CPU, gloo backend) to answer two questions:

1. **Does training with a different parallel layout give the same result as a single process?**
2. **Does resuming from a checkpoint give the same result as an uninterrupted run?**

Both answers should be "yes, up to floating-point rounding". On picotron's current code ([`59714b1`](https://github.com/huggingface/picotron/commit/59714b1)) they are not, for TP, PP, CP or resume. I traced the gaps to six causes and fixed them. With the fixes every configuration matches the single-process run to within 10⁻⁶, and PP and resume match bit for bit.

## Summary

| # | Problem | Evidence | Effect | Patch |
| --- | --- | --- | --- | --- |
| 1 | The documented CPU example fails on machines without CUDA | flash-attn is imported unconditionally (known: [issue #36](https://github.com/huggingface/picotron/issues/36)); pipeline and context-parallel communication call `torch.cuda.synchronize()` unconditionally | Cannot run on a Mac or CPU-only machine | `0001` |
| 2 | **Resuming from a checkpoint restarts the data from the first batch** | Step 11 loss after resuming 6.08 vs 6.87 continuous; step 20 4.89 vs 6.62 | Re-trains on seen data; the loss looks better than it is | `0004` |
| 3 | **TP init scale grows with tp_size** | out_proj / down_proj init std is **1.414×** the single-process value at TP=2 and **2.000×** at TP=4 | The initial model depends on the parallel layout | `0005` |
| 4 | **No gradient sync across CP ranks when dp_size == 1** | Loss up to 0.36 away from single process; no gradient all-reduce in the communication counters | Each CP rank steps with the gradient of its half of the sequence; replicas diverge | `0006` |
| 5 | **PP gradients are N× too large** (N = gradient-accumulation steps) | Every parameter's squared gradient norm is exactly 16× the single-process value (N = 4) | AdamW mostly hides it; SGD, gradient clipping and other scale-sensitive settings do not | `0008` |
| 6 | RoPE tables are bfloat16 in CPU float32 runs | Loss difference 8×10⁻⁶ | Negligible | part of `0001` |

As of 2026-12-03 I found no issue or PR reporting problems 2–5. Related but different: [#32](https://github.com/huggingface/picotron/issues/32) asks why parameters are re-initialised after loading weights, and [#5](https://github.com/huggingface/picotron/pull/5) is the merged PR that added gradient accumulation to PP, where problem 5 most likely came in.

## Setup

- **Model**: SmolLM-360M architecture truncated to 4 layers, 133M parameters, randomly initialised by picotron.
- **Data**: TinyStories, sequence length 128, 4 samples per optimizer step, read in order (no shuffling).
- **Training**: AdamW, learning rate 3e-4, 20 steps, float32, seed 42.
- **Machine**: Apple M2 Pro (10 cores, 16 GB), PyTorch 2.2.2, gloo, one thread per process.
- **Alignment**: every configuration processes the same 4 samples in each step, e.g. single process = micro-batch 1 × 4 accumulation steps, DP=2 = micro-batch 1 × 2 accumulation steps per rank.

**Metric**: absolute difference between each step's loss (full float32) and the single-process baseline; the table reports the maximum over 20 steps.

**Scale of a "real" difference** (controls):

| Control | Max loss difference over 20 steps | Meaning |
| --- | ---: | --- |
| Same config, second run | 0 | Runs are fully reproducible |
| 4 samples in one micro-batch instead of four | 9.5×10⁻⁷ | Rounding from a different summation order |
| Learning rate +1% | 2.1×10⁻² | A small but genuine change to training |

Differences around 10⁻⁶ are rounding; differences of 10⁻² or more mean training actually differs.

## E1: parallel parity

### Upstream code

| Config | Processes | Max loss diff (20 steps) | Diff at step 20 |
| --- | ---: | ---: | ---: |
| DP=2 | 2 | 9.5×10⁻⁷ | 0 |
| DP=4 | 4 | 9.5×10⁻⁷ | 0 |
| TP=2 | 2 | **2.6×10⁻¹** | 1.5×10⁻² |
| TP=4 | 4 | **3.1×10⁻¹** | 7.1×10⁻² |
| PP=2 (AFAB) | 2 | **7.6×10⁻²** | 1.3×10⁻² |
| PP=2 (1F1B) | 2 | **7.6×10⁻²** | 1.3×10⁻² |
| PP=4 (1F1B) | 4 | **7.5×10⁻²** | 7.1×10⁻² |
| CP=2 | 2 | **3.6×10⁻¹** | 2.7×10⁻¹ |
| DP=2 × TP=2 × PP=2 | 8 | **2.3×10⁻¹** | 3.3×10⁻² |
| TP=2 × PP=2 × CP=2 | 8 | **3.7×10⁻¹** | 2.3×10⁻¹ |

Only DP is equivalent. TP, PP and CP differ by several times more than the learning-rate +1% control.

![Loss difference from single process, upstream code](results/e1_loss_diff_up.svg)

### Tracing the causes

- **TP and PP already differ at step 1**, before any update, so the cause is initialisation.
  - picotron calls `reset_parameters()` after loading weights. Attention and MLP initialise `module.weight` directly, which under TP is only the local shard.
  - Row-parallel layers (out_proj, down_proj) compute the init bound from the shard's `in_features`, so the range grows by √tp_size (measured below).
  - Under PP each stage initialises only its own layers, so random numbers are drawn in a different order. Same distribution, different values; not a bug.
- **CP matches at step 1 and diverges from step 2**, so the cause is in the gradients.
  - `train.py` wraps the model in `DataParallelBucket` only when `dp_size > 1`, although gradients must be averaged over both DP and CP ranks.
  - The communication counters confirm it: upstream CP=2 sends only 126 MB per step (ring attention), with no gradient all-reduce. With the fix it adds about 1,065 MB of gradient sync.
- **After fixing those, PP still differed by 8.6×10⁻⁴**: identical for AFAB, 1F1B and PP=4, starting at step 2.
  - Comparing step-1 gradients parameter by parameter showed **every squared gradient norm exactly 16×** the single-process value: gradients 4× too large, equal to the accumulation steps.
  - Cause: the non-PP path divides the loss by the accumulation steps before `backward()`; both PP schedules divide only the **logged** loss.
  - The loss difference is small only because AdamW normalises by gradient magnitude; what remains is the effect of eps.

### TP init scale (measured)

| Run | out_proj std / single process | down_proj std / single process | q_proj std / single process |
| --- | ---: | ---: | ---: |
| TP=2, upstream | 1.417 | 1.414 | 1.000 |
| TP=4, upstream | 1.999 | 2.000 | 1.000 |
| TP=2, fixed | 1.000 | 1.000 | 1.000 |
| TP=4, fixed | 1.000 | 1.000 | 1.000 |

√2 = 1.414 and √4 = 2.000. Column-parallel layers (q_proj) are unaffected, as expected.

### With the fixes

To test the parallel computation alone, the fixed runs also enable a lab-only switch that re-seeds the RNG per layer, so the initialisation does not depend on the layout (not proposed upstream).

| Config | Processes | Max loss diff (20 steps) |
| --- | ---: | ---: |
| DP=2 / DP=4 | 2 / 4 | 9.5×10⁻⁷ |
| TP=2 / TP=4 | 2 / 4 | 9.5×10⁻⁷ |
| PP=2 (AFAB) / PP=2 (1F1B) / PP=4 | 2 / 2 / 4 | **0** (bitwise) |
| CP=2 | 2 | 9.5×10⁻⁷ |
| DP=2 × TP=2 × PP=2 | 8 | 9.5×10⁻⁷ |
| TP=2 × PP=2 × CP=2 | 8 | 9.5×10⁻⁷ |

Every configuration is at rounding level.

With only the TP-init fix and no re-seeding, TP=2 and TP=4 agree with each other (9.5×10⁻⁷) and the std ratios are 1.000, but the values differ from TP=1 (0.17), because TP layers and plain `nn.Linear` draw random numbers in a different order. The distribution is right; only the random draws differ.

![Loss difference from single process, with fixes](results/e1_loss_diff_fx.svg)

## E2: checkpoint resume

Each scenario compares a continuous 20-step run with a run that trains 10 steps, saves, and resumes to step 20 (upstream code / fixed code).

| Scenario | Max loss diff, steps 11–20 | Step 11 loss after resume | Step 11 loss, continuous |
| --- | ---: | ---: | ---: |
| 1 process, upstream | **1.73** | 6.081 | 6.872 |
| 1 process, fixed | **0** (bitwise) | 6.872 | 6.872 |
| DP=2 × TP=2 × PP=2, upstream | **1.72** | 6.038 | 6.840 |
| DP=2 × TP=2 × PP=2, fixed | **0** (bitwise) | 6.842 | 6.842 |

With upstream code the resumed loss is *lower*: 4.89 at step 20 vs 6.62 continuous. `load_checkpoint` restores weights, optimizer state and the step counter, but the data loader position is not in the checkpoint, so training restarts from the first batch and repeats the first 10 steps' data. **The better loss is memorisation of data already seen.**

The fix skips `step × grad_acc_steps` micro-batches after loading. With an unshuffled sampler and the same topology this lines up exactly; single process and 3D parallel both match bit for bit.

## Appendix: communication volume

Bytes per step summed over all ranks, counted by wrapping the `torch.distributed` calls picotron uses.

| Config | Per step | Main component |
| --- | ---: | --- |
| DP=2 | 1,065 MB | Gradient all-reduce: 532 MB per rank = 133M parameters × 4 bytes |
| DP=4 | 2,129 MB | Same, linear in the number of ranks |
| TP=2 | 319 MB | Activation all-reduce per layer, forward and backward; 250 calls per step |
| TP=4 | 639 MB | 500 calls |
| PP=2 / PP=4 | 7.9 / 23.6 MB | Only activations between stages; the smallest |
| CP=2 (fixed) | 1,191 MB | Gradient sync 1,065 MB + ring-attention KV exchange 126 MB |

These are volumes only. CPU timings do not transfer to GPU clusters: all processes share one 10-core machine, and gloo is not NCCL.

## Limitations

- Small scale: 4 layers, 133M parameters, 20 steps, sequence length 128, one seed, single CPU machine, float32. The conclusions are about code correctness, not performance or convergence.
- Parity is measured mainly with per-step loss; the PP issue was additionally confirmed with per-parameter gradients at step 1. Final weights were not compared parameter by parameter.
- Layout-independent initialisation is a lab-only switch to remove RNG-order effects, not a proposed upstream change.
- The resume fix assumes an unshuffled sampler and the same parallel topology before and after resuming, as picotron's checkpoints already do.
- Not tested on GPU, bfloat16 or the flash-attn path. Problems 2–5 sit in device-independent code and should apply there too, but this was not measured.

## Reproduce

```bash
./setup.sh                        # clone picotron 59714b1 and apply patches/ in order
# Needs Python 3.10 and torch 2.2, cached HuggingFaceTB/SmolLM-360M-Instruct and roneneldan/TinyStories,
# and hf_model_safetensors linked into both picotron checkouts (see the message at the end of setup.sh)
bash lab/e1_parity.sh up          # upstream behaviour
bash lab/e1_parity.sh fx          # all fixes + layout-independent init
bash lab/e1_parity.sh tpfix       # TP-init fix only
bash lab/e2_resume.sh             # checkpoint resume
python3 lab/analyze.py e1 up && python3 lab/analyze.py e1 fx && python3 lab/analyze.py init && python3 lab/analyze.py e2
```

All experiments take about an hour on an M2 Pro. Each run's config, per-step loss, communication counters and init snapshot are in `results/runs/<name>/`.

## Patches

| File | Content | Purpose |
| --- | --- | --- |
| `0001` | CPU support: optional flash-attn, guarded CUDA sync, CPU parameter counting, RoPE precision follows the training dtype | Fix, upstream PR #[#44](https://github.com/huggingface/picotron/pull/44) |
| `0002` | Lab: per-step loss and communication counters | Lab only |
| `0003` | Lab: init snapshot and layout-independent init switch | Lab only |
| `0004` | Resume from the next unseen batch | Fix, upstream PR #[#48](https://github.com/huggingface/picotron/pull/48) |
| `0005` | TP init scale independent of tp_size | Fix, upstream PR #[#47](https://github.com/huggingface/picotron/pull/47) |
| `0006` | Sync gradients when cp > 1 and dp == 1 | Fix, upstream PR #[#45](https://github.com/huggingface/picotron/pull/45) |
| `0007` | Lab: per-parameter gradients at step 1 | Lab only |
| `0008` | Average PP gradients over micro-batches | Fix, upstream PR #[#46](https://github.com/huggingface/picotron/pull/46) |

The patches are based on picotron (Apache-2.0).
