# LTI and ACT numerical correctness candidate — revision 2

Base: `65158669f034ea706e3d5f99a7f0bb054451f7d9` from
`https://github.com/ryansctt1994-sudo/OpenMythos`, inspected October 24, 2026.
The changes below are local engineering corrections, not training or model-quality
results. The earlier Weaver reconciled vendor candidates are separate sources.

## Contracts

`LTIInjection.get_A()` returns a diagonal strictly between zero and one for
finite learned parameters in float16, bfloat16, float32 and float64. The nested
exponentials use at least float32; the result is bounded after conversion to the
parameter dtype. The upper bound is the immediate predecessor of one, computed
with `torch.nextafter` on the parameter device. This avoids an extra decay step
in whole-model fp16/bf16 inference. The lower bound remains the dtype's smallest
positive normal value. This prevents both rounding to one and underflow to zero, and
avoids float16 intermediate overflow and non-finite backward derivatives.
Saturation has zero gradients outside the interior. NaN parameters are outside
this contract. Bounding this diagonal does not prove full nonlinear recurrent
stability, convergence, or robustness to arbitrary training updates.

ACT weights sum to one for every token with finite halting probabilities, a
positive integer loop budget and `0 < act_threshold <= 1`. The threshold is
validated on every forward call, including after a mutable configuration edit.
Zero, negative, greater-than-one, NaN and infinite thresholds raise `ValueError`
before recurrent work. A token receives its remaining mass on either its
threshold-crossing step or the last budgeted step, then contributes zero on later
steps. Zero halting probabilities therefore return the final state instead of a
zero or partially scaled output. With halting probability .1 and states 1, 2, 3,
the expected output is `.1*1 + .1*2 + .8*3 = 2.7`, not `.6`.

`None` uses the configured budget; zero, negative, boolean and noninteger budgets
are rejected. Previously zero silently selected the default. Cache-enabled calls
continue populating every requested recurrent cache key even after every token
has halted. ACT controls contributions to the weighted output; this change does
not introduce per-token sparse execution or establish compute savings.

## CPU verification

The focused tests use controlled states to check probability conservation,
threshold and budget halting, mixed token histories, cache continuation and
backward gradients. Actual tiny GQA and MLA models also run finite forward and
backward passes. LTI checks cover nominal discretization, extreme parameters,
four floating dtypes, and finite gradients. No large model or text dataset is
used.

| Scope | Untouched base | Candidate |
|---|---|---|
| Original 35 regression cases (frozen revision 1) | 12 passed, 23 failed | 35 passed, 0 skipped |
| 67 pre-existing tensor cases | 53 passed, 14 failed | 54 passed, 13 failed |

Revision 2 adds 15 focused cases. With all 50 cases run against the frozen
revision-1 model code, 39 pass and 11 fail. The revised model passes all 50 with
zero skips. These cover the tight ceiling in fp16/bf16/fp32, CPU bf16 autocast
with fp32 parameters, invalid thresholds, mutable-config revalidation and valid
threshold boundaries. Float64 does not round to one under the existing log-space
floor of -20; its original interval, nominal-discretization and gradient tests
remain in the suite. An initial test incorrectly assumed float64 would saturate
as well; that test attempt and its correction are preserved in the evidence.

The ceiling changes the fp32 saturation boundary too. The autocast test checks
dtype and finite-gradient behavior; it does not establish bitwise-equivalent
training or unchanged learning dynamics.

The previously failing large-gradient LTI invariant now passes. The same other
13 cases fail before and after: attention/block fixtures pass a full 32-position
RoPE frequency table for shorter token sequences. These are retained failures;
the repository-wide suite is not green. The tiny actual-model tests use the
model's normal frequency slicing and pass. Network-backed tokenizer tests and GPU
kernels were not run. Raw logs, environment metadata, failure comparisons and
source hashes accompany the deliverable evidence package.

Run offline in a Python environment with PyTorch 2.11.0+cpu, pytest and
transformers installed (the package currently imports transformers eagerly):

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  python -m pytest tests/test_recurrent_numerics.py -q

OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  python -m pytest tests/test_main.py tests/test_recurrent_numerics.py -q
```

For the failing baseline, check out the exact base revision separately, copy only
the new test file into its tests directory, and run the same commands.

## Experiment implications

Unexhausted ACT mass previously changed output scale with depth; the correction
removes that aggregation confound. It does not show that more inference loops
improve quality. LoRA's existing out-of-range index reuse remains unchanged.
Checkpoints can retain the same shapes but produce different outputs under the
corrected aggregation, so historical training/evaluation results do not transfer.

A matched-compute training experiment still needs a frozen text-data slice,
three seeds, explicit measured/estimated FLOPs, a non-looped baseline, and GPU
receipts. Halting-vs-token-difficulty measurements and a loop-depth observatory
remain future experiments. No training run, GPU validation, independent
reproduction, production authorization or new assurance gate is established here.

## Owner-reported second environment

The owner reports reproducing the frozen revision-1 package on PyTorch 2.14.1
CPU in a fresh environment: all manifest hashes match, the original 35 cases
pass (23 fail on the untouched base), and existing-suite counts remain
54/13 versus 53/14. No new failures were reported. This is retained as an
owner-reported second-environment result; raw receipts were not supplied for
inspection and no independent assurance is inferred. The report concerns the
frozen revision 1, not the revised candidate here, which was tested locally
with PyTorch 2.11.0+cpu. The original package is unchanged.
