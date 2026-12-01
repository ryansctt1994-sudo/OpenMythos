# OpenMythos — Evidence Status

**Date:** 2026-10-06  
**Role:** experimental/theoretical model architecture  
**Production authority:** none

OpenMythos is useful as code and architecture for exploring recurrent-depth / looped-transformer ideas. Its public configuration presets and training scripts should not be read as evidence that every advertised scale has been trained, benchmarked, reproduced, or validated.

## Boundaries

- **Configuration != checkpoint.** A 1B–1T preset describes shapes/hyperparameters; it does not establish trained weights.
- **Training script != completed training run.** A script and dataset target do not establish convergence, final loss, capability, cost, or reproducibility.
- **Context/output fields != demonstrated operating envelope.** Large configured lengths require separate memory, stability, quality, and throughput evidence.
- **Implementation != proprietary reconstruction.** The project is not evidence about Anthropic's private architecture and is not affiliated with Anthropic.
- **Local execution != independent reproduction.** Independent evidence needs a frozen artifact, environment, receipt, and non-origin reproduction.

## Recommended next experiment

Freeze one small configuration, dataset slice, seed set, compute budget, and baseline. Publish training/evaluation receipts and compare recurrent-depth behavior against an equivalent-compute non-recurrent baseline. Keep failed or negative results in the record.

## Numerical correctness candidate — October 24, 2026

The LTI/ACT corrections and their CPU regression scope are documented in
[numerical correctness](docs/numerical_correctness.md). The revision-2 focused 50 cases pass,
but 13 pre-existing tensor-suite failures remain. The original 35-case package
is preserved; the owner reports reproducing that frozen revision on PyTorch
2.14.1 CPU. This does not establish revision-2 compatibility or independence. The corrections change forward
semantics; historical checkpoint evaluations are not evidence for the corrected
runtime. Matched-compute text training, inference-depth benefit, token-difficulty
halting, GPU execution and independent reproduction remain unestablished.
