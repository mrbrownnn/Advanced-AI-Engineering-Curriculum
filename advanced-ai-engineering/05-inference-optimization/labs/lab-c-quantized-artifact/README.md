# LAB C — Quantized Artifact: Memory, Quality, and Kernel Reality

**Hardware**: CPU
**Effort**: 4h

Spec: [README §06 LAB C](../../README.md#06-engineering-labs) (Lessons 5.3-5.4).

## Situation

A teammate says: "INT4 is eight times smaller than float32, so we save eight times the
memory." You will build real INT8 and INT4 artifacts, account for every byte, run them,
and find out how much of the factor of eight is left.

## PREDICT gate

Commit `report.md` sections 1-2 before you run `experiments/run_quant_matrix.py`.

## What to build

1. `starter/quantize.py`: affine quantization, group scales, INT4 packing, and the
   smoothing step of Lesson 5.4.
2. `starter/artifact.py`: build an artifact, account for its bytes, and find gaps in
   its manifest. The file format is provided.

Provided, read them: `runtime.py` executes an artifact. It has tiled kernels for a few
(bits, group) pairs and a fallback for the rest. `toy_model.py` is a synthetic
classifier with one very loud input channel.

The byte counts, peak memory, and times are real, for NumPy on your CPU. NumPy has no
fast integer matmul, so **the time ratio says nothing about a GPU kernel**. The accuracy
is real for a synthetic toy and says nothing about a language model.

## BREAK

- Quantize with float32 scales but store them as float16. How large is the damage, and
  would the accuracy test have told you?
- Use a group size the runtime does not support. What in the operator log gives it away?
- Shift the calibration set. Look at accuracy *and* logit error before you conclude anything.
- Leave one manifest field blank. Could a colleague still reproduce your artifact?

## Coverage of the spec

| §06 item | Here | Left for a real model and runtime |
|---|---|---|
| Two or more configurations, different bits and granularity | five weight-only, two W8A8 | GPTQ or AWQ artifacts |
| Payload, metadata, padding, file bytes | exact | checkpoint and device allocation |
| Peak and steady memory, conversion time | NumPy, one matrix | KV cache, activations, allocator |
| Selected kernel, supported and fallback shape | toy runtime log | profiler trace |
| Quality with uncertainty, calibration shift, outliers | synthetic classifier | your task suite and prompts |
| Small and large batch | 1 and 64 | short decode and long prefill |
| TTFT, TPOT, throughput, SLO-goodput | not covered | a loaded server |

## Run

```bash
cd 05-inference-optimization/labs/lab-c-quantized-artifact
python -m pytest tests -q
python experiments/run_quant_matrix.py     # writes results/<stamp>-quant-matrix/
```

## Submit

`report.md` with two manifests, your `starter/`, and the `results/` directories you cite.
