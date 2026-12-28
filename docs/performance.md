# First optimization pass: operator microbenchmark

This is a controlled comparison of selected CPU operators, **not end-to-end language-model throughput**. It uses deterministic synthetic inputs, no pretrained checkpoints or training data.

## Measured environment

- Baseline: original repository commit [6fd0443e517aefc2f3f96de79fcc5c5d7862b4ae](https://github.com/zianyan233/mini-llama-from-scratch/tree/6fd0443e517aefc2f3f96de79fcc5c5d7862b4ae).
- Candidate: the first published upgrade [0c49b7fd4a09e5d2b249e5d7f1b7fc5fc755c5e1](https://github.com/zianyan233/mini-llama-from-scratch/tree/0c49b7fd4a09e5d2b249e5d7f1b7fc5fc755c5e1), before the subsequent CPU-kernel changes.
- Machine: Linux x86_64 cloud VM, CPU model string AMD EPYC 9V74 80-Core Processor. Each benchmark process was pinned to the same logical CPU (CPU 3); these are not measurements using all cores.
- Compiler: GCC 14.2.0 (Debian 14.2.0-19), with identical flags `-std=c++20 -O3 -DNDEBUG -fPIC` for baseline and candidate.
- Benchmark: one initial numerical comparison against an independent scalar double-precision reference, two warmups, then nine timed samples per operator per trial. Checksums and a further reference check are outside the timed interval. Run order was baseline → candidate → candidate → baseline, sequentially on the same CPU.

Reported milliseconds are the median of the **two trial medians**, not the median of a pooled set of individual samples. Speed ratio is baseline time divided by candidate time; above 1 is faster. The raw CSV files contain each trial's aggregate median, minimum, maximum, reference-error and checksum values.

## Measured results

| Operation | Shape | Baseline ms | Candidate ms | Speed ratio |
|---|---:|---:|---:|---:|
| Matrix multiply, decode-sized | 1 × 1024 × 1025 | 2.029614 | 0.289255 | 7.017× |
| Matrix multiply, batched tail | 17 × 257 × 259 | 1.000347 | 0.133796 | 7.477× |
| Matrix multiply, regular | 64 × 256 × 256 | 5.101204 | 0.744017 | 6.856× |
| RMSNorm | 32 × 4097 | 0.141924 | 0.185184 | 0.766× |
| RoPE | 32 × 128 | 0.047997 | 0.034903 | 1.375× |
| SwiGLU | 4 × 128 × 257 | 0.337399 | 0.060737 | 5.555× |
| Attention, decode | 1 × 257 × 64 | 0.036861 | 0.033195 | 1.110× |
| Attention, prefill | 31 × 31 × 64 | 0.095369 | 0.046891 | 2.034× |

For matrix multiplication the dimensions are rows × inner dimension × output columns. For attention they are query rows × key rows × head width. All the reference comparisons passed in both implementations.

The upgraded RMSNorm takes about **30.5% more elapsed time** on this workload. Its maximum absolute error relative to the double reference on the tested input decreased from 2.682209015e-6 to 5.960464478e-8. This is a measured accuracy/time trade-off for that specific workload, not a general numerical accuracy guarantee. Small operations, especially decode attention, can be affected by timing noise. These results come from a shared cloud VM and do not guarantee speedup on other machines, shapes, full model workloads or compilers.

## Raw measurement data

- [Baseline trial 1](benchmark-results/baseline-trial1.csv)
- [Baseline trial 2](benchmark-results/baseline-trial2.csv)
- [Candidate trial 1](benchmark-results/candidate-trial1.csv)
- [Candidate trial 2](benchmark-results/candidate-trial2.csv)

These are the original per-trial CSV outputs, with no prompts, private metadata, model data or filesystem paths. They contain aggregate trial statistics, not every individual timing.

The measured candidate source inputs had SHA-256:

| File | SHA-256 at measurement |
|---|---|
| `benchmarks/bench_ops.cpp` | `a4845d353531478caebde3905d39a655fcb2e29cc055013446f541b93fec215e` |
| `src/ops.cpp` | `b7f63ce8d5b21d0f1ee53ba745a54627da344f4730b35a88eefe9d70892ad618` |
| `include/ops.h` | `327e8113c31eb385c4d0e4fa7ebeea15b38727152cf6281545b62e2821b157df` |
| `include/tensor.h` | `bc8a4c3df3e2a72578934241b929c8fda85fa4e4cc8b13afba18be9aecd6a285` |

This records the measured source before a comment-only English translation pass. Review confirmed that the operator/header non-comment bytes were identical after translation in the first published upgrade `0c49b7f`. Later revisions modify operator logic; the following reproduction deliberately extracts the benchmark and both operator implementations from the exact historical commits.

## Reproduce the comparison

Run from the project root using Bash on Linux with GCC and `taskset`. Select a logical CPU available to your process (CPU 3 below). Both historical Git revisions must be accessible; only their operator sources and the first upgrade's benchmark source are needed, not historical model or training files.

```sh
set -eu
base=6fd0443e517aefc2f3f96de79fcc5c5d7862b4ae
candidate=0c49b7fd4a09e5d2b249e5d7f1b7fc5fc755c5e1
work="$(mktemp -d)"
cpu=3
mkdir -p "$work/baseline/include" "$work/baseline/src"
mkdir -p "$work/candidate/include" "$work/candidate/src"

for f in include/tensor.h include/ops.h src/ops.cpp; do
  git show "$base:$f" > "$work/baseline/$f"
  git show "$candidate:$f" > "$work/candidate/$f"
done
git show "$candidate:benchmarks/bench_ops.cpp" > "$work/bench_ops.cpp"

g++ -std=c++20 -O3 -DNDEBUG -fPIC \
  -I"$work/baseline/include" \
  "$work/baseline/src/ops.cpp" "$work/bench_ops.cpp" \
  -o "$work/baseline-bench"

g++ -std=c++20 -O3 -DNDEBUG -fPIC \
  -I"$work/candidate/include" "$work/candidate/src/ops.cpp" "$work/bench_ops.cpp" \
  -o "$work/candidate-bench"

taskset -c "$cpu" "$work/baseline-bench" 9 > "$work/baseline-trial1.csv"
taskset -c "$cpu" "$work/candidate-bench" 9 > "$work/candidate-trial1.csv"
taskset -c "$cpu" "$work/candidate-bench" 9 > "$work/candidate-trial2.csv"
taskset -c "$cpu" "$work/baseline-bench" 9 > "$work/baseline-trial2.csv"
printf 'Results: %s\n' "$work"
```

If a different compiler, flags, CPU, repetition count, source revision or workload is used, report them with any result. Do not compare best-case individual samples or present operator timings as tokens per second.
