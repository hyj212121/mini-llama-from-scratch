# Second optimization pass: direct KV-cache attention

This pass retains the original portable single-query matrix multiplication loop and removes temporary copies of cached key/value history during attention. GQA keys are rotated once per new key/value head, query heads read the corresponding strided cache slice, and score/value scratch buffers are reused across heads. Public tensor/model APIs and the supported legacy checkpoint layouts are unchanged.

A four-row single-query accumulation experiment was evaluated but was not retained: the full-model timings did not demonstrate a reliable benefit. The neutral GEMV benchmark and edge/remainder tests remain available for future work. The results below compare the retained cache-only implementation, not a discarded experimental variant.

## Measured environment

- Baseline: the first published upgrade [0c49b7fd4a09e5d2b249e5d7f1b7fc5fc755c5e1](https://github.com/zianyan233/mini-llama-from-scratch/tree/0c49b7fd4a09e5d2b249e5d7f1b7fc5fc755c5e1).
- Candidate: the retained cache-only optimization, with the original row-major single-query matrix multiplication path restored.
- Machine: Linux x86_64 shared cloud VM, AMD EPYC 9V74 CPU model, pinned to logical CPU 3. Compiler: GCC 14.2.0 (Debian 14.2.0-19). Identical compile flags `-std=c++20 -O3 -DNDEBUG -fPIC`; allocation instrumentation was enabled only in the separate allocation binaries.
- The measured candidate's `src/model.cpp`, `src/ops.cpp`, and `src/ops_detail.h` SHA-256 were respectively `f2abf4c994f46ec863ab061584f201f4eae2903d05084b69fa76ae4289ed97e3`, `d10701a8fd8f52333c6e65d70f4c1b89e62cd243a18b3c76404d74a8f8612d21`, and `c4e7077183e8c0ab1ed2c504ba77cf0ebfcd4015afc3d2892f776c0eab61232e`. The benchmark harness SHA-256 was `2272a862c78572473760c84622e435da2318eb907bfd90c8bb013377c2157e4d`.

## In-memory forward benchmark

The deterministic [bench_decode.cpp](../benchmarks/bench_decode.cpp) runs nonzero synthetic FP32 models via the actual model forward path. It builds an independent double-precision reference, checks every decode logit's numerical error before timing, performs two warmups, and checks the final logits after each timed run. Prefilling the synthetic prefix and constructing the model are outside the decode timer. The benchmark also has a separately instrumented allocation-count mode: it counts allocation requests and total requested bytes during the timed decode *region*, not peak resident memory, and the allocation-instrumented binaries are not used for speed measurements.

The timing trials were interleaved baseline → candidate → candidate → baseline, with eleven timed repetitions per case and trial. The table gives both trial medians in milliseconds, then the speed ratio of their aggregated medians (baseline time / candidate time). All records passed the independent reference tolerance checks, and the reported whole-sequence weighted checksums match across both binaries. The reported checksums are not a claim of bit-for-bit equivalence of all floating-point logits across platforms.

| Profile (D/H, layers, Q/KV heads, vocab) | Prefix/decode | Baseline trial medians (ms) | Candidate trial medians (ms) | Speed ratio |
|---|---:|---:|---:|---:|
| Tiny GQA (32/64, 2, 4/2, 257) | 16/32 | 0.749360, 0.874148 | 1.200180, 1.076923 | 0.713× |
| Moderate GQA, short (288/768, 2, 6/2, 2048) | 32/16 | 26.709388, 28.049620 | 29.091545, 20.946660 | 1.094× |
| Moderate GQA, long (288/768, 2, 6/2, 2048) | 192/16 | 26.484835, 27.769171 | 23.638764, 22.930461 | 1.165× |
| Moderate MHA, untied (288/768, 2, 6/6, 2048) | 64/16 | 34.993339, 25.238706 | 27.297882, 21.162485 | 1.243× |

Tiny GQA took approximately **40.3% more time** by this aggregation, even though allocation requests decreased. Moderate profiles had lower aggregated times but individual trial medians vary on the shared host; this is deliberately not presented as a guaranteed full-model speedup.

The separate allocation-instrumented run used five decode repetitions per case. Counts and total requested bytes were stable across its repetitions in both binaries.

| Profile | Allocation calls: baseline → candidate | Reduction | Requested bytes: baseline → candidate | Reduction |
|---|---:|---:|---:|---:|
| Tiny GQA | 1504 → 992 | 34.04% | 345216 → 149888 | 56.58% |
| Moderate GQA, short | 880 → 496 | 43.64% | 1225472 → 614528 | 49.85% |
| Moderate GQA, long | 880 → 496 | 43.64% | 3437312 → 655488 | 80.93% |
| Moderate MHA, untied | 880 → 496 | 43.64% | 1716992 → 671872 | 60.87% |

Requested bytes are the sum of instrumented allocation sizes during the decode region. They are not the retained KV cache size, model file size, allocator metadata, current or peak RSS, or process-wide memory use.

## End-to-end CLI benchmark

[bench_cli.py](../benchmarks/bench_cli.py) generates one exact synthetic FP32 checkpoint/tokenizer and one deterministic prompt, and runs two trusted local executable files on those same inputs. It requires byte-identical generated continuations across all baseline/candidate warmup and measured runs, validates the return code and token counts, and emits no speed summary if a run fails or output differs.

Each mode has one warmup per binary and interleaved measured baseline/candidate runs. It separately reports prefill, generation and wall-time medians. Generation includes sampling and writing bytes (first generated token uses the prefilling logits); wall includes model/tokenizer load, startup, and child wait. Peak RSS is a per-child operating-system measurement when available, not the allocation count.

All 60 process invocations completed and produced identical continuation bytes within each of the five profiles/modes (50 measured runs, 10 warmups). The synthetic FP32 model has dimension 256, hidden dimension 512, two layers, eight query heads, a 512-token context, vocabulary 259 and tied output weights. GQA uses two KV heads, MQA one and MHA eight. All runs used the same pinned logical CPU and one-thread environment settings; exact binary and checkpoint hashes, token counts, raw timings and output-byte hashes are recorded in the original JSON reports.

| Profile / temperature (prompt → output tokens) | Prefill ms, base → candidate | Generation ms, base → candidate | Gen. tokens/s, base → candidate | Process wall ms, base → candidate |
|---|---:|---:|---:|---:|
| Long GQA / 0 (192 → 96) | 205.002 → 101.944 | 147.252 → 78.751 | 651.94 → 1219.03 | 366.864 → 181.644 |
| Long GQA / 0.8 (192 → 96) | 110.413 → 105.385 | 84.800 → 109.569 | 1132.08 → 876.16 | 220.342 → 232.864 |
| Short GQA / 0 (32 → 32) | 29.472 → 27.530 | 30.191 → 21.059 | 1059.92 → 1519.54 | 89.537 → 86.084 |
| Long MQA / 0 (192 → 96) | 156.228 → 92.379 | 88.591 → 62.922 | 1083.63 → 1525.70 | 272.754 → 203.244 |
| Long MHA / 0 (192 → 96) | 127.986 → 135.552 | 101.980 → 76.984 | 941.36 → 1247.01 | 264.621 → 234.881 |

Generation ratios for these five rows are 1.870×, 0.774×, 1.434×, 1.408× and 1.325× respectively. The long GQA seeded run was slower even though the greedy run was faster. In fact, even the baseline's identical long GQA prompt had substantially different prefill medians (205 ms vs 110 ms) between those two modes. This is strong evidence of host/timing variability; the results must not be aggregated into a general end-to-end speedup claim.

The observed per-child peak RSS medians were unchanged between binaries in all profiles (about 16.4–16.6 MiB), and include process startup and OS high-water behavior. No live engine RAM reduction is inferred from RSS. The measured CLI binaries were 125,520 and 126,720 bytes respectively. Their SHA-256 are `86e36b5029aa0fce2b7234bf788fd813b00d53141f4a3094a4d6c397d6bd6820` (baseline) and `6da38dce7240dee2c89382812b8844f2196c09d5c9c9d71eaccebcae0e02b85a` (candidate). The CLI harness SHA-256 is `5701024709d8f144bddfc9ad01062e93224250102bef72faf9c402da34997d1e`.

These are synthetic workloads with deliberately small model dimensions. They are evidence about the measured binaries and cases only, not pretrained model quality, a comparison against another inference engine, a general throughput guarantee, or performance evidence for every operating system/CPU architecture.

## Reproduce

Run from a source checkout on Linux with GCC and `taskset`, selecting an allowed logical CPU (3 in the measured runs). Extract only baseline engine source, not historical weight or training data. Both variants use the exact same current benchmark harness.

```sh
set -eu
base=0c49b7fd4a09e5d2b249e5d7f1b7fc5fc755c5e1
work="$(mktemp -d)"
cpu=3
mkdir "$work/base"
git archive "$base" main.cpp include src | tar -x -C "$work/base"

build_pair() {
  source_root="$1"
  label="$2"
  g++ -std=c++20 -O3 -DNDEBUG -fPIC -I"$source_root/include" \
    benchmarks/bench_decode.cpp "$source_root/src/model.cpp" "$source_root/src/ops.cpp" \
    -o "$work/decode-$label"
  g++ -std=c++20 -O3 -DNDEBUG -fPIC -DMINI_LLAMA_BENCH_COUNT_ALLOCATIONS \
    -I"$source_root/include" benchmarks/bench_decode.cpp \
    "$source_root/src/model.cpp" "$source_root/src/ops.cpp" -o "$work/alloc-$label"
  g++ -std=c++20 -O3 -DNDEBUG -fPIC -I"$source_root/include" \
    "$source_root/main.cpp" "$source_root/src/model.cpp" "$source_root/src/ops.cpp" \
    "$source_root/src/loader.cpp" "$source_root/src/tokenizer.cpp" -o "$work/cli-$label"
}
build_pair "$work/base" baseline
build_pair "$PWD" candidate

taskset -c "$cpu" "$work/decode-baseline" 11 > "$work/decode-baseline-trial1.csv"
taskset -c "$cpu" "$work/decode-candidate" 11 > "$work/decode-candidate-trial1.csv"
taskset -c "$cpu" "$work/decode-candidate" 11 > "$work/decode-candidate-trial2.csv"
taskset -c "$cpu" "$work/decode-baseline" 11 > "$work/decode-baseline-trial2.csv"
taskset -c "$cpu" "$work/alloc-baseline" 5 > "$work/alloc-baseline.csv"
taskset -c "$cpu" "$work/alloc-candidate" 5 > "$work/alloc-candidate.csv"

python3 -B benchmarks/bench_cli.py \
  --baseline-exe "$work/cli-baseline" --candidate-exe "$work/cli-candidate" \
  --cpu "$cpu" --kv-heads 2 --prompt-tokens 192 --decode-tokens 96 \
  --repetitions 5 --mode both -o "$work/cli-gqa-long.json"
python3 -B benchmarks/bench_cli.py \
  --baseline-exe "$work/cli-baseline" --candidate-exe "$work/cli-candidate" \
  --cpu "$cpu" --kv-heads 2 --prompt-tokens 32 --decode-tokens 32 \
  --repetitions 5 --mode greedy -o "$work/cli-gqa-short.json"
python3 -B benchmarks/bench_cli.py \
  --baseline-exe "$work/cli-baseline" --candidate-exe "$work/cli-candidate" \
  --cpu "$cpu" --kv-heads 1 --prompt-tokens 192 --decode-tokens 96 \
  --repetitions 5 --mode greedy -o "$work/cli-mqa-long.json"
python3 -B benchmarks/bench_cli.py \
  --baseline-exe "$work/cli-baseline" --candidate-exe "$work/cli-candidate" \
  --cpu "$cpu" --kv-heads 8 --prompt-tokens 192 --decode-tokens 96 \
  --repetitions 5 --mode greedy -o "$work/cli-mha-long.json"
printf 'Reports: %s\n' "$work"
```

The CLI benchmark uses deterministic synthetic FP32 weights and the same prompt for each corresponding baseline/candidate profile, with seed 1947; the script verifies the actual prefill/generated token counts and continuation bytes. Greedy and seeded temperature modes are kept separate. On an OS without supported affinity controls, omit `--cpu` and report that the run was not pinned. Do not silently substitute a memory estimate when peak RSS is unavailable.

Raw outputs and exact source/command identity: [direct forward baseline trial 1](benchmark-results/phase2-decode-baseline-trial1.csv),
[baseline trial 2](benchmark-results/phase2-decode-baseline-trial2.csv),
[candidate trial 1](benchmark-results/phase2-decode-candidate-trial1.csv),
[candidate trial 2](benchmark-results/phase2-decode-candidate-trial2.csv),
[baseline allocations](benchmark-results/phase2-alloc-baseline.csv),
[candidate allocations](benchmark-results/phase2-alloc-candidate.csv);
[long GQA CLI](benchmark-results/phase2-cli-gqa-long.json),
[short GQA CLI](benchmark-results/phase2-cli-gqa-short.json),
[long MQA CLI](benchmark-results/phase2-cli-mqa-long.json), and
[long MHA CLI](benchmark-results/phase2-cli-mha-long.json).
These are unmodified original CSV and JSON outputs for the retained implementation and baseline only, using generated synthetic data without personal inputs or model files.
