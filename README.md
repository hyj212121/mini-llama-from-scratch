# mini-llama-from-scratch

A lightweight C++20 CPU inference engine for legacy LLaMA-style FP32 checkpoints. It implements decoder-only Transformer inference, grouped-query attention, KV caching and binary BPE tokenization without a third-party inference runtime. Its focus is readable, testable systems code, not broad model compatibility.

## Build

Requirements: a C++20 compiler, CMake 3.20 or newer, and Python 3.10 or newer for the synthetic fixture generator and CLI tests. Set `-DBUILD_TESTING=OFF` for a runtime-only build. The inference runtime itself does not require Python.

A code-only checkout is sufficient. Avoid downloading any historical model assets:

```sh
GIT_LFS_SKIP_SMUDGE=1 git clone --filter=blob:none --sparse \
  https://github.com/zianyan233/mini-llama-from-scratch.git
cd mini-llama-from-scratch
GIT_LFS_SKIP_SMUDGE=1 git sparse-checkout set include src tests docs cmake benchmarks
```

From the project root:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build build --parallel 2
ctest --test-dir build --output-on-failure --no-tests=error
```

The commands above use a single-configuration generator, as commonly used on Linux. With a multi-configuration generator, specify `--config Release` when building and `-C Release` when running CTest, and use the generated executable's actual path. Local Release validation on Linux x86_64 with GCC 14.2.0, CMake 3.31.10 and Python 3.12.16 passed all six CTest targets (operators, inference, checkpoint/tokenizer, CLI help, version and generation smoke). The installed CLI smoke test and an installed-library `find_package(mini_llama CONFIG REQUIRED)` consumer also passed. The Debug AddressSanitizer/UndefinedBehaviorSanitizer suite passed all six with leak detection disabled because the local sandbox prevents LeakSanitizer operation; leak checking is not verified. Windows execution and public CI results have not yet been verified; the included CI workflow is configured for Debug and Release builds on Linux.

To install the CLI and static library to a local prefix:

```sh
prefix="$(mktemp -d)"
cmake --install build --prefix "$prefix"
"$prefix/bin/mini_llama" --version
```

## Run a tiny synthetic model

No trained model or personal dataset is needed. Generate two deterministic fixtures:

```sh
work="$(mktemp -d)"
python3 tests/toy_fixture.py "$work/tied"
python3 tests/toy_fixture.py "$work/untied" --untied

./build/mini_llama \
  --model "$work/tied/toy-model.bin" \
  --tokenizer "$work/tied/toy-tokenizer.bin" \
  --prompt A --no-bos --no-eos --max-tokens 3
printf '\n'

./build/mini_llama \
  --model "$work/untied/toy-model.bin" \
  --tokenizer "$work/untied/toy-tokenizer.bin" \
  --prompt A --no-bos --no-eos --max-tokens 3
printf '\n'
```

Expected generated text on stdout: `AAA` and `BBB` respectively. These toy fixtures have known output by construction and are **not useful language models**. Both expectations were exercised by the local Linux CLI regression test. Diagnostics/statistics are written to stderr. The CLI does not echo the supplied prompt as generated text.

Run the actual CLI regression suite on the built executable:

```sh
python3 tests/test_cli_smoke.py --exe "$(pwd)/build/mini_llama"
```

## Scope

- IEEE-754 float32 CPU inference using the C++ standard library, with no third-party inference runtime.
- Legacy llama2.c-style v0 checkpoint loading, including standard multi-head and grouped-query attention, tied and untied output weights, and the matching legacy binary BPE tokenizer.
- Portable blocked matrix multiplication, tiled transpose, RMSNorm, interleaved RoPE, SiLU/SwiGLU, and absolute-position causal attention. The attention implementation retains one row of scores rather than a full query-by-key score matrix. These are implementation details, not a claim of measured end-to-end speed.
- Autoregressive generation with a KV cache, greedy decoding and optional seeded temperature sampling.

Only the specific legacy FP32 layouts described in [Checkpoint and tokenizer formats](docs/checkpoint-format.md) are supported. There is no GGUF, safetensors, modern quantized checkpoint, LoRA, GPU, model-training or general SentencePiece/chat-template support. The bundled tests use tiny synthetic data; they do not establish compatibility with every external pretrained model.

## Use your own compatible checkpoint

Supply an appropriately licensed legacy/v0 FP32 checkpoint and matching tokenizer explicitly:

```sh
./build/mini_llama \
  --model /path/to/model.bin \
  --tokenizer /path/to/tokenizer.bin \
  --prompt "Once upon a time" --max-tokens 64
```

Use `--help` and `--version` without loading a model. The main controls are:

| Option | Default / purpose |
|---|---|
| `--model`, `--tokenizer` | Legacy local files (defaults `stories15M.bin`, `tokenizer.bin`); no automatic download |
| `--prompt`, `--max-tokens` | Input text; up to 80 new tokens by default, bounded by the model context |
| `--temperature`, `--seed` | Temperature 0 is greedy; positive temperature samples using the unsigned seed (default 0) |
| `--bos-id`, `--no-bos` | Prepend token 1 by default; change or disable it |
| `--eos-id`, `--no-eos` | Stop on token 2 by default; change or disable that stopping rule |
| `--dummy-prefix` | Opt-in legacy dummy space prefix (requires a matching tokenizer space piece) |
| `--max-model-bytes` | Estimated model allocation budget, default 1 GiB |

The same executable, inputs and seed can reproduce sampling; byte-identical output across compilers or platforms is not guaranteed. Invalid command-line options return exit 2; loading or runtime errors return exit 1. A runtime error after generation starts may have emitted partial text.

The CLI reports prefill/generated token counts, stop reason, prefill time, generation time and generated tokens per second to stderr. Generation timing includes output handling; it is not a controlled throughput benchmark. The model loader rejects invalid dimensions, nonfinite weights, inconsistent file lengths and models exceeding its estimated allocation budget. It is not a model authenticity check or a process-wide memory sandbox. Failed CLI operations return a nonzero status; output may contain raw byte-token data and should be captured appropriately.

## Performance

The implementation favors contiguous row access and portable blocking rather than hard-coded ISA tuning. On one pinned logical CPU of an AMD EPYC 9V74 Linux x86_64 cloud VM, the upgraded operators were compared with the original implementation at `6fd0443e`, using identical GCC 14.2.0 `-std=c++20 -O3 -DNDEBUG -fPIC` flags. Representative measured median times (ms; two trials, nine timed samples each):

| Operator / shape | Original ms | Upgraded ms | Speed ratio |
|---|---:|---:|---:|
| Decode-sized GEMM, 1 × 1024 × 1025 | 2.030 | 0.289 | 7.02× |
| GEMM, 64 × 256 × 256 | 5.101 | 0.744 | 6.86× |
| Prefill attention, 31 × 31 × 64 | 0.095 | 0.047 | 2.03× |
| RMSNorm, 32 × 4097 | 0.142 | 0.185 | 0.77× |

RMSNorm was about 30.5% slower on the tested shape, while its maximum absolute error against the double-precision reference decreased from `2.68e-6` to `5.96e-8`. See the [complete eight-case results, machine/compiler configuration, raw CSVs and exact baseline comparison commands](docs/performance.md), including the trade-offs and limitations. These are synthetic CPU operator measurements, **not end-to-end tokens per second** or a speedup guarantee on other hardware.

To reproduce the current operator microbenchmark:

```sh
cmake -S . -B build-bench -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_TESTING=OFF -DMINI_LLAMA_BUILD_BENCHMARKS=ON
cmake --build build-bench --target mini_llama_bench_ops --parallel 2
./build-bench/mini_llama_bench_ops 9
```

The benchmark checks numerical output against a scalar reference, performs two warmups and reports median/minimum/maximum timing across the requested nine samples. Run it on your own hardware with fixed compiler flags; use the direct, identical baseline/candidate build commands in the linked comparison for relative measurements.

## Layout

- `include/` and `src/`: tensor operations, Transformer, KV cache, checkpoint loader and tokenizer.
- `main.cpp`: command-line generation frontend; CMake also provides the `mini_llama::core` library target for C++ clients.
- `tests/`: small original synthetic model/tokenizer and regression fixtures.
- `benchmarks/`: optional CPU operator microbenchmark.
- `docs/`: supported file format and project history.

## Development and provenance

See [CONTRIBUTING](CONTRIBUTING.md). The project originated through AI pair programming; see the separate [project history](docs/history.md).

The original inference-engine code, build/test/benchmark tooling and documentation are licensed under the standard [MIT License](LICENSE) (Copyright 2026 Yuanhongde Wang): `include/`, `src/`, `main.cpp`, `CMakeLists.txt`, `cmake/`, `tests/`, `benchmarks/`, `docs/`, this README, CONTRIBUTING and the CI workflow. This license grants no new rights to unchanged historical `scripts/` or `weights/`, external models, adapters, tokenizers, datasets or third-party material. Any pre-existing applicable rights, licenses and obligations remain unchanged.
