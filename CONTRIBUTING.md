# Contributing

mini-llama-from-scratch aims to be a small, understandable CPU inference engine. Correctness, format interoperability and reproducibility come before performance claims or new model families.

## Development

- Keep the core C++20 implementation small, with minimal dependencies and clear ownership of tensors, model weights and KV-cache state.
- Specify supported checkpoint and tokenizer formats precisely. For unsupported formats, return a useful error rather than silently generating invalid output.
- Add a deterministic, tiny synthetic fixture or focused regression for behavioral changes. Compare numerical results against a clear reference with documented tolerances.
- For performance changes, retain correctness tests and report compiler, flags, CPU, settings, workload, baseline and measured result. Do not claim a speedup without a repeatable measurement.
- Explain the concrete problem and keep each change focused. Review and test AI-assisted contributions just as other contributions.

Build and test from the code checkout using the [README](README.md) and [portability and embedding guide](docs/portability.md). Changes to optimized kernels should retain portable scalar behavior, correct native architecture builds and the installed CMake consumer. The development workflow treats a failed, skipped or interrupted test as not passing. A configured CI job does not establish platform support until it runs successfully on the exact revision.

To exercise the sanitizers on a supported GCC or Clang toolchain:

```sh
cmake -S . -B build-sanitizers -DCMAKE_BUILD_TYPE=Debug \
  -DBUILD_TESTING=ON -DMINI_LLAMA_ENABLE_SANITIZERS=ON
cmake --build build-sanitizers --parallel 2
ctest --test-dir build-sanitizers --output-on-failure --no-tests=error
```

The local development sandbox previously caused LeakSanitizer to fail even for `--help` and `--version` (its ptrace-based inspection was unavailable). This revision's seven-test instrumented run passed with only leak detection disabled; that result verifies AddressSanitizer/UndefinedBehaviorSanitizer execution in that environment, not leak checking. In an ordinary supported environment, keep leak detection enabled and treat any sanitizer failure as a failed test.

Run the optional operator microbenchmark using the README's command. Keep performance measurements separate from functional test results.

## Test data and licensing

The test suite must not require pretrained models, proprietary adapters, personal chats, training corpora, credentials, or large downloads. Generate small, synthetic test inputs with known expected results.

Do not publish prompt text, private model outputs, checkpoint contents or personal artifacts in issue reports. Describe any format error using a synthetic, shareable reproducer.

New original inference-engine code, tooling and documentation contributions are covered by the [MIT License](LICENSE), within the scope described in the [README](README.md). No new rights are granted to the unchanged legacy `scripts/` and `weights/` trees. Preserve third-party copyright and license notices, and do not include or relicense external models, datasets or code without the appropriate permissions. The historical adapter/training experiment is not part of the supported inference engine or test suite.

## Review

Include the exact build/test commands and actual results, including platform and compiler version. Separate observed behavior from planned support. A change that passes one platform or fixture does not establish universal compatibility.
