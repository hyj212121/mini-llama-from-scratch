# Building and embedding the CPU engine

The engine uses a C++20 static library and a small CLI. It is designed to build from source without a GPU, third-party inference runtime or pretrained weight download. The host still needs an appropriate C++20 compiler, IEEE-754 binary32 floats, eight-bit bytes and enough memory for its local model and cache.

## Portability and validation

The optimized CPU kernels retain portable C++ scalar/loop implementations and scalar remainder handling. Compilers may auto-vectorize those loops for the target, but the project does not require AVX, AVX2, AVX-512, NEON or a particular vendor CPU feature, and it does not claim runtime ISA dispatch. Avoid `-march=native`, explicit ISA flags or other machine-specific tuning when distributing a binary intended for a wider set of CPUs. Build a native binary for each operating system and architecture; a static C++ package is not a cross-platform binary distribution.

The expanded continuous integration workflow is configured for the following standard GitHub-hosted public runner targets:

| System | Target architecture | Compiler / generator | Configurations |
|---|---|---|---|
| Ubuntu 24.04 | x86-64 | GCC / Unix Makefiles | Debug, Release |
| Ubuntu 24.04 | ARM64 | GCC / Unix Makefiles | Release |
| macOS 15 (Intel) | x86-64 | AppleClang / Unix Makefiles | Release |
| macOS 15 (Apple Silicon) | ARM64 | AppleClang / Unix Makefiles | Release |
| Windows Server 2022 | x86-64 | MSVC / Visual Studio 17 2022 | Release |
| Windows 11 ARM | ARM64 | MSVC / Visual Studio 18 2026 | Release |

These rows describe **configured validation targets**, not already established support for every platform. This revision's local Linux x86-64 validation passed all seven Release CTest targets, the installed CLI regression and a separate installed CMake consumer (one test), plus all four benchmark executable smoke runs. The Debug AddressSanitizer/UndefinedBehaviorSanitizer suite passed all seven with leak detection disabled; LeakSanitizer is unverified due to the sandbox restriction. The local toolchain was GCC 14.2.0, CMake 3.31.10 and Python 3.12.16. The previous published revision `0c49b7fd4a09e5d2b249e5d7f1b7fc5fc755c5e1` passed [Linux x86-64 Debug/Release public CI](https://github.com/zianyan233/mini-llama-from-scratch/actions/runs/52286277598). The first expanded public run at `0ae895b` passed [four complete jobs](https://github.com/zianyan233/mini-llama-from-scratch/actions/runs/52293557214): Ubuntu x86-64 Debug/Release, Ubuntu ARM64 Release and Windows x86-64 Release. Both macOS jobs built the engine and passed all seven tests, but the verifier rejected a newer CTest console summary before installation checks. The Windows ARM64 image uses Visual Studio 2026, so the earlier Visual Studio 2022 generator failed to configure. The revised verifier checks the CTest JUnit results, discovers the actual matching Visual Studio installation using the installed Microsoft `vswhere` utility, and selects the Visual Studio 2026 generator on that ARM64 target; the remaining complete jobs still require successful public verification. Check [workflow runs](https://github.com/zianyan233/mini-llama-from-scratch/actions) for the exact revision and job outcomes.

The workflow uses pinned action revisions and a pinned Python interpreter for the tiny fixture tests, never downloads pretrained weights or historical training data, and uses no repository secrets or write permission. Each job verifies host/target architecture, actual compiler identity, required regression execution using a fresh JUnit report and CTest exit status, and architecture and behavior of the installed CLI and a separate installed-library consumer. The CI verifier requires CTest 3.21 or newer for JUnit output; ordinary source builds retain the CMake 3.20 minimum. Failed, skipped or unavailable jobs are not support evidence.

## Build and try

See the [README](../README.md) for the code-only sparse checkout and POSIX quick start. CMake 3.20 or newer is required. Python 3.10+ is a dependency of the synthetic test/benchmark helpers, not the inference library or executable.

On Linux and macOS, a single-configuration generator uses `-DCMAKE_BUILD_TYPE=Release`. The following works with the default Unix Makefiles generator; on macOS choose the native target if explicitly setting `CMAKE_OSX_ARCHITECTURES`.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build build --config Release --parallel 2
ctest --test-dir build -C Release --output-on-failure --no-tests=error
```

On Windows x86-64, use an installed Visual Studio 2022 C++ toolchain and PowerShell. On the Windows 11 ARM64 hosted image, the installed Visual Studio 2026 ARM64 C++ toolchain requires CMake 4.2 or newer; use `-G "Visual Studio 18 2026" -A ARM64` for both the engine and its separate consumer instead of the x64 generator/architecture below.

```powershell
cmake -S . -B build-win -G "Visual Studio 17 2022" -A x64 -DBUILD_TESTING=ON
cmake --build build-win --config Release --parallel 2
ctest --test-dir build-win -C Release --output-on-failure --no-tests=error

$prefix = Join-Path $env:TEMP "mini-llama-install"
cmake --install build-win --config Release --prefix "$prefix"
& (Join-Path $prefix "bin\mini_llama.exe") --version
python tests/test_cli_smoke.py --exe (Join-Path $prefix "bin\mini_llama.exe")
```

For a Visual Studio generator, the uninstalled executable normally lives under `build-win/Release/mini_llama.exe`; for a Unix single-configuration generator, it normally lives in `build/mini_llama`. A runtime-only build can use `-DBUILD_TESTING=OFF` and does not require Python.

The CLI and library use local paths and byte-oriented tokenization; model-file path encoding and terminal presentation are platform-dependent. The installed local Linux CLI regression verified exact LF/NUL output bytes. The Windows executable sets binary output mode; the complete Windows x86-64 regression passed, while Windows ARM64 still requires complete verification. Use an appropriate byte-capable output consumer.

## Embed from CMake

Install the CLI and library into a local prefix, with no external runtime package required:

```sh
prefix="$(mktemp -d)"
cmake --install build --config Release --prefix "$prefix"
```

A C++ consumer can use the installed package:

```cmake
find_package(mini_llama 0.1 CONFIG REQUIRED)
target_link_libraries(your_app PRIVATE mini_llama::core)
```

The installed target propagates the C++20 compile requirement and public header directory. The small, separate [installed consumer](../tests/consumer/) actually links `mini_llama::core` and exercises matrix multiplication; it is also part of the expanded CI workflow. To reproduce it outside the repository's original build target:

```sh
cmake -S tests/consumer -B build-consumer -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$prefix" -DBUILD_TESTING=ON
cmake --build build-consumer --config Release --parallel 2
ctest --test-dir build-consumer -C Release --output-on-failure --no-tests=error
```

For the Visual Studio consumer, use the same generator and target architecture as for the installed library, and pass `--config Release` for build and CTest.

Public headers expose tensors and CPU operators (`tensor.h`, `ops.h`), model loading and forward inference (`loader.h`, `model.h`), and tokenization (`tokenizer.h`). The library's inference state and KV caches are mutable; the API does not promise safe concurrent calls that share a model or cache instance. Use separate state or synchronization as appropriate. This is a C++ interface, not a stable C ABI or an across-compiler binary compatibility guarantee. Build and link the consumer against a matching compiler, standard library, target architecture and configuration.

Supported checkpoint and tokenizer layouts are documented separately in [checkpoint-format.md](checkpoint-format.md). The project does not acquire weights on your behalf, and the synthetic tests do not establish support for arbitrary third-party pretrained models, GPU backends, or untested architectures.
