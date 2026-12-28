"""Cross-platform GitHub CI build, test, and installed consumer verification.

Only repository-owned synthetic fixtures are used. No model downloads,
package installs, credentials, or remote writes are performed here.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import re
import struct
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def arch_name(value: str) -> str:
    value = value.lower()
    if value in {"x64", "x86_64", "amd64"}:
        return "x64"
    if value in {"arm64", "aarch64"}:
        return "arm64"
    return value


def binary_arch(path: Path) -> str:
    """Inspect a native thin 64-bit executable's ELF, PE or Mach-O header."""
    with path.open("rb") as f:
        header = f.read(64)
        require(len(header) >= 20, "executable header is truncated")
        if header[:4] == b"\x7fELF":
            require(header[4] == 2 and header[5] in (1, 2), "expected 64-bit ELF")
            order = "little" if header[5] == 1 else "big"
            machine = int.from_bytes(header[18:20], order)
            result = {62: "x64", 183: "arm64"}.get(machine)
        elif header[:2] == b"MZ":
            require(len(header) >= 64, "PE DOS header is truncated")
            pe_offset = struct.unpack_from("<I", header, 0x3C)[0]
            f.seek(pe_offset)
            pe = f.read(6)
            require(len(pe) == 6 and pe[:4] == b"PE\0\0", "invalid PE signature")
            machine = struct.unpack_from("<H", pe, 4)[0]
            result = {0x8664: "x64", 0xAA64: "arm64"}.get(machine)
        elif header[:4] in (b"\xcf\xfa\xed\xfe", b"\xfe\xed\xfa\xcf"):
            order = "little" if header[:4] == b"\xcf\xfa\xed\xfe" else "big"
            machine = int.from_bytes(header[4:8], order)
            result = {0x01000007: "x64", 0x0100000C: "arm64"}.get(machine)
        else:
            raise RuntimeError("expected a native thin ELF, PE or Mach-O executable")
        require(result is not None, f"unexpected executable machine: 0x{machine:x}")
        return result


def call(args: list[str]) -> None:
    print("+", json.dumps(args), flush=True)
    subprocess.run(args, check=True)


def captured(args: list[str]) -> str:
    print("+", json.dumps(args), flush=True)
    p = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       text=True, encoding="utf-8", errors="replace")
    print(p.stdout, end="", flush=True)
    p.check_returncode()
    return p.stdout


def cache_value(cache: str, key: str) -> str:
    match = re.search(rf"^{re.escape(key)}:[^=]+=(.*)$", cache, re.MULTILINE)
    require(match is not None, f"CMake cache is missing {key}")
    return match.group(1)


def compiler_identity(build: Path) -> tuple[str, str]:
    files = list((build / "CMakeFiles").glob("*/CMakeCXXCompiler.cmake"))
    require(len(files) == 1, "expected exactly one CMake C++ compiler record")
    text = files[0].read_text(encoding="utf-8")
    identity = re.search(r'set\(CMAKE_CXX_COMPILER_ID "([^"]+)"\)', text)
    version = re.search(r'set\(CMAKE_CXX_COMPILER_VERSION "([^"]+)"\)', text)
    require(identity is not None and version is not None, "missing C++ compiler identity")
    return identity.group(1), version.group(1)


def windows_generator(platform_name: str) -> str:
    # Match the Visual Studio installations on the actual hosted images.
    return "Visual Studio 18 2026" if platform_name == "ARM64" else "Visual Studio 17 2022"


def visual_studio_instance(instances, major: int) -> tuple[Path, str]:
    require(isinstance(instances, list) and len(instances) == 1,
            f"expected one complete Visual Studio {major} installation")
    instance = instances[0]
    require(isinstance(instance, dict) and instance.get("isComplete") is True and
            instance.get("isLaunchable") is True, "Visual Studio installation is not usable")
    version = instance.get("installationVersion")
    require(isinstance(version, str) and
            re.fullmatch(rf"{major}\.\d+\.\d+\.\d+", version) is not None,
            f"unexpected Visual Studio installation version: {version}")
    path = Path(instance["installationPath"])
    require(path.is_absolute() and path.is_dir(), "Visual Studio installation path is missing")
    return path.resolve(), version


def find_visual_studio(platform_name: str) -> Path:
    major = 18 if platform_name == "ARM64" else 17
    # vswhere ships in this fixed Microsoft Visual Studio Installer location.
    vswhere = (Path(os.environ["ProgramFiles(x86)"]) / "Microsoft Visual Studio" /
               "Installer" / "vswhere.exe")
    require(vswhere.is_file(), "Visual Studio Installer vswhere.exe is unavailable")
    args = [str(vswhere), "-latest", "-products", "*", "-version",
            f"[{major}.0,{major + 1}.0)", "-format", "json", "-utf8"]
    print("+", json.dumps(args), flush=True)
    result = subprocess.run(args, check=True, stdout=subprocess.PIPE, text=True,
                            encoding="utf-8-sig")
    instance, version = visual_studio_instance(json.loads(result.stdout), major)
    print(f"Visual Studio installation={version} at {instance}", flush=True)
    return instance


def cmake_platform(system: str, arch: str, config: str) -> tuple[list[str], str, str | None]:
    if system == "Windows":
        platform_name = "x64" if arch == "x64" else "ARM64"
        generator = windows_generator(platform_name)
        return ["-G", generator, "-A", platform_name], "MSVC", platform_name
    compiler, identity = ("g++", "GNU") if system == "Linux" else ("clang++", "AppleClang")
    generator = "Unix Makefiles"
    args = ["-G", generator, f"-DCMAKE_CXX_COMPILER={compiler}",
            f"-DCMAKE_BUILD_TYPE={config}"]
    if system == "macOS":
        mac_arch = "x86_64" if arch == "x64" else "arm64"
        args.append(f"-DCMAKE_OSX_ARCHITECTURES={mac_arch}")
    return args, identity, None


def check_config(build: Path, expected_id: str, expected_platform: str | None,
                 expected_instance: Path | None = None) -> None:
    identity, version = compiler_identity(build)
    print(f"C++ compiler={identity} {version}", flush=True)
    require(identity == expected_id, f"expected C++ compiler {expected_id}, got {identity}")
    cache = (build / "CMakeCache.txt").read_text(encoding="utf-8")
    if expected_platform is not None:
        require(cache_value(cache, "CMAKE_GENERATOR") == windows_generator(expected_platform),
                "unexpected Windows generator")
        require(cache_value(cache, "CMAKE_GENERATOR_PLATFORM").lower() == expected_platform.lower(),
                "unexpected Visual Studio target architecture")
        require(expected_instance is not None and
                Path(cache_value(cache, "CMAKE_GENERATOR_INSTANCE")).resolve() == expected_instance,
                "unexpected Visual Studio installation selected by CMake")
    else:
        require(cache_value(cache, "CMAKE_GENERATOR") == "Unix Makefiles",
                "unexpected Unix generator")


def validate_junit(report: Path, expected_names: set[str]) -> None:
    """Require one completed CTest JUnit result for every registered test."""
    require(bool(expected_names), "no expected CTest names")
    suite = ET.parse(report).getroot()
    require(suite.tag == "testsuite", "unexpected CTest JUnit root")
    require(suite.get("tests") == str(len(expected_names)),
            "CTest JUnit test count does not match the registered set")
    for field in ("failures", "disabled", "skipped"):
        require(suite.get(field) == "0", f"CTest JUnit has missing or nonzero {field}")
    # CTest 3.31 and 4.4/4.5 omit this otherwise standard JUnit counter.
    require(suite.get("errors", "0") == "0", "CTest JUnit reports errors")
    cases = suite.findall("testcase")
    require(len(suite.findall(".//testcase")) == len(cases),
            "unexpected nested CTest JUnit test case")
    require(not any(node.tag in {"failure", "error", "skipped", "disabled"}
                    for node in suite.iter()),
            "CTest JUnit contains a nonpassing result")
    names = {case.get("name") for case in cases}
    require(len(cases) == len(expected_names) and names == expected_names,
            "CTest JUnit test names are missing, duplicated, or unexpected")
    for case in cases:
        require(case.get("status") == "run",
                f"CTest JUnit test did not complete: {case.get('name')}")


def run_tests(build: Path, config: str, required: set[str] | None = None) -> None:
    base = ["ctest", "--test-dir", str(build), "-C", config]
    p = subprocess.run(["ctest", "-C", config, "--show-only=json-v1"], cwd=build,
                       check=True, stdout=subprocess.PIPE, text=True, encoding="utf-8")
    registered = json.loads(p.stdout)["tests"]
    names = {test["name"] for test in registered}
    require(bool(names), "no CTest tests registered")
    require(len(names) == len(registered), "duplicate registered CTest test names")
    require(required is None or required <= names,
            "one or more required CTest tests are not registered")
    for test in registered:
        for prop in test.get("properties", []):
            if prop["name"] == "DISABLED" and prop["value"] not in (False, 0, "FALSE", "OFF", "0"):
                raise RuntimeError(f"required regression run contains a disabled test: {test['name']}")
    # Use a fresh machine-readable report rather than version-dependent console
    # summaries. CTest's exit code alone does not reject every skipped test.
    with tempfile.TemporaryDirectory(prefix="ctest-junit-", dir=build) as directory:
        report = Path(directory) / "results.xml"
        captured(base + ["--output-on-failure", "--no-tests=error",
                         "--output-junit", str(report.resolve())])
        validate_junit(report, names)
    print(f"Verified all {len(names)} registered CTest JUnit results", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--system", choices=("Linux", "macOS", "Windows"), required=True)
    parser.add_argument("--arch", choices=("x64", "arm64"), required=True)
    parser.add_argument("--config", choices=("Debug", "Release"), required=True)
    args = parser.parse_args()
    system = "macOS" if platform.system() == "Darwin" else platform.system()
    require(system == args.system, f"expected {args.system}, got {system}")
    require(arch_name(platform.machine()) == args.arch, "Python process architecture mismatch")
    require(arch_name(os.environ["RUNNER_ARCH"]) == args.arch, "GitHub runner architecture mismatch")
    require(sys.version_info[:3] == (3, 13, 17), "unexpected CI Python version")
    print(f"Runner: {platform.platform()}, machine={platform.machine()}, Python={sys.version}",
          flush=True)

    root = Path.cwd()
    temporary = Path(os.environ["RUNNER_TEMP"])
    build = root / "build"
    prefix = temporary / "mini-llama-install"
    consumer = temporary / "mini-llama-consumer-build"
    cmake_args, identity, generator_platform = cmake_platform(system, args.arch, args.config)

    call(["cmake", "--version"])
    instance = None
    if generator_platform is not None:
        instance = find_visual_studio(generator_platform)
        cmake_args.append(f"-DCMAKE_GENERATOR_INSTANCE={instance.as_posix()}")
    call(["cmake", "-S", ".", "-B", str(build), *cmake_args,
          "-DBUILD_TESTING=ON", "-DMINI_LLAMA_BUILD_BENCHMARKS=ON",
          f"-DPython3_EXECUTABLE={sys.executable}"])
    check_config(build, identity, generator_platform, instance)
    call(["cmake", "--build", str(build), "--config", args.config, "--parallel", "2"])
    run_tests(build, args.config, {"ops", "gemv", "inference", "checkpoint", "cli_help",
                                  "cli_version", "cli_smoke"})

    call(["cmake", "--install", str(build), "--config", args.config, "--prefix", str(prefix)])
    executable = prefix / "bin" / ("mini_llama.exe" if system == "Windows" else "mini_llama")
    actual = binary_arch(executable)
    require(actual == args.arch, f"installed executable architecture mismatch: {actual}")
    print(f"Installed executable architecture={actual}", flush=True)
    call([str(executable), "--version"])
    call([sys.executable, "-B", "tests/test_cli_smoke.py", "--exe", str(executable)])

    # A separate project has access to the installed package only, not the
    # source-tree include directories or the original core build target.
    call(["cmake", "-S", "tests/consumer", "-B", str(consumer), *cmake_args,
          "-DBUILD_TESTING=ON", f"-DCMAKE_PREFIX_PATH={prefix}", "-DCMAKE_FIND_USE_PACKAGE_REGISTRY=OFF",
          "-DCMAKE_FIND_USE_SYSTEM_PACKAGE_REGISTRY=OFF"])
    check_config(consumer, identity, generator_platform, instance)
    package_dir = Path(cache_value((consumer / "CMakeCache.txt").read_text(encoding="utf-8"),
                                   "mini_llama_DIR")).resolve()
    require(package_dir.is_relative_to(prefix.resolve()),
            "consumer did not resolve the newly installed mini_llama package")
    call(["cmake", "--build", str(consumer), "--config", args.config, "--parallel", "2"])
    consumer_exe = (consumer / args.config / "mini_llama_consumer.exe" if system == "Windows"
                    else consumer / "mini_llama_consumer")
    require(binary_arch(consumer_exe) == args.arch, "installed consumer architecture mismatch")
    run_tests(consumer, args.config, {"installed_consumer"})


if __name__ == "__main__":
    main()
