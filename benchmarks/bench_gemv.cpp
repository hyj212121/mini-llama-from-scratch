// Portable dense decode benchmark. Compile this same file against both source
// revisions with identical compiler flags; no weights, downloads or fast-math.
#include "ops.h"

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <system_error>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

Tensor input(std::size_t rows, std::size_t cols, std::uint32_t seed) {
    Tensor result(rows, cols);
    for (float& value : result.data) {
        seed = seed * 1664525u + 1013904223u;
        value = static_cast<float>(static_cast<int>((seed >> 8) % 2001u) - 1000)
              / 2048.0f;
    }
    return result;
}

std::vector<double> reference(const Tensor& a, const Tensor& b) {
    std::vector<double> out(b.cols, 0.0);
    for (std::size_t j = 0; j < b.cols; ++j) {
        double sum = 0;
        for (std::size_t k = 0; k < a.cols; ++k) {
            sum += static_cast<double>(a.data[k]) * b.data[k * b.cols + j];
        }
        out[j] = sum;
    }
    return out;
}

double max_error(const Tensor& out, const std::vector<double>& expected) {
    if (!out.valid() || out.rows != 1 || out.cols != expected.size()) {
        throw std::runtime_error("GEMV reference shape mismatch");
    }
    double maximum = 0.0;
    for (std::size_t j = 0; j < expected.size(); ++j) {
        const double actual = out.data[j];
        const double error = std::abs(actual - expected[j]);
        if (!std::isfinite(actual) ||
            error > 6e-5 + 6e-5 * std::abs(expected[j])) {
            throw std::runtime_error("GEMV double-reference mismatch");
        }
        maximum = std::max(maximum, error);
    }
    return maximum;
}

// A deterministic noncryptographic hash of the output float bit patterns.
// Useful to compare exact same-machine outputs in addition to error limits.
std::uint64_t output_bits(const Tensor& out) {
    std::uint64_t hash = 14695981039346656037ull;
    for (float v : out.data) {
        const std::uint32_t bits = std::bit_cast<std::uint32_t>(v);
        for (unsigned shift = 0; shift < 32; shift += 8) {
            hash ^= (bits >> shift) & 0xffu;
            hash *= 1099511628211ull;
        }
    }
    return hash;
}

void bench(std::size_t k, std::size_t n, int repeats) {
    const Tensor a = input(1, k, 11);
    const Tensor b = input(k, n, 23);
    Tensor out(1, n);
    const auto expected = reference(a, b);
    matmul(a, b, out);
    const double error = max_error(out, expected);
    const auto bits = output_bits(out);

    // Batch the tiny cases to reduce timer overhead. This is an operation-rate
    // benchmark for resident weights, not cold model loading or tokens/sec.
    const std::size_t batch = std::clamp<std::size_t>(2'000'000 / (k * n), 1, 1024);
    const auto run_batch = [&]() {
        for (std::size_t i = 0; i < batch; ++i) {
            matmul(a, b, out);
        }
    };
    run_batch();
    run_batch();
    std::vector<double> times;
    times.reserve(static_cast<std::size_t>(repeats));
    for (int i = 0; i < repeats; ++i) {
        const auto start = Clock::now();
        run_batch();
        const auto stop = Clock::now();
        const double elapsed = std::chrono::duration<double, std::micro>(stop - start).count();
        times.push_back(elapsed / static_cast<double>(batch));
        if (output_bits(out) != bits) {
            throw std::runtime_error("GEMV result changed between repetitions");
        }
    }
    (void)max_error(out, expected);
    std::sort(times.begin(), times.end());
    const std::size_t mid = times.size() / 2;
    const double median = times.size() % 2 == 0
        ? (times[mid - 1] + times[mid]) / 2.0 : times[mid];
    std::cout << "1x" << k << 'x' << n << ',' << repeats << ',' << batch << ','
              << median << ',' << times.front() << ',' << times.back() << ','
              << error << ',' << std::hex << bits << std::dec << '\n';
}

}  // namespace

int main(int argc, char** argv) {
    int repeats = 11;
    if (argc > 2) {
        std::cerr << "usage: bench_gemv [repetitions: 3..101]\n";
        return 2;
    }
    if (argc == 2) {
        const std::string_view arg(argv[1]);
        const auto parsed = std::from_chars(arg.data(), arg.data() + arg.size(), repeats);
        if (parsed.ec != std::errc{} || parsed.ptr != arg.data() + arg.size() ||
            repeats < 3 || repeats > 101) {
            std::cerr << "invalid repetition count; choose 3..101\n";
            return 2;
        }
    }
    std::cout << std::setprecision(10)
              << "shape,repetitions,batch_calls,median_us,min_us,max_us,"
                 "max_abs_reference_error,output_bits_hash\n";
    try {
        for (const auto& shape : std::array<std::array<std::size_t, 2>, 12>{{
                 {3, 31}, {7, 33}, {31, 127}, {32, 128}, {33, 129},
                 {255, 257}, {256, 288}, {257, 257}, {1023, 1024},
                 {1024, 1025}, {1025, 1023}, {2048, 2049}}}) {
            bench(shape[0], shape[1], repeats);
        }
    } catch (const std::exception& e) {
        std::cerr << "GEMV benchmark failed: " << e.what() << '\n';
        return 1;
    }
    return 0;
}
