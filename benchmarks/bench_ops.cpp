// Standalone deterministic CPU microbenchmark; no external model or data.
// Compile this same file against baseline and candidate ops with identical
// optimization flags and report medians, not a single best iteration.
#include "ops.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

Tensor data(std::size_t rows, std::size_t cols, std::uint32_t seed) {
    Tensor x(rows, cols);
    for (float& v : x.data) {
        seed = seed * 1664525u + 1013904223u;
        v = static_cast<float>(static_cast<int>((seed >> 8) % 2001u) - 1000)
            / 2048.0f;
    }
    return x;
}

Tensor reference_matmul(const Tensor& a, const Tensor& b) {
    Tensor c(a.rows, b.cols);
    for (std::size_t i = 0; i < a.rows; ++i) {
        for (std::size_t j = 0; j < b.cols; ++j) {
            double sum = 0.0;
            for (std::size_t k = 0; k < a.cols; ++k) {
                sum += static_cast<double>(a(i, k)) * b(k, j);
            }
            c(i, j) = static_cast<float>(sum);
        }
    }
    return c;
}

Tensor reference_rmsnorm(const Tensor& x, const Tensor& w, double eps) {
    Tensor out(x.rows, x.cols);
    for (std::size_t i = 0; i < x.rows; ++i) {
        double sum = 0.0;
        for (std::size_t j = 0; j < x.cols; ++j) {
            const double v = x(i, j);
            sum += v * v;
        }
        const double rms = std::sqrt(sum / static_cast<double>(x.cols) + eps);
        for (std::size_t j = 0; j < x.cols; ++j) {
            out(i, j) = static_cast<float>(static_cast<double>(x(i, j)) / rms * w(0, j));
        }
    }
    return out;
}

Tensor reference_rope(Tensor x, std::size_t pos, double base) {
    for (std::size_t i = 0; i < x.rows; ++i) {
        for (std::size_t j = 0; j < x.cols; j += 2) {
            const double angle = static_cast<double>(pos + i)
                / std::pow(base, static_cast<double>(j) / static_cast<double>(x.cols));
            const double a = x(i, j);
            const double b = x(i, j + 1);
            x(i, j) = static_cast<float>(a * std::cos(angle) - b * std::sin(angle));
            x(i, j + 1) = static_cast<float>(a * std::sin(angle) + b * std::cos(angle));
        }
    }
    return x;
}

Tensor reference_swiglu(const Tensor& x, const Tensor& gate, const Tensor& up,
                        const Tensor& down) {
    Tensor g = reference_matmul(x, gate);
    Tensor u = reference_matmul(x, up);
    for (std::size_t i = 0; i < g.data.size(); ++i) {
        const double value = g.data[i];
        g.data[i] = static_cast<float>(value / (1.0 + std::exp(-value)) * u.data[i]);
    }
    return reference_matmul(g, down);
}

Tensor reference_attention(const Tensor& q, const Tensor& k, const Tensor& v) {
    Tensor out(q.rows, v.cols);
    const std::size_t offset = q.rows == 1 ? k.rows - 1 : 0;
    const double scale = 1.0 / std::sqrt(static_cast<double>(q.cols));
    for (std::size_t i = 0; i < q.rows; ++i) {
        std::vector<double> scores(offset + i + 1);
        double max_score = -std::numeric_limits<double>::infinity();
        for (std::size_t j = 0; j < scores.size(); ++j) {
            double dot = 0.0;
            for (std::size_t h = 0; h < q.cols; ++h) {
                dot += static_cast<double>(q(i, h)) * k(j, h);
            }
            scores[j] = dot * scale;
            max_score = std::max(max_score, scores[j]);
        }
        double total = 0.0;
        for (double& s : scores) {
            s = std::exp(s - max_score);
            total += s;
        }
        for (std::size_t col = 0; col < v.cols; ++col) {
            double weighted = 0.0;
            for (std::size_t j = 0; j < scores.size(); ++j) {
                weighted += scores[j] / total * v(j, col);
            }
            out(i, col) = static_cast<float>(weighted);
        }
    }
    return out;
}

double check_close(const Tensor& actual, const Tensor& expected,
                   double atol = 3e-5, double rtol = 3e-5) {
    if (actual.rows != expected.rows || actual.cols != expected.cols ||
            actual.data.size() != expected.data.size()) {
        throw std::runtime_error("reference shape mismatch");
    }
    double maximum = 0.0;
    for (std::size_t i = 0; i < actual.data.size(); ++i) {
        const double a = actual.data[i];
        const double b = expected.data[i];
        const double error = std::abs(a - b);
        if (!std::isfinite(a) || !std::isfinite(b) ||
                error > atol + rtol * std::abs(b)) {
            throw std::runtime_error("numeric reference mismatch at index "
                                     + std::to_string(i));
        }
        maximum = std::max(maximum, error);
    }
    return maximum;
}

double checksum(const Tensor& t) {
    double sum = 0.0;
    for (std::size_t i = 0; i < t.data.size(); ++i) {
        sum += static_cast<double>(t.data[i]) * static_cast<double>(1 + (i % 13));
    }
    return sum;
}

template <typename Prepare, typename Run>
void report(std::string_view name, std::string_view shape, int repeats,
            Tensor& output, const Tensor& reference, Prepare prepare, Run run,
            double atol = 3e-5, double rtol = 3e-5) {
    prepare();
    run();
    const double max_error = check_close(output, reference, atol, rtol);
    // Two additional warmups; preparations and verification are not timed.
    for (int i = 0; i < 2; ++i) {
        prepare();
        run();
    }

    std::vector<double> times;
    times.reserve(static_cast<std::size_t>(repeats));
    double observed = 0.0;
    for (int i = 0; i < repeats; ++i) {
        prepare();
        const auto start = Clock::now();
        run();
        const auto end = Clock::now();
        times.push_back(std::chrono::duration<double, std::milli>(end - start).count());
        observed += checksum(output);
    }
    check_close(output, reference, atol, rtol);
    std::sort(times.begin(), times.end());
    const std::size_t mid = times.size() / 2;
    const double median = times.size() % 2 == 0
        ? (times[mid - 1] + times[mid]) / 2.0 : times[mid];
    std::cout << name << ',' << shape << ',' << repeats << ','
              << median << ',' << times.front() << ',' << times.back()
              << ',' << max_error << ',' << observed / repeats << '\n';
}

void bench_matmul(std::string_view name, std::size_t m, std::size_t k,
                  std::size_t n, int repeats) {
    const Tensor a = data(m, k, 11);
    const Tensor b = data(k, n, 23);
    Tensor out(m, n);
    const Tensor reference = reference_matmul(a, b);
    const std::string shape = std::to_string(m) + "x" + std::to_string(k)
        + "x" + std::to_string(n);
    report(name, shape, repeats, out, reference, [] {},
           [&] { matmul(a, b, out); });
}

}  // namespace

int main(int argc, char** argv) {
    int repeats = 9;
    if (argc > 2) {
        std::cerr << "usage: bench_ops [repetitions: 3..101]\n";
        return 2;
    }
    if (argc == 2) {
        const std::string_view arg(argv[1]);
        const auto parsed = std::from_chars(arg.data(), arg.data() + arg.size(), repeats);
        if (parsed.ec != std::errc{} || parsed.ptr != arg.data() + arg.size()
                || repeats < 3 || repeats > 101) {
            std::cerr << "invalid repetition count; choose 3..101\n";
            return 2;
        }
    }
    std::cout << std::setprecision(10);
    std::cout << "operation,shape,repetitions,median_ms,min_ms,max_ms,"
                 "max_abs_reference_error,mean_checksum\n";
    try {
        bench_matmul("matmul_decode", 1, 1024, 1025, repeats);
        bench_matmul("matmul_prefill_tail", 17, 257, 259, repeats);
        bench_matmul("matmul_regular", 64, 256, 256, repeats);

        const Tensor x = data(32, 4097, 31);
        const Tensor w = data(1, 4097, 37);
        Tensor out(x.rows, x.cols);
        const Tensor expected = reference_rmsnorm(x, w, 1e-5);
        report("rmsnorm", "32x4097", repeats, out, expected, [] {},
               [&] { rmsnorm(x, w, out); });

        const Tensor rope_input = data(32, 128, 41);
        Tensor rotated = rope_input;
        const Tensor rotation_reference = reference_rope(rope_input, 137, 10000.0);
        report("rope", "32x128", repeats, rotated, rotation_reference,
               [&] { rotated = rope_input; }, [&] { rope(rotated, 137); }, 5e-5, 5e-5);

        const Tensor ffn_input = data(4, 128, 43);
        const Tensor gate = data(128, 257, 47);
        const Tensor up = data(128, 257, 53);
        const Tensor down = data(257, 128, 59);
        Tensor ffn_out(4, 128);
        const Tensor ffn_reference = reference_swiglu(ffn_input, gate, up, down);
        report("swiglu", "4x128x257", repeats, ffn_out, ffn_reference, [] {},
               [&] { swiglu(ffn_input, gate, up, down, ffn_out); }, 1e-4, 1e-4);

        const Tensor cached_q = data(1, 64, 61);
        const Tensor keys = data(257, 64, 67);
        const Tensor values = data(257, 64, 71);
        Tensor attention_out(1, 64);
        const Tensor attention_ref = reference_attention(cached_q, keys, values);
        report("attention_decode", "1x257x64", repeats, attention_out, attention_ref,
               [] {}, [&] { attention(cached_q, keys, values, attention_out); });

        const Tensor chunk_q = data(31, 64, 73);
        const Tensor chunk_k = data(31, 64, 79);
        const Tensor chunk_v = data(31, 64, 83);
        Tensor chunk_out(31, 64);
        const Tensor chunk_ref = reference_attention(chunk_q, chunk_k, chunk_v);
        report("attention_prefill", "31x31x64", repeats, chunk_out, chunk_ref,
               [] {}, [&] { attention(chunk_q, chunk_k, chunk_v, chunk_out); });
    } catch (const std::exception& exc) {
        std::cerr << "benchmark failed: " << exc.what() << '\n';
        return 1;
    }
    return 0;
}
