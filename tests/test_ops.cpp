// Small, deterministic CPU-operator regressions; no model or weights required.
#include "ops.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

void near(double actual, double expected, const std::string& message,
          double atol = 2e-5, double rtol = 2e-5) {
    if (!std::isfinite(actual) ||
        std::abs(actual - expected) > atol + rtol * std::abs(expected)) {
        throw std::runtime_error(message + ": got " + std::to_string(actual) +
                                 ", expected " + std::to_string(expected));
    }
}

template <class Exception, class F>
void throws(F&& f, const char* message) {
    try {
        f();
    } catch (const Exception&) {
        return;
    }
    throw std::runtime_error(message);
}

Tensor pattern(std::size_t rows, std::size_t cols, unsigned seed) {
    Tensor result(rows, cols);
    for (std::size_t i = 0; i < rows; ++i) {
        for (std::size_t j = 0; j < cols; ++j) {
            const int value = static_cast<int>((13 * i + 7 * j + i * j + seed) % 31) - 15;
            // Binary fractions are exactly representable; rows and columns vary.
            result.data[i * cols + j] = static_cast<float>(value) / 32.0f;
        }
    }
    return result;
}

std::vector<double> reference_product(const Tensor& a, const Tensor& b) {
    std::vector<double> result(a.rows * b.cols, 0.0);
    for (std::size_t i = 0; i < a.rows; ++i) {
        for (std::size_t j = 0; j < b.cols; ++j) {
            // Independent scalar dot products, not the production row/tile order.
            double sum = 0.0;
            for (std::size_t k = 0; k < a.cols; ++k) {
                sum += static_cast<double>(a.data[i * a.cols + k]) *
                       static_cast<double>(b.data[k * b.cols + j]);
            }
            result[i * b.cols + j] = sum;
        }
    }
    return result;
}

void compare_product(const Tensor& output, const std::vector<double>& expected,
                     const std::string& shape) {
    require(output.valid() && output.data.size() == expected.size(),
            "matmul output storage: " + shape);
    for (std::size_t p = 0; p < expected.size(); ++p) {
        near(output.data[p], expected[p], "matmul " + shape + " index " + std::to_string(p));
    }
}

void product_case(std::size_t m, std::size_t k, std::size_t n) {
    const Tensor a = pattern(m, k, 3);
    const Tensor b = pattern(k, n, 17);
    Tensor output(m, n);
    // A different initial value ensures GEMM overwrites, rather than accumulates.
    std::fill(output.data.begin(), output.data.end(), 91.0f);
    matmul(a, b, output);
    compare_product(output, reference_product(a, b), std::to_string(m) + "x" +
                    std::to_string(k) + "x" + std::to_string(n));
}

void test_matmul() {
    // All 27 combinations immediately below, on, and above the three tile sizes.
    for (std::size_t m : {15u, 16u, 17u}) {
        for (std::size_t k : {31u, 32u, 33u}) {
            for (std::size_t n : {127u, 128u, 129u}) product_case(m, k, n);
        }
    }
    for (const auto& dims : std::array<std::array<std::size_t, 3>, 8>{{
             {0, 3, 5}, {3, 0, 5}, {3, 5, 0}, {0, 0, 0},
             {1, 1, 1}, {1, 33, 129}, {17, 1, 129}, {17, 33, 1}}}) {
        product_case(dims[0], dims[1], dims[2]);
    }

    Tensor a = pattern(3, 5, 2);
    const Tensor square = pattern(5, 5, 11);
    const auto expected_left = reference_product(a, square);
    matmul(a, square, a);
    compare_product(a, expected_left, "left output alias");

    const Tensor left = pattern(3, 3, 3);
    Tensor b = pattern(3, 5, 4);
    const auto expected_right = reference_product(left, b);
    matmul(left, b, b);
    compare_product(b, expected_right, "right output alias");

    Tensor same = pattern(7, 7, 19);
    const auto expected_both = reference_product(same, same);
    matmul(same, same, same);
    compare_product(same, expected_both, "both input aliases");
}

void test_transpose() {
    for (const auto& dims : std::array<std::array<std::size_t, 2>, 8>{{
             {0, 3}, {3, 0}, {1, 17}, {17, 1}, {15, 16}, {16, 17}, {17, 31}, {33, 17}}}) {
        const Tensor input = pattern(dims[0], dims[1], 5);
        Tensor transposed(dims[1], dims[0]);
        transpose(input, transposed);
        for (std::size_t i = 0; i < input.rows; ++i) {
            for (std::size_t j = 0; j < input.cols; ++j) {
                require(transposed.data[j * transposed.cols + i] == input.data[i * input.cols + j],
                        "transpose rectangular indexing");
            }
        }
        Tensor roundtrip(input.rows, input.cols);
        transpose(transposed, roundtrip);
        require(roundtrip.data == input.data, "transpose round trip");
    }
    Tensor square = pattern(17, 17, 12);
    const Tensor original = square;
    transpose(square, square);
    for (std::size_t i = 0; i < square.rows; ++i) {
        for (std::size_t j = 0; j < square.cols; ++j) {
            require(square.data[i * square.cols + j] == original.data[j * original.cols + i],
                    "transpose square output alias");
        }
    }
}

void test_tensor_and_shape_errors() {
    const auto limit = std::numeric_limits<std::size_t>::max();
    throws<std::length_error>([&] { (void)Tensor(limit, 2); }, "Tensor size overflow accepted");
    throws<std::invalid_argument>([] { (void)Tensor(2, 2, {1, 2, 3}); },
                                  "Tensor short initializer accepted");
    Tensor x(1, 2, {2, 3});
    require(x.at(0, 1) == 3.0f, "Tensor checked access");
    const Tensor& read_only = x;
    throws<std::out_of_range>([&] { (void)read_only.at(1, 0); }, "Tensor row bound ignored");
    throws<std::out_of_range>([&] { (void)x.at(0, 2); }, "Tensor column bound ignored");

    Tensor malformed(2, 2);
    malformed.data.pop_back();
    require(!malformed.valid(), "Tensor malformed storage valid");
    throws<std::invalid_argument>([&] { malformed.validate(); }, "Tensor storage unchecked");
    Tensor right(2, 1), output(2, 1), wrong(3, 2);
    output.data = {12, 13};
    throws<std::invalid_argument>([&] { matmul(malformed, right, output); },
                                  "matmul malformed input accepted");
    require(output.data == std::vector<float>{12, 13}, "invalid matmul modified output");
    throws<std::invalid_argument>([&] { matmul(x, wrong, output); }, "matmul mismatch accepted");
    throws<std::invalid_argument>([&] { transpose(x, x); }, "rectangular transpose alias accepted");
    throws<std::invalid_argument>([&] { softmax(malformed); }, "softmax malformed input accepted");
    throws<std::invalid_argument>([&] { add(x, output); }, "add mismatched shapes accepted");
    add(x, x);
    require(x.data == std::vector<float>{4, 6}, "add self-alias");
}

void test_softmax() {
    const float inf = std::numeric_limits<float>::infinity();
    const float max = std::numeric_limits<float>::max();
    Tensor rows(2, 4, {max, max, -max, -inf, 1000, 1001, 999, -inf});
    softmax(rows);
    near(rows(0, 0), 0.5, "softmax extreme equal maxima");
    near(rows(0, 1), 0.5, "softmax extreme equal maxima");
    require(rows(0, 2) == 0.0f && rows(0, 3) == 0.0f, "softmax extreme/masked zeros");
    const double denom = 1 + std::exp(-1.0) + std::exp(-2.0);
    near(rows(1, 0), std::exp(-1.0) / denom, "softmax shifted first");
    near(rows(1, 1), 1 / denom, "softmax shifted maximum");
    near(rows(1, 2), std::exp(-2.0) / denom, "softmax shifted third");
    require(rows(1, 3) == 0.0f, "softmax mask");
    for (std::size_t i = 0; i < rows.rows; ++i) {
        double sum = 0;
        for (std::size_t j = 0; j < rows.cols; ++j) sum += rows(i, j);
        near(sum, 1.0, "softmax normalized row", 1e-7, 1e-7);
    }
    Tensor empty(0, 0), empty_rows(1, 0), masked(1, 2, {-inf, -inf});
    Tensor bad_inf(1, 2, {inf, 0}), bad_nan(1, 1, {std::numeric_limits<float>::quiet_NaN()});
    softmax(empty);
    throws<std::invalid_argument>([&] { softmax(empty_rows); }, "softmax empty row accepted");
    throws<std::domain_error>([&] { softmax(masked); }, "softmax fully masked row accepted");
    throws<std::domain_error>([&] { softmax(bad_inf); }, "softmax +inf accepted");
    throws<std::domain_error>([&] { softmax(bad_nan); }, "softmax NaN accepted");
}

void test_rms_silu_rope() {
    const float huge = std::numeric_limits<float>::max();
    const float small = std::numeric_limits<float>::min();
    // Squaring these in float respectively overflows and underflows.
    Tensor x(2, 2, {huge, -huge, small, -small});
    const Tensor weight(1, 2, {1, 2});
    rmsnorm(x, weight, x, 0.0f);
    for (std::size_t i = 0; i < 2; ++i) {
        near(x(i, 0), 1, "RMSNorm extreme finite magnitude");
        near(x(i, 1), -2, "RMSNorm weighted extreme finite magnitude");
    }
    Tensor zeros(1, 2), out(1, 2);
    throws<std::domain_error>([&] { rmsnorm(zeros, weight, out, 0.0f); },
                              "RMSNorm accepted zero denominator");
    throws<std::invalid_argument>([&] { rmsnorm(zeros, weight, out, -1.0f); },
                                  "RMSNorm accepted negative epsilon");
    rmsnorm(zeros, weight, out);
    require(out.data == std::vector<float>{0, 0}, "RMSNorm zero inputs with positive epsilon");

    const float inf = std::numeric_limits<float>::infinity();
    Tensor y(1, 4, {-inf, -10, 0, 10});
    silu(y);
    require(y.data[0] == 0.0f && std::signbit(y.data[0]), "SiLU negative infinity limit");
    near(y.data[1], -10.0 / (1 + std::exp(10.0)), "SiLU finite negative", 1e-9, 1e-6);
    require(y.data[2] == 0.0f, "SiLU zero");
    near(y.data[3], 10.0 / (1 + std::exp(-10.0)), "SiLU finite positive");

    Tensor r(3, 6, {1, 2, 3, 4, 5, 6, -2, 3, 4, -5, 6, 7, 1, -2, 3, -4, 5, -6});
    const Tensor before = r;
    rope(r, 17);
    for (std::size_t i = 0; i < r.rows; ++i) {
        for (std::size_t j = 0; j < r.cols; j += 2) {
            const double angle = static_cast<double>(17 + i) / std::pow(10000.0, double(j) / r.cols);
            const double a = before(i, j), b = before(i, j + 1);
            near(r(i, j), a * std::cos(angle) - b * std::sin(angle), "RoPE pair first");
            near(r(i, j + 1), a * std::sin(angle) + b * std::cos(angle), "RoPE pair second");
        }
    }
    Tensor odd(1, 3), overflow(2, 2);
    throws<std::invalid_argument>([&] { rope(odd, 0); }, "RoPE odd width accepted");
    throws<std::invalid_argument>([&] { rope(r, 0, 0.0f); }, "RoPE invalid base accepted");
    throws<std::overflow_error>([&] { rope(overflow, std::numeric_limits<std::size_t>::max()); },
                                "RoPE position overflow accepted");
}

}  // namespace

int main() {
    try {
        test_matmul();
        test_transpose();
        test_tensor_and_shape_errors();
        test_softmax();
        test_rms_silu_rope();
        std::cout << "CPU operator regressions passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "CPU operator regression failed: " << e.what() << '\n';
        return 1;
    }
}
