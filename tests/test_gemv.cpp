// Independent ordered-reduction and tail checks for single-row dense matmul.
#include "ops.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

Tensor pattern(std::size_t rows, std::size_t cols, std::size_t seed) {
    Tensor t(rows, cols);
    for (std::size_t i = 0; i < rows; ++i) {
        for (std::size_t j = 0; j < cols; ++j) {
            const auto v = static_cast<int>((13 * i + 7 * j + i * j + seed) % 31) - 15;
            t.data[i * cols + j] = static_cast<float>(v) / 32.0f;
        }
    }
    return t;
}

std::vector<double> reference(const Tensor& a, const Tensor& b) {
    std::vector<double> out(b.cols, 0);
    for (std::size_t j = 0; j < b.cols; ++j) {
        for (std::size_t k = 0; k < a.cols; ++k) {
            out[j] += static_cast<double>(a.data[k]) * b.data[k * b.cols + j];
        }
    }
    return out;
}

void check(const Tensor& actual, const std::vector<double>& expected) {
    require(actual.valid() && actual.rows == 1 && actual.cols == expected.size(),
            "wrong GEMV output shape");
    // Inputs are small binary fractions, so these short dot products are exact.
    for (std::size_t j = 0; j < expected.size(); ++j) {
        require(actual.data[j] == expected[j], "GEMV reference mismatch");
    }
}

void tails() {
    // Test small and odd inner dimensions; output widths
    // straddle common vector and tile boundaries without alignment demands.
    for (std::size_t k = 0; k <= 9; ++k) {
        for (std::size_t n : {0u, 1u, 3u, 4u, 5u, 7u, 8u, 9u, 15u, 16u,
                              17u, 31u, 32u, 33u, 127u, 128u, 129u}) {
            const Tensor a = pattern(1, k, 2);
            const Tensor b = pattern(k, n, 7);
            Tensor out(1, n);
            std::fill(out.data.begin(), out.data.end(), 10.0f);
            matmul(a, b, out);
            check(out, reference(a, b));
        }
    }
}

void ordered_cancellation() {
    // Binary32 in increasing k order: ((2^24 + 1) - 2^24) + 1 == 1,
    // not 2 as in a regrouped pairwise reduction. Exercise several nearby inner dimensions.
    for (std::size_t k : {4u, 5u, 8u, 9u}) {
        Tensor a(1, k), b(k, 17), out(1, 17);
        std::fill(a.data.begin(), a.data.end(), 1.0f);
        for (std::size_t j = 0; j < b.cols; ++j) {
            b.data[j] = 16777216.0f;
            b.data[b.cols + j] = 1.0f;
            b.data[2 * b.cols + j] = -16777216.0f;
            b.data[3 * b.cols + j] = 1.0f;
        }
        matmul(a, b, out);
        for (float v : out.data) {
            require(v == 1.0f, "GEMV reordered floating-point reduction");
        }
    }
}

void aliases() {
    Tensor a = pattern(1, 5, 5);
    const Tensor square = pattern(5, 5, 13);
    const auto expected = reference(a, square);
    matmul(a, square, a);
    check(a, expected);
    const Tensor left(1, 1, {2});
    Tensor row = pattern(1, 9, 17);
    const auto other_expected = reference(left, row);
    matmul(left, row, row);
    check(row, other_expected);
}

void no_skipped_products() {
    // The existing operator performs all products in sequence. In particular,
    // a zero coefficient does not permit skipping a nonfinite matrix entry.
    const Tensor a(1, 4, {0, 1, 1, 1});
    const Tensor b(4, 1, {std::numeric_limits<float>::infinity(), 1, 2, 3});
    Tensor out(1, 1);
    matmul(a, b, out);
    require(std::isnan(out.data[0]), "GEMV skipped a zero-times-infinity product");
}

}  // namespace

int main() {
    try {
        tails();
        ordered_cancellation();
        aliases();
        no_skipped_products();
        std::cout << "Single-row dense matmul regressions passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "GEMV regression failed: " << e.what() << '\n';
        return 1;
    }
}
