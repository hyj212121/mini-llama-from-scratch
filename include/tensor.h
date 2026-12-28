#pragma once

#include <cassert>
#include <cstddef>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <vector>

/**
 * Basic two-dimensional float tensor with contiguous row-major storage.
 *
 * Public data/rows/cols support educational use and weight loading. Operators
 * validate shape and storage in both Release and Debug builds. Fast operator()
 * access requires valid indices (asserted in Debug); use at() for checked access.
 */
struct Tensor {
    std::vector<float> data;
    std::size_t rows;
    std::size_t cols;

    static std::size_t checked_size(std::size_t r, std::size_t c) {
        if (c != 0 && r > std::numeric_limits<std::size_t>::max() / c) {
            throw std::length_error("Tensor dimensions overflow size_t");
        }
        return r * c;
    }

    Tensor(std::size_t r = 0, std::size_t c = 0)
        : data(checked_size(r, c), 0.0f), rows(r), cols(c) {}

    Tensor(std::size_t r, std::size_t c, std::initializer_list<float> list)
        : data(list), rows(r), cols(c) {
        if (data.size() != checked_size(r, c)) {
            throw std::invalid_argument("Tensor initializer size does not match shape");
        }
    }

    [[nodiscard]] bool valid() const noexcept {
        return (cols == 0 || rows <= std::numeric_limits<std::size_t>::max() / cols)
            && data.size() == rows * cols;
    }

    void validate() const {
        if (!valid()) {
            throw std::invalid_argument("Tensor shape does not match storage");
        }
    }

    float& operator()(std::size_t r, std::size_t c) {
        assert(valid() && r < rows && c < cols);
        return data[r * cols + c];
    }

    const float& operator()(std::size_t r, std::size_t c) const {
        assert(valid() && r < rows && c < cols);
        return data[r * cols + c];
    }

    float& at(std::size_t r, std::size_t c) {
        validate();
        if (r >= rows || c >= cols) {
            throw std::out_of_range("Tensor index out of range");
        }
        return data[r * cols + c];
    }

    const float& at(std::size_t r, std::size_t c) const {
        validate();
        if (r >= rows || c >= cols) {
            throw std::out_of_range("Tensor index out of range");
        }
        return data[r * cols + c];
    }
};
