#pragma once

// Private little-endian binary reader for the two supported legacy formats.
#include <array>
#include <bit>
#include <climits>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>

namespace mini_llama_detail {

using U64 = std::uint64_t;
static_assert(CHAR_BIT == 8 && sizeof(float) == 4 && std::numeric_limits<float>::is_iec559,
              "legacy files require IEEE binary32 floats and 8-bit bytes");
static_assert(std::endian::native == std::endian::little || std::endian::native == std::endian::big);

inline U64 checked_add(U64 a, U64 b) {
    if (b > std::numeric_limits<U64>::max() - a)
        throw std::runtime_error("binary size arithmetic overflow");
    return a + b;
}

inline U64 checked_mul(U64 a, U64 b) {
    if (a != 0 && b > std::numeric_limits<U64>::max() / a)
        throw std::runtime_error("binary size arithmetic overflow");
    return a * b;
}

inline std::size_t host_size(U64 value) {
    if (value > std::numeric_limits<std::size_t>::max())
        throw std::runtime_error("binary dimensions exceed host address size");
    return static_cast<std::size_t>(value);
}

inline bool finite_bits(std::uint32_t bits) {
    return (bits & 0x7f800000U) != 0x7f800000U;
}

class BinaryReader {
public:
    explicit BinaryReader(const std::string& path) {
        std::error_code error;
        if (!std::filesystem::is_regular_file(path, error))
            throw std::runtime_error("input is not an accessible regular file");
        input_.open(path, std::ios::binary);
        if (!input_) throw std::runtime_error("cannot open binary file");
        input_.seekg(0, std::ios::end);
        const auto end = input_.tellg();
        if (end < 0) throw std::runtime_error("cannot determine binary file size");
        size_ = remaining_ = static_cast<U64>(end);
        input_.seekg(0, std::ios::beg);
        if (!input_) throw std::runtime_error("cannot seek to binary header");
    }

    U64 size() const { return size_; }
    U64 remaining() const { return remaining_; }

    void read(char* destination, U64 bytes) {
        if (bytes > remaining_ || bytes > static_cast<U64>(std::numeric_limits<std::streamsize>::max()))
            throw std::runtime_error("truncated binary file or oversized read");
        if (bytes != 0 && !input_.read(destination, static_cast<std::streamsize>(bytes)))
            throw std::runtime_error("binary file read failed");
        remaining_ -= bytes;
    }

    std::uint32_t u32() {
        std::array<unsigned char, 4> raw{};
        read(reinterpret_cast<char*>(raw.data()), raw.size());
        return std::uint32_t(raw[0]) | (std::uint32_t(raw[1]) << 8) |
               (std::uint32_t(raw[2]) << 16) | (std::uint32_t(raw[3]) << 24);
    }

    std::int32_t i32() { return std::bit_cast<std::int32_t>(u32()); }

    float fp32() {
        const auto bits = u32();
        if (!finite_bits(bits)) throw std::runtime_error("nonfinite float in binary file");
        return std::bit_cast<float>(bits);
    }

    void floats(float* destination, std::size_t count) {
        read(reinterpret_cast<char*>(destination), checked_mul(count, 4));
        for (std::size_t i = 0; i < count; ++i) {
            std::uint32_t bits = std::bit_cast<std::uint32_t>(destination[i]);
            if constexpr (std::endian::native == std::endian::big) {
                bits = (bits >> 24) | ((bits >> 8) & 0x0000ff00U) |
                       ((bits << 8) & 0x00ff0000U) | (bits << 24);
                destination[i] = std::bit_cast<float>(bits);
            }
            // Check exponent bits without evaluating a potentially signaling
            // NaN or relying on floating-point optimizer settings.
            if (!finite_bits(bits)) throw std::runtime_error("nonfinite float in binary file");
        }
    }

    void finish() {
        if (remaining_ != 0 || input_.peek() != std::char_traits<char>::eof() ||
            input_.bad() || !input_.eof())
            throw std::runtime_error("unexpected trailing binary file bytes");
    }

private:
    std::ifstream input_;
    U64 size_ = 0;
    U64 remaining_ = 0;
};

} // namespace mini_llama_detail
