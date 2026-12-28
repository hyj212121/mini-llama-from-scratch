// Original synthetic single-token decode benchmark. Build this same source
// against the pinned baseline or candidate model/ops implementation.
// Define MINI_LLAMA_BENCH_COUNT_ALLOCATIONS in a separate executable to
// measure C++ allocation requests, never in the timing executable.
#include "model.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <new>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#if defined(MINI_LLAMA_BENCH_COUNT_ALLOCATIONS) && defined(_WIN32)
#include <malloc.h>
#endif

#ifdef MINI_LLAMA_BENCH_COUNT_ALLOCATIONS
namespace decode_allocation_measurement {
struct Counts {
    std::uint64_t calls = 0, requested_bytes = 0;
    bool overflow = false;
};
thread_local bool enabled = false;
thread_local Counts counts{};

void observe(std::size_t size) noexcept {
    if (!enabled) return;
    if (counts.calls == std::numeric_limits<std::uint64_t>::max() ||
        size > std::numeric_limits<std::uint64_t>::max() - counts.requested_bytes) {
        counts.overflow = true;
        return;
    }
    ++counts.calls;
    counts.requested_bytes += size;
}

void* allocate(std::size_t size) {
    for (;;) {
        if (void* p = std::malloc(size == 0 ? 1 : size)) {
            observe(size);
            return p;
        }
        const auto handler = std::get_new_handler();
        if (!handler) throw std::bad_alloc();
        handler();
    }
}

void* allocate_aligned(std::size_t size, std::size_t alignment) {
    const std::size_t actual = size == 0 ? 1 : size;
    if (alignment == 0 || actual > std::numeric_limits<std::size_t>::max() - (alignment - 1))
        throw std::bad_alloc();
    const std::size_t rounded = ((actual + alignment - 1) / alignment) * alignment;
    for (;;) {
#ifdef _WIN32
        void* p = _aligned_malloc(rounded, alignment);
#else
        void* p = std::aligned_alloc(alignment, rounded);
#endif
        if (p) {
            observe(size);
            return p;
        }
        const auto handler = std::get_new_handler();
        if (!handler) throw std::bad_alloc();
        handler();
    }
}

void free_aligned(void* p) noexcept {
#ifdef _WIN32
    _aligned_free(p);
#else
    std::free(p);
#endif
}

struct Region {
    Region() { counts = {}; enabled = true; }
    ~Region() { enabled = false; }
    Counts finish() {
        enabled = false;
        return counts;
    }
};
} // namespace decode_allocation_measurement

void* operator new(std::size_t n) { return decode_allocation_measurement::allocate(n); }
void* operator new[](std::size_t n) { return decode_allocation_measurement::allocate(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void* operator new(std::size_t n, std::align_val_t a) {
    return decode_allocation_measurement::allocate_aligned(n, static_cast<std::size_t>(a));
}
void* operator new[](std::size_t n, std::align_val_t a) {
    return decode_allocation_measurement::allocate_aligned(n, static_cast<std::size_t>(a));
}
void operator delete(void* p, std::align_val_t) noexcept {
    decode_allocation_measurement::free_aligned(p);
}
void operator delete[](void* p, std::align_val_t) noexcept {
    decode_allocation_measurement::free_aligned(p);
}
void operator delete(void* p, std::size_t, std::align_val_t) noexcept {
    decode_allocation_measurement::free_aligned(p);
}
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept {
    decode_allocation_measurement::free_aligned(p);
}
void* operator new(std::size_t n, const std::nothrow_t&) noexcept {
    try { return ::operator new(n); } catch (...) { return nullptr; }
}
void* operator new[](std::size_t n, const std::nothrow_t&) noexcept {
    try { return ::operator new[](n); } catch (...) { return nullptr; }
}
void operator delete(void* p, const std::nothrow_t&) noexcept { ::operator delete(p); }
void operator delete[](void* p, const std::nothrow_t&) noexcept { ::operator delete[](p); }
void* operator new(std::size_t n, std::align_val_t a, const std::nothrow_t&) noexcept {
    try { return ::operator new(n, a); } catch (...) { return nullptr; }
}
void* operator new[](std::size_t n, std::align_val_t a, const std::nothrow_t&) noexcept {
    try { return ::operator new[](n, a); } catch (...) { return nullptr; }
}
void operator delete(void* p, std::align_val_t a, const std::nothrow_t&) noexcept { ::operator delete(p, a); }
void operator delete[](void* p, std::align_val_t a, const std::nothrow_t&) noexcept { ::operator delete[](p, a); }
#endif

namespace {
using Vec = std::vector<double>;
using Clock = std::chrono::steady_clock;

struct Case {
    const char* name;
    int d, h, layers, heads, kv_heads, vocab, prefix, tokens;
    bool untied;
};

// The same deterministic original fixture is created by every binary. No
// tokenizer, external weight file, generation randomness, or model download.
struct Random {
    std::uint32_t state = 20261228u;
    std::uint32_t next() {
        state = 1664525u * state + 1013904223u;
        return state;
    }
    float signed_unit() {
        return static_cast<float>(static_cast<int>((next() >> 8) % 2001u) - 1000) / 1000.0f;
    }
};

Tensor weights(int rows, int cols, Random& rng, float scale, float offset = 0.0f) {
    Tensor out(static_cast<std::size_t>(rows), static_cast<std::size_t>(cols));
    for (float& x : out.data) x = offset + scale * rng.signed_unit();
    return out;
}

LLaMAModel make_model(const Case& c) {
    LLaMAModel model;
    model.config = {c.d, c.h, c.layers, c.heads, c.kv_heads, c.vocab, c.prefix + c.tokens};
    Random random;
    const int kv = c.d / c.heads * c.kv_heads;
    const float dscale = 0.75f / std::sqrt(static_cast<float>(c.d));
    const float hscale = 0.75f / std::sqrt(static_cast<float>(c.h));
    model.token_embedding_table = weights(c.vocab, c.d, random, 0.4f);
    if (c.untied) model.classifier = weights(c.vocab, c.d, random, dscale);
    model.final_norm_w = weights(1, c.d, random, 0.05f, 1.0f);
    model.layers.reserve(c.layers);
    model.caches.reserve(c.layers);
    for (int i = 0; i < c.layers; ++i) {
        TransformerBlockWeights w;
        w.attn_norm_w = weights(1, c.d, random, 0.05f, 1.0f);
        w.w_q = weights(c.d, c.d, random, dscale);
        w.w_k = weights(c.d, kv, random, dscale);
        w.w_v = weights(c.d, kv, random, dscale);
        w.w_o = weights(c.d, c.d, random, dscale);
        w.ffn_norm_w = weights(1, c.d, random, 0.05f, 1.0f);
        w.w_gate = weights(c.d, c.h, random, dscale);
        w.w_up = weights(c.d, c.h, random, dscale);
        w.w_down = weights(c.h, c.d, random, hscale);
        model.layers.push_back(std::move(w));
        model.caches.emplace_back(c.prefix + c.tokens, kv);
    }
    return model;
}

std::vector<int> make_tokens(const Case& c) {
    Random rng{0x351cf459u};
    std::vector<int> ids(static_cast<std::size_t>(c.prefix + c.tokens));
    for (int& id : ids) id = 3 + static_cast<int>(rng.next() % static_cast<std::uint32_t>(c.vocab - 3));
    return ids;
}

// Independent double-precision reference for a whole causal Transformer step.
// It uses no engine ops and preserves its own KV state. Prefix logits need
// not be computed by the reference because they cannot affect later caches.
Vec norm(const Vec& x, const Tensor& w) {
    double sum = 0.0;
    for (double v : x) sum += v * v;
    const double rms = std::sqrt(sum / x.size() + static_cast<double>(1e-5f));
    Vec out(x.size());
    for (std::size_t j = 0; j < x.size(); ++j) out[j] = x[j] / rms * w.data[j];
    return out;
}

Vec linear(const Vec& x, const Tensor& w) {
    Vec out(w.cols, 0.0);
    for (std::size_t i = 0; i < x.size(); ++i)
        for (std::size_t j = 0; j < w.cols; ++j)
            out[j] += x[i] * w.data[i * w.cols + j];
    return out;
}

void residual(Vec& x, const Vec& y) {
    for (std::size_t i = 0; i < x.size(); ++i) x[i] += y[i];
}

void rope_reference(Vec& x, std::size_t width, std::size_t pos) {
    for (std::size_t off = 0; off < x.size(); off += width) {
        for (std::size_t j = 0; j < width; j += 2) {
            const double angle = static_cast<double>(pos) / std::pow(10000.0, static_cast<double>(j) / width);
            const double a = x[off + j], b = x[off + j + 1];
            x[off + j] = a * std::cos(angle) - b * std::sin(angle);
            x[off + j + 1] = a * std::sin(angle) + b * std::cos(angle);
        }
    }
}

struct RefLayer { Vec k, v; };

class Reference {
public:
    explicit Reference(const LLaMAModel& model)
        : model_(model), d_(model.config.dim), head_(d_ / model.config.n_heads),
          kv_(head_ * model.config.n_kv_heads), group_(model.config.n_heads / model.config.n_kv_heads) {
        const std::size_t amount = static_cast<std::size_t>(model.config.seq_len) * kv_;
        layers_.resize(model.layers.size());
        for (auto& layer : layers_) {
            layer.k.resize(amount);
            layer.v.resize(amount);
        }
    }

    Vec step(int token, std::size_t pos, bool logits_needed) {
        Vec x(d_);
        for (std::size_t j = 0; j < d_; ++j)
            x[j] = model_.token_embedding_table.data[static_cast<std::size_t>(token) * d_ + j];
        const double scale = 1.0 / std::sqrt(static_cast<double>(head_));
        for (std::size_t layer = 0; layer < layers_.size(); ++layer) {
            const auto& w = model_.layers[layer];
            auto& cache = layers_[layer];
            const Vec n = norm(x, w.attn_norm_w);
            Vec q = linear(n, w.w_q), k = linear(n, w.w_k), v = linear(n, w.w_v);
            rope_reference(q, head_, pos);
            rope_reference(k, head_, pos);
            for (std::size_t j = 0; j < kv_; ++j) {
                cache.k[pos * kv_ + j] = k[j];
                cache.v[pos * kv_ + j] = v[j];
            }
            Vec attention(d_, 0.0), scores(pos + 1);
            for (std::size_t h = 0; h < d_ / head_; ++h) {
                const std::size_t qoff = h * head_, koff = (h / group_) * head_;
                double maximum = -std::numeric_limits<double>::infinity();
                for (std::size_t p = 0; p <= pos; ++p) {
                    double dot = 0.0;
                    for (std::size_t j = 0; j < head_; ++j)
                        dot += q[qoff + j] * cache.k[p * kv_ + koff + j];
                    scores[p] = dot * scale;
                    maximum = std::max(maximum, scores[p]);
                }
                double total = 0.0;
                for (double& s : scores) { s = std::exp(s - maximum); total += s; }
                for (std::size_t j = 0; j < head_; ++j) {
                    double value = 0.0;
                    for (std::size_t p = 0; p <= pos; ++p)
                        value += scores[p] / total * cache.v[p * kv_ + koff + j];
                    attention[qoff + j] = value;
                }
            }
            residual(x, linear(attention, w.w_o));
            const Vec ffn_n = norm(x, w.ffn_norm_w);
            Vec gate = linear(ffn_n, w.w_gate);
            const Vec up = linear(ffn_n, w.w_up);
            for (std::size_t j = 0; j < gate.size(); ++j)
                gate[j] = (gate[j] / (1.0 + std::exp(-gate[j]))) * up[j];
            residual(x, linear(gate, w.w_down));
        }
        if (!logits_needed) return {};
        const Vec n = norm(x, model_.final_norm_w);
        const Tensor& w = model_.classifier.data.empty() ? model_.token_embedding_table : model_.classifier;
        Vec out(w.rows, 0.0);
        for (std::size_t i = 0; i < w.rows; ++i)
            for (std::size_t j = 0; j < d_; ++j)
                out[i] += n[j] * w.data[i * d_ + j];
        return out;
    }

private:
    const LLaMAModel& model_;
    std::size_t d_, head_, kv_, group_;
    std::vector<RefLayer> layers_;
};

double check_logits(const Tensor& got, const Vec& expected) {
    if (got.rows != 1 || got.cols != expected.size() || got.data.size() != expected.size())
        throw std::runtime_error("logit shape differs from reference");
    double maximum = 0.0;
    for (std::size_t j = 0; j < expected.size(); ++j) {
        const double actual = got.data[j], want = expected[j], error = std::abs(actual - want);
        if (!std::isfinite(actual) || !std::isfinite(want) || error > 1e-4 + 2e-4 * std::abs(want))
            throw std::runtime_error("full decode reference mismatch at logit " + std::to_string(j));
        maximum = std::max(maximum, error);
    }
    return maximum;
}

void prefill(LLaMAModel& m, const std::vector<int>& ids, int prefix, Tensor& logits) {
    // The first position starts a fresh sequence in both the baseline and
    // candidate. This cost is excluded from decode timing/allocation stats.
    for (int p = 0; p < prefix; ++p) forward(m, ids[p], static_cast<std::size_t>(p), logits);
}

void decode(LLaMAModel& m, const std::vector<int>& ids, const Case& c, Tensor& logits) {
    for (int p = c.prefix; p < c.prefix + c.tokens; ++p)
        forward(m, ids[p], static_cast<std::size_t>(p), logits);
}

double checksum_weight(std::size_t step, std::size_t id) {
    return static_cast<double>(1 + step % 7) * static_cast<double>(1 + id % 13);
}

void run_case(const Case& c, int repeats) {
    LLaMAModel model = make_model(c);
    const auto ids = make_tokens(c);
    Tensor logits(1, c.vocab);
    Reference reference(model);
    std::vector<Vec> expected;
    expected.reserve(c.tokens);
    for (std::size_t pos = 0; pos < ids.size(); ++pos) {
        const bool emit = pos >= static_cast<std::size_t>(c.prefix);
        auto row = reference.step(ids[pos], pos, emit);
        if (emit) expected.push_back(std::move(row));
    }

    // Independent numerical checks precede timing. Verify every element of
    // every decode logit, and produce weighted checksums of the full sequence.
    prefill(model, ids, c.prefix, logits);
    double max_error = 0.0, checksum = 0.0, reference_checksum = 0.0;
    for (int i = 0; i < c.tokens; ++i) {
        const auto pos = static_cast<std::size_t>(c.prefix + i);
        forward(model, ids[pos], pos, logits);
        max_error = std::max(max_error, check_logits(logits, expected[i]));
        for (std::size_t j = 0; j < logits.data.size(); ++j) {
            const double w = checksum_weight(i, j);
            checksum += static_cast<double>(logits.data[j]) * w;
            reference_checksum += expected[i][j] * w;
        }
    }
    for (int i = 0; i < 2; ++i) {
        prefill(model, ids, c.prefix, logits);
        decode(model, ids, c, logits);
        max_error = std::max(max_error, check_logits(logits, expected.back()));
    }

#ifdef MINI_LLAMA_BENCH_COUNT_ALLOCATIONS
    std::uint64_t min_calls = std::numeric_limits<std::uint64_t>::max(), max_calls = 0;
    std::uint64_t min_bytes = std::numeric_limits<std::uint64_t>::max(), max_bytes = 0;
#else
    std::vector<double> times;
    times.reserve(repeats);
#endif
    for (int r = 0; r < repeats; ++r) {
        prefill(model, ids, c.prefix, logits);
#ifdef MINI_LLAMA_BENCH_COUNT_ALLOCATIONS
        decode_allocation_measurement::Region region;
        decode(model, ids, c, logits);
        const auto count = region.finish();
        if (count.overflow) throw std::runtime_error("allocation counter overflow");
        min_calls = std::min(min_calls, count.calls); max_calls = std::max(max_calls, count.calls);
        min_bytes = std::min(min_bytes, count.requested_bytes); max_bytes = std::max(max_bytes, count.requested_bytes);
#else
        const auto start = Clock::now();
        decode(model, ids, c, logits);
        const auto end = Clock::now();
        times.push_back(std::chrono::duration<double, std::milli>(end - start).count());
#endif
        max_error = std::max(max_error, check_logits(logits, expected.back()));
    }

#ifdef MINI_LLAMA_BENCH_COUNT_ALLOCATIONS
    std::cout << "alloc";
#else
    std::sort(times.begin(), times.end());
    const std::size_t middle = times.size() / 2;
    const double median = (times.size() % 2 == 1) ? times[middle] : (times[middle - 1] + times[middle]) / 2.0;
    if (median <= 0.0) throw std::runtime_error("clock resolution insufficient for decode timing");
    std::cout << "time";
#endif
    std::cout << ',' << c.name << ',' << c.d << ',' << c.h << ',' << c.layers << ',' << c.heads
              << ',' << c.kv_heads << ',' << c.vocab << ',' << c.prefix << ',' << c.tokens
              << ',' << (c.untied ? 1 : 0) << ',' << repeats << ',' << std::setprecision(12);
#ifdef MINI_LLAMA_BENCH_COUNT_ALLOCATIONS
    std::cout << ",,,," << min_calls << ',' << max_calls << ',' << min_bytes << ',' << max_bytes;
#else
    std::cout << median << ',' << times.front() << ',' << times.back() << ','
              << 1000.0 * c.tokens / median << ",,,,";
#endif
    std::cout << ',' << checksum << ',' << reference_checksum << ',' << max_error << '\n';
}

} // namespace

int main(int argc, char** argv) {
    try {
        int repeats = 5;
        if (argc > 2) throw std::invalid_argument("usage: bench_decode [repeats 1..30]");
        if (argc == 2) {
            const std::string_view arg(argv[1]);
            const auto parsed = std::from_chars(arg.data(), arg.data() + arg.size(), repeats);
            if (parsed.ec != std::errc{} || parsed.ptr != arg.data() + arg.size() || repeats < 1 || repeats > 30)
                throw std::invalid_argument("repeats must be an integer from 1 to 30");
        }
        const Case cases[] = {
            {"tiny_gqa", 32, 64, 2, 4, 2, 257, 16, 32, false},
            {"moderate_gqa_short", 288, 768, 2, 6, 2, 2048, 32, 16, false},
            {"moderate_gqa_long", 288, 768, 2, 6, 2, 2048, 192, 16, false},
            {"moderate_mha_untied", 288, 768, 2, 6, 6, 2048, 64, 16, true},
        };
        std::cout << "mode,case,dim,hidden,layers,heads,kv_heads,vocab,prefix_tokens,decode_tokens,untied,repeats,"
                     "median_ms,min_ms,max_ms,tokens_per_second,allocation_calls_min,allocation_calls_max,"
                     "allocation_requested_bytes_min,allocation_requested_bytes_max,checksum,reference_checksum,max_abs_error\n";
        for (const auto& c : cases) run_case(c, repeats);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "bench_decode: " << error.what() << '\n';
        return 1;
    }
}
