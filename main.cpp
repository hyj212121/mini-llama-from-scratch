#include "loader.h"
#include "tokenizer.h"

#include <charconv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <optional>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

#ifdef _WIN32
#include <cstdio>
#include <fcntl.h>
#include <io.h>
#endif

#ifndef MINI_LLAMA_VERSION
#define MINI_LLAMA_VERSION "0.1.0"
#endif

namespace {

struct Options {
    std::string model = "stories15M.bin";
    std::string tokenizer = "tokenizer.bin";
    std::string prompt = "One day, a little dog";
    std::size_t max_tokens = 80;
    std::size_t max_model_bytes = std::size_t{1} << 30;
    double temperature = 0.0;
    std::uint64_t seed = 0;
    std::optional<int> bos = 1;
    std::optional<int> eos = 2;
    bool dummy_prefix = false;
    bool help = false;
    bool version = false;
};

void print_help() {
    std::cout
        << "mini_llama " MINI_LLAMA_VERSION " - CPU inference with legacy LLaMA checkpoints\n"
        << "Usage: mini_llama [OPTIONS]\n\n"
        << "  --model FILE          Legacy float32 model (default: stories15M.bin)\n"
        << "  --tokenizer FILE      Legacy tokenizer (default: tokenizer.bin)\n"
        << "  --prompt TEXT         Input prompt (default: One day, a little dog)\n"
        << "  --max-tokens N        Maximum new tokens, excluding prompt/EOS (default: 80)\n"
        << "  --temperature T       Nonnegative sampling temperature; 0 = greedy (default: 0)\n"
        << "  --seed N              Sampling seed, unsigned 64-bit (default: 0)\n"
        << "  --dummy-prefix        Explicitly prepend the legacy tokenizer's dummy space\n"
        << "  --bos-id ID           Beginning-of-sequence token (default: 1)\n"
        << "  --no-bos              Do not prepend a beginning-of-sequence token\n"
        << "  --eos-id ID           End-of-sequence token (default: 2)\n"
        << "  --no-eos              Do not stop on an end-of-sequence token\n"
        << "  --max-model-bytes N   Maximum planned model allocation (default: 1073741824)\n"
        << "  -h, --help            Show this help without loading a model\n"
        << "  --version             Show the program version without loading a model\n\n"
        << "Generated continuation bytes are written to stdout; diagnostics and timing to stderr.\n"
        << "Only trusted local legacy checkpoints/tokenizers are supported; no files are downloaded.\n";
}

std::uint64_t parse_unsigned(std::string_view value, std::string_view option) {
    std::uint64_t result = 0;
    const auto parsed = std::from_chars(value.data(), value.data() + value.size(), result);
    if (value.empty() || parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size()) {
        throw std::invalid_argument(std::string(option) + " requires a nonnegative integer");
    }
    return result;
}

std::size_t parse_size(std::string_view value, std::string_view option) {
    const auto n = parse_unsigned(value, option);
    if (n > std::numeric_limits<std::size_t>::max()) {
        throw std::invalid_argument(std::string(option) + " is too large for this platform");
    }
    return static_cast<std::size_t>(n);
}

int parse_id(std::string_view value, std::string_view option) {
    const auto n = parse_unsigned(value, option);
    if (n > static_cast<std::uint64_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument(std::string(option) + " is too large");
    }
    return static_cast<int>(n);
}

double parse_temperature(std::string_view value) {
    // Some C++20 standard-library implementations lack floating-point
    // from_chars. A classic-locale stream keeps decimal parsing portable and
    // independent of the user's locale, outside the inference hot path.
    if (value.empty() || value.front() == '+') {
        throw std::invalid_argument("--temperature requires a finite nonnegative number");
    }
    std::istringstream parser{std::string(value)};
    parser.imbue(std::locale::classic());
    double result = 0.0;
    parser >> std::noskipws >> result;
    if (!parser || parser.peek() != std::char_traits<char>::eof()
        || !std::isfinite(result) || result < 0.0) {
        throw std::invalid_argument("--temperature requires a finite nonnegative number");
    }
    return result;
}

Options parse_options(int argc, char** argv) {
    Options options;
    std::unordered_set<std::string> seen;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        const auto equal = arg.find('=');
        const std::string_view key = arg.substr(0, equal);
        auto canonical = std::string(key == "-h" ? "--help" : key);
        if (!seen.insert(canonical).second) {
            throw std::invalid_argument("duplicate option: " + canonical);
        }
        const auto require_value = [&]() -> std::string_view {
            if (equal != std::string_view::npos) {
                return arg.substr(equal + 1);
            }
            if (++i == argc) {
                throw std::invalid_argument("missing value for " + canonical);
            }
            return argv[i];
        };
        const auto require_flag = [&]() {
            if (equal != std::string_view::npos) {
                throw std::invalid_argument(canonical + " does not take a value");
            }
        };
        if (key == "--help" || key == "-h") {
            require_flag();
            options.help = true;
        } else if (key == "--version") {
            require_flag();
            options.version = true;
        } else if (key == "--model") {
            options.model = require_value();
            if (options.model.empty()) throw std::invalid_argument("--model path is empty");
        } else if (key == "--tokenizer") {
            options.tokenizer = require_value();
            if (options.tokenizer.empty()) throw std::invalid_argument("--tokenizer path is empty");
        } else if (key == "--prompt") {
            options.prompt = require_value();
        } else if (key == "--max-tokens") {
            options.max_tokens = parse_size(require_value(), key);
        } else if (key == "--max-model-bytes") {
            options.max_model_bytes = parse_size(require_value(), key);
            if (options.max_model_bytes == 0) {
                throw std::invalid_argument("--max-model-bytes must be positive");
            }
        } else if (key == "--temperature") {
            options.temperature = parse_temperature(require_value());
        } else if (key == "--seed") {
            options.seed = parse_unsigned(require_value(), key);
        } else if (key == "--dummy-prefix") {
            require_flag();
            options.dummy_prefix = true;
        } else if (key == "--bos-id") {
            options.bos = parse_id(require_value(), key);
        } else if (key == "--eos-id") {
            options.eos = parse_id(require_value(), key);
        } else if (key == "--no-bos") {
            require_flag();
            options.bos.reset();
        } else if (key == "--no-eos") {
            require_flag();
            options.eos.reset();
        } else {
            throw std::invalid_argument("unknown option: " + canonical);
        }
    }
    if (seen.contains("--no-bos") && seen.contains("--bos-id")) {
        throw std::invalid_argument("--no-bos and --bos-id are mutually exclusive");
    }
    if (seen.contains("--no-eos") && seen.contains("--eos-id")) {
        throw std::invalid_argument("--no-eos and --eos-id are mutually exclusive");
    }
    return options;
}

int select_token(const Tensor& logits, double temperature, std::mt19937_64& rng) {
    if (logits.rows != 1 || logits.cols == 0 || logits.data.size() != logits.cols
        || logits.cols > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::runtime_error("invalid logit vector");
    }

    // First-index tie breaking makes greedy mode deterministic.
    float maximum = -std::numeric_limits<float>::infinity();
    std::size_t best = 0;
    for (std::size_t i = 0; i < logits.cols; ++i) {
        const float value = logits.data[i];
        if (!std::isfinite(value)) {
            throw std::runtime_error("model produced a nonfinite logit");
        }
        if (value > maximum) {
            maximum = value;
            best = i;
        }
    }
    if (temperature == 0.0) {
        return static_cast<int>(best);
    }

    // Stable sampling without materializing a second vocabulary-sized buffer.
    const auto weight = [maximum, temperature](float value) {
        return std::exp((static_cast<double>(value) - static_cast<double>(maximum)) / temperature);
    };
    double total = 0.0;
    for (float value : logits.data) {
        total += weight(value);
    }
    if (!std::isfinite(total) || total <= 0.0) {
        throw std::runtime_error("invalid sampling distribution");
    }
    // mt19937_64 has a specified bit stream. Convert its top 53 bits to [0,1)
    // rather than depending on a library-specific uniform_real_distribution.
    const double unit = static_cast<double>(rng() >> 11) * 0x1.0p-53;
    const double threshold = unit * total;
    double cumulative = 0.0;
    int last_positive = static_cast<int>(best);
    for (std::size_t i = 0; i < logits.cols; ++i) {
        const double w = weight(logits.data[i]);
        if (w > 0.0) {
            last_positive = static_cast<int>(i);
        }
        cumulative += w;
        if (w > 0.0 && threshold < cumulative) {
            return static_cast<int>(i);
        }
    }
    // Guard against rounding at the upper endpoint.
    return last_positive;
}

void validate_token(int id, int vocab_size, std::string_view label) {
    if (id < 0 || id >= vocab_size) {
        throw std::runtime_error(std::string(label) + " token ID is outside the model vocabulary");
    }
}

int generate(const Options& options) {
    LLaMAModel model{};
    if (!load_model(options.model, model, options.max_model_bytes)) {
        return 1;
    }
    Tokenizer tokenizer;
    if (!tokenizer.load(options.tokenizer, model.config.vocab_size)) {
        return 1;
    }
    if (options.bos) validate_token(*options.bos, model.config.vocab_size, "BOS");
    if (options.eos) validate_token(*options.eos, model.config.vocab_size, "EOS");

    auto prompt = tokenizer.encode(options.prompt, options.dummy_prefix);
    if (options.bos) prompt.insert(prompt.begin(), *options.bos);
    if (prompt.empty()) {
        throw std::runtime_error("empty token sequence: supply a prompt or enable BOS");
    }

    const auto context = static_cast<std::size_t>(model.config.seq_len);
    if (prompt.size() > context) {
        throw std::runtime_error("prompt exceeds the model context length");
    }
    for (int token : prompt) {
        validate_token(token, model.config.vocab_size, "prompt");
    }

    using Clock = std::chrono::steady_clock;
    Tensor logits(1, static_cast<std::size_t>(model.config.vocab_size));
    const auto prefill_start = Clock::now();
    for (std::size_t pos = 0; pos < prompt.size(); ++pos) {
        forward(model, prompt[pos], pos, logits);
    }
    const auto prefill_end = Clock::now();

    const std::size_t remaining = context - prompt.size();
    const std::size_t limit = options.max_tokens < remaining ? options.max_tokens : remaining;
    const char* stop = remaining < options.max_tokens ? "context_limit" : "max_tokens";
    std::mt19937_64 rng(options.seed);
#ifdef _WIN32
    // Prevent the C runtime from translating generated newlines to CRLF.
    if (_setmode(_fileno(stdout), _O_BINARY) == -1) {
        throw std::runtime_error("could not set binary output mode");
    }
#endif
    std::size_t generated = 0;
    for (std::size_t i = 0; i < limit; ++i) {
        const int next = select_token(logits, options.temperature, rng);
        if (options.eos && next == *options.eos) {
            stop = "eos";
            break;
        }
        // decode(int) returns the exact token bytes, including byte fallback.
        // Do not echo the prompt or count an unprinted EOS as generated text.
        const std::string piece = tokenizer.decode(next);
        std::cout.write(piece.data(), static_cast<std::streamsize>(piece.size()));
        std::cout.flush();
        if (!std::cout) {
            throw std::runtime_error("could not write generated output");
        }
        ++generated;
        if (i + 1 < limit) {
            forward(model, next, prompt.size() + i, logits);
        }
    }
    const auto generation_end = Clock::now();

    const double prefill_seconds = std::chrono::duration<double>(prefill_end - prefill_start).count();
    const double generation_seconds = std::chrono::duration<double>(generation_end - prefill_end).count();
    const double speed = generated > 0 && generation_seconds > 0.0
        ? static_cast<double>(generated) / generation_seconds : 0.0;
    std::cerr << std::fixed << std::setprecision(6)
              << "prefill_tokens=" << prompt.size()
              << " generated_tokens=" << generated
              << " stop_reason=" << stop
              << " prefill_seconds=" << prefill_seconds
              << " generation_seconds=" << generation_seconds
              << " generated_tokens_per_second=" << speed << '\n';
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    Options options;
    try {
        options = parse_options(argc, argv);
    } catch (const std::exception& error) {
        std::cerr << "mini_llama: " << error.what() << "\nRun mini_llama --help for usage.\n";
        return 2;
    }
    if (options.help) {
        print_help();
        return 0;
    }
    if (options.version) {
        std::cout << "mini_llama " MINI_LLAMA_VERSION "\n";
        return 0;
    }
    try {
        return generate(options);
    } catch (const std::exception& error) {
        std::cerr << "mini_llama: " << error.what() << '\n';
        return 1;
    }
}
