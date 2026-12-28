#pragma once

#include <array>
#include <string>
#include <unordered_map>
#include <vector>

// The legacy llama2.c tokenizer.bin layout, not a general SentencePiece
// processor. Text is matched by UTF-8 code point, then by explicit byte
// fallback pieces, with deterministic score-ranked adjacent BPE merges.
class Tokenizer {
public:
    int vocab_size = 0;
    int max_token_length = 0; // maximum piece length in bytes
    std::vector<std::string> vocab;
    std::vector<float> vocab_scores;
    std::unordered_map<std::string, int> token_to_id;

    Tokenizer() { byte_token_ids_.fill(-1); }

    // Exact record count; transactional failure returns false. Reserved
    // IDs 0, 1 and 2 are not ordinary encoding candidates.
    bool load(const std::string& tokenizer_path, int vocab_size = 32000);

    // BOS/EOS and invalid IDs decode to an empty string. Byte fallback
    // pieces decode to their raw single byte (including NUL).
    std::string decode(int token_id) const;

    // Legacy dummy-prefix decoding: strip one leading ASCII space from an
    // ordinary piece immediately following BOS (ID 1).
    std::string decode(int token_id, int previous_token_id) const;

    // Existing API encodes without adding a space or BOS/EOS. Throws
    // std::runtime_error if a nonempty input is not representable or the
    // tokenizer was not loaded.
    std::vector<int> encode(const std::string& text) const;

    // Opt-in legacy dummy prefix for nonempty text; requires a space piece.
    // BOS/EOS remain the caller's responsibility.
    std::vector<int> encode(const std::string& text, bool add_dummy_prefix) const;

private:
    std::array<int, 256> byte_token_ids_;
};
