// A small, fast tokenizer: lowercase ASCII, split on anything that is not a letter or
// digit, keep UTF-8 multi-byte sequences inside words, optionally drop stopwords.
#pragma once

#include <algorithm>
#include <array>
#include <string>
#include <string_view>
#include <vector>

namespace sparse {

inline bool is_stopword(std::string_view w) {
    // A short English list (Lucene's default), kept sorted for binary search.
    static constexpr std::array<std::string_view, 33> kStop = {
        "a",    "an",   "and",  "are",   "as",   "at",   "be",   "but",  "by",
        "for",  "if",   "in",   "into",  "is",   "it",   "no",   "not",  "of",
        "on",   "or",   "such", "that",  "the",  "their", "then", "there", "these",
        "they", "this", "to",   "was",   "will", "with"};
    return std::binary_search(kStop.begin(), kStop.end(), w);
}

inline std::vector<std::string> tokenize(std::string_view text, bool drop_stopwords = true) {
    std::vector<std::string> out;
    std::string cur;
    auto flush = [&] {
        if (!cur.empty() && !(drop_stopwords && is_stopword(cur))) out.push_back(cur);
        cur.clear();
    };
    for (const char ch : text) {
        const auto c = static_cast<unsigned char>(ch);
        if (c >= 0x80) {
            cur.push_back(ch);  // part of a UTF-8 sequence
        } else if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')) {
            cur.push_back(ch);
        } else if (c >= 'A' && c <= 'Z') {
            cur.push_back(static_cast<char>(c - 'A' + 'a'));
        } else {
            flush();
        }
    }
    flush();
    return out;
}

}  // namespace sparse
