// The inverted index: block-compressed posting lists with per-block score bounds.
//
// Every term has a posting list of (document, value) pairs sorted by document. The
// value is the term frequency for BM25, or a quantized weight for learned sparse
// models such as SPLADE. Postings are stored in blocks of 128:
//
//   block = { last_doc, byte offset, count, max_score }
//   data  = VByte(doc gap), VByte(value), ...
//
// `last_doc` lets a cursor skip whole blocks without decoding them, and `max_score`
// is the upper bound used by Block-Max WAND.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "tokenizer.hpp"
#include "varint.hpp"

namespace sparse {

inline constexpr std::size_t kBlockSize = 128;
inline constexpr uint32_t kEndDoc = std::numeric_limits<uint32_t>::max();

enum class Scoring : uint8_t {
    BM25 = 0,    // classic lexical ranking over term frequencies
    Impact = 1,  // dot product of query and document weights (learned sparse, e.g. SPLADE)
};

// Anserini's defaults for passage retrieval.
struct Bm25Params {
    float k1 = 0.9f;
    float b = 0.4f;
};

struct Block {
    uint32_t last_doc = 0;
    uint32_t offset = 0;  // into PostingList::data
    uint32_t count = 0;
    float max_score = 0;  // highest term score in the block (query weight 1)
};

struct PostingList {
    uint32_t df = 0;
    float max_score = 0;  // highest term score in the whole list
    std::vector<Block> blocks;
    std::vector<uint8_t> data;
};

class Index {
public:
    Scoring scoring = Scoring::BM25;
    Bm25Params bm25{};
    float impact_scale = 1.0f;  // Impact: real weight = value * impact_scale

    std::vector<std::string> doc_ids;
    std::vector<uint32_t> doc_len;
    std::vector<std::string> terms;
    std::vector<PostingList> postings;

    std::size_t num_docs() const { return doc_ids.size(); }
    std::size_t num_terms() const { return terms.size(); }

    std::optional<uint32_t> term_id(std::string_view term) const {
        auto it = vocab_.find(std::string(term));
        if (it == vocab_.end()) return std::nullopt;
        return it->second;
    }

    // Score contribution of `term` for `doc` with a query weight of 1.
    float term_score(uint32_t term, uint32_t doc, uint32_t value) const {
        if (scoring == Scoring::Impact) return static_cast<float>(value) * impact_scale;
        const float tf = static_cast<float>(value);
        return idf_[term] * tf * (bm25.k1 + 1.0f) / (tf + norm_[doc]);
    }

    float idf(uint32_t term) const { return scoring == Scoring::BM25 ? idf_[term] : 1.0f; }

    std::size_t postings_bytes() const {
        std::size_t n = 0;
        for (const auto& p : postings) n += p.data.size() + p.blocks.size() * sizeof(Block);
        return n;
    }

    std::size_t num_postings() const {
        std::size_t n = 0;
        for (const auto& p : postings) n += p.df;
        return n;
    }

    // Rebuild the lookup tables after `terms`, `doc_len`, `postings` are filled in.
    void finalize() {
        vocab_.clear();
        vocab_.reserve(terms.size());
        for (uint32_t i = 0; i < terms.size(); ++i) vocab_.emplace(terms[i], i);
        const double n = static_cast<double>(num_docs());
        double total = 0;
        for (auto l : doc_len) total += l;
        avg_len_ = n > 0 ? total / n : 0;
        norm_.resize(doc_len.size());
        for (std::size_t d = 0; d < doc_len.size(); ++d) {
            const double rel = avg_len_ > 0 ? doc_len[d] / avg_len_ : 1.0;
            norm_[d] = static_cast<float>(bm25.k1 * (1.0 - bm25.b + bm25.b * rel));
        }
        idf_.resize(postings.size());
        for (std::size_t t = 0; t < postings.size(); ++t) {
            const double df = postings[t].df;
            // Lucene's BM25 idf: always positive.
            idf_[t] = static_cast<float>(std::log(1.0 + (n - df + 0.5) / (df + 0.5)));
        }
    }

    double avg_len() const { return avg_len_; }

private:
    std::unordered_map<std::string, uint32_t> vocab_;
    std::vector<float> idf_;
    std::vector<float> norm_;
    double avg_len_ = 0;
};

// Builds an Index from documents added in order. Document numbers are assigned 0, 1, 2...
class IndexBuilder {
public:
    explicit IndexBuilder(Scoring scoring, Bm25Params params = {}) : scoring_(scoring), params_(params) {}

    // BM25: tokenize `text` and count term frequencies.
    void add_text(std::string id, std::string_view text) {
        require(Scoring::BM25);
        const auto doc = static_cast<uint32_t>(doc_ids_.size());
        const auto tokens = tokenize(text);
        std::unordered_map<uint32_t, uint32_t> tf;
        for (const auto& tok : tokens) ++tf[intern(tok)];
        for (auto [term, count] : tf) raw_[term].emplace_back(doc, static_cast<float>(count));
        doc_ids_.push_back(std::move(id));
        doc_len_.push_back(static_cast<uint32_t>(tokens.size()));
    }

    // BM25 with pre-counted terms (used by the synthetic benchmark).
    void add_counts(std::string id, const std::vector<std::pair<uint32_t, uint32_t>>& term_counts,
                    uint32_t length) {
        require(Scoring::BM25);
        const auto doc = static_cast<uint32_t>(doc_ids_.size());
        for (auto [term, count] : term_counts) {
            if (term >= raw_.size()) {
                while (terms_.size() <= term) intern("t" + std::to_string(terms_.size()));
            }
            raw_[term].emplace_back(doc, static_cast<float>(count));
        }
        doc_ids_.push_back(std::move(id));
        doc_len_.push_back(length);
    }

    // Impact scoring: a weighted sparse vector, e.g. a SPLADE document expansion.
    // Weights <= 0 are ignored.
    void add_vector(std::string id, const std::vector<std::pair<std::string, float>>& weights) {
        require(Scoring::Impact);
        const auto doc = static_cast<uint32_t>(doc_ids_.size());
        std::unordered_map<uint32_t, float> acc;
        for (const auto& [term, w] : weights) {
            if (w > 0) acc[intern(term)] += w;
        }
        for (auto [term, w] : acc) {
            raw_[term].emplace_back(doc, w);
            max_weight_ = std::max(max_weight_, w);
        }
        doc_ids_.push_back(std::move(id));
        doc_len_.push_back(static_cast<uint32_t>(acc.size()));
    }

    std::size_t size() const { return doc_ids_.size(); }

    Index build() && {
        Index idx;
        idx.scoring = scoring_;
        idx.bm25 = params_;
        // Impact weights are quantized to 8 bits, the usual precision for learned sparse indexes.
        idx.impact_scale = scoring_ == Scoring::Impact && max_weight_ > 0 ? max_weight_ / 255.0f : 1.0f;
        idx.doc_ids = std::move(doc_ids_);
        idx.doc_len = std::move(doc_len_);
        idx.terms = std::move(terms_);
        idx.postings.resize(raw_.size());
        for (std::size_t t = 0; t < raw_.size(); ++t) {
            idx.postings[t].df = static_cast<uint32_t>(raw_[t].size());
        }
        for (auto& list : raw_) {
            for (auto& entry : list) {
                if (scoring_ == Scoring::Impact) {
                    entry.second = std::clamp(std::round(entry.second / idx.impact_scale), 1.0f, 255.0f);
                }
            }
        }
        // Collection statistics are needed for scores, so finalize before computing bounds.
        idx.finalize();
        for (uint32_t t = 0; t < raw_.size(); ++t) {
            encode(idx, t, raw_[t]);
            std::vector<std::pair<uint32_t, float>>().swap(raw_[t]);
        }
        return idx;
    }

private:
    void require(Scoring s) const {
        if (s != scoring_) throw std::logic_error("document type does not match the index scoring");
    }

    uint32_t intern(const std::string& term) {
        auto [it, inserted] = vocab_.try_emplace(term, static_cast<uint32_t>(terms_.size()));
        if (inserted) {
            terms_.push_back(term);
            raw_.emplace_back();
        }
        return it->second;
    }

    static void encode(Index& idx, uint32_t term, const std::vector<std::pair<uint32_t, float>>& list) {
        PostingList& pl = idx.postings[term];
        pl.df = static_cast<uint32_t>(list.size());
        uint32_t prev = 0;
        for (std::size_t start = 0; start < list.size(); start += kBlockSize) {
            const std::size_t end = std::min(list.size(), start + kBlockSize);
            Block blk;
            blk.offset = static_cast<uint32_t>(pl.data.size());
            blk.count = static_cast<uint32_t>(end - start);
            for (std::size_t i = start; i < end; ++i) {
                const uint32_t doc = list[i].first;
                const auto value = static_cast<uint32_t>(list[i].second);
                vbyte_encode(doc - prev, pl.data);
                vbyte_encode(value, pl.data);
                prev = doc;
                blk.max_score = std::max(blk.max_score, idx.term_score(term, doc, value));
            }
            blk.last_doc = prev;
            pl.max_score = std::max(pl.max_score, blk.max_score);
            pl.blocks.push_back(blk);
        }
    }

    Scoring scoring_;
    Bm25Params params_;
    float max_weight_ = 0;
    std::unordered_map<std::string, uint32_t> vocab_;
    std::vector<std::string> terms_;
    std::vector<std::string> doc_ids_;
    std::vector<uint32_t> doc_len_;
    std::vector<std::vector<std::pair<uint32_t, float>>> raw_;
};

// Iterates over one posting list, decoding a block at a time.
class Cursor {
public:
    explicit Cursor(const PostingList& list) : list_(&list) {
        if (list.blocks.empty()) {
            doc_ = kEndDoc;
        } else {
            load(0);
        }
    }

    uint32_t doc() const { return doc_; }
    uint32_t value() const { return vals_[pos_]; }

    void next() {
        if (doc_ == kEndDoc) return;
        if (++pos_ < count_) {
            doc_ = docs_[pos_];
        } else if (block_ + 1 < list_->blocks.size()) {
            load(block_ + 1);
        } else {
            doc_ = kEndDoc;
        }
    }

    // Move to the first posting with doc >= target.
    void next_geq(uint32_t target) {
        if (doc_ >= target) return;
        const auto& blocks = list_->blocks;
        if (blocks[block_].last_doc < target) {
            std::size_t b = block_ + 1;
            while (b < blocks.size() && blocks[b].last_doc < target) ++b;
            if (b == blocks.size()) {
                doc_ = kEndDoc;
                return;
            }
            load(b);
        }
        while (docs_[pos_] < target) ++pos_;
        doc_ = docs_[pos_];
    }

    // Block-Max WAND: the block that would hold `target`, without decoding it.
    // Returns {max score in that block, last doc in that block}; {0, kEndDoc} past the end.
    std::pair<float, uint32_t> shallow(uint32_t target) {
        const auto& blocks = list_->blocks;
        while (shallow_ < blocks.size() && blocks[shallow_].last_doc < target) ++shallow_;
        if (shallow_ == blocks.size()) return {0.0f, kEndDoc};
        return {blocks[shallow_].max_score, blocks[shallow_].last_doc};
    }

    std::size_t blocks_decoded() const { return decoded_; }

private:
    void load(std::size_t b) {
        const Block& blk = list_->blocks[b];
        const uint8_t* p = list_->data.data() + blk.offset;
        uint32_t prev = b == 0 ? 0 : list_->blocks[b - 1].last_doc;
        for (uint32_t i = 0; i < blk.count; ++i) {
            prev += vbyte_decode(p);
            docs_[i] = prev;
            vals_[i] = vbyte_decode(p);
        }
        block_ = b;
        shallow_ = std::max(shallow_, b);
        count_ = blk.count;
        pos_ = 0;
        doc_ = docs_[0];
        ++decoded_;
    }

    const PostingList* list_;
    std::size_t block_ = 0;
    std::size_t shallow_ = 0;
    uint32_t count_ = 0;
    uint32_t pos_ = 0;
    uint32_t doc_ = 0;
    std::size_t decoded_ = 0;
    uint32_t docs_[kBlockSize];
    uint32_t vals_[kBlockSize];
};

}  // namespace sparse
