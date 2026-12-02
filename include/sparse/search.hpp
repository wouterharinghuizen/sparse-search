// Top-k retrieval: exhaustive document-at-a-time, WAND and Block-Max WAND.
//
// All three return exactly the same ranking. WAND (Broder et al., 2003) skips documents
// whose upper bound, the sum of each term's highest possible score, cannot beat the
// current k-th best score. Block-Max WAND (Ding & Suel, 2011) tightens that bound using
// the highest score inside the posting block that would contain the candidate.
#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <numeric>
#include <queue>
#include <string>
#include <string_view>
#include <vector>

#include "index.hpp"

namespace sparse {

struct Hit {
    uint32_t doc;
    float score;
};

struct QueryTerm {
    uint32_t term;
    float weight;
};

enum class Algorithm { Exhaustive, Wand, BlockMaxWand };

inline const char* to_string(Algorithm a) {
    switch (a) {
        case Algorithm::Exhaustive: return "exhaustive";
        case Algorithm::Wand: return "wand";
        case Algorithm::BlockMaxWand: return "bmw";
    }
    return "?";
}

struct SearchStats {
    std::size_t docs_scored = 0;
    std::size_t blocks_decoded = 0;
};

// Turns query text into weighted terms that exist in the index.
//
// BM25: tokenized text; a repeated word gets a higher weight.
// Impact: `term:weight term:weight ...` (e.g. a SPLADE query encoding), or plain words with weight 1.
inline std::vector<QueryTerm> parse_query(const Index& index, std::string_view text) {
    std::vector<std::pair<std::string, float>> raw;
    if (index.scoring == Scoring::Impact && text.find(':') != std::string_view::npos) {
        std::size_t i = 0;
        while (i < text.size()) {
            while (i < text.size() && (text[i] == ' ' || text[i] == '\t')) ++i;
            std::size_t j = i;
            while (j < text.size() && text[j] != ' ' && text[j] != '\t') ++j;
            const std::string_view tok = text.substr(i, j - i);
            const auto colon = tok.rfind(':');
            if (colon != std::string_view::npos && colon > 0) {
                // std::from_chars for float is not available everywhere yet; use stof.
                try {
                    raw.emplace_back(std::string(tok.substr(0, colon)), std::stof(std::string(tok.substr(colon + 1))));
                } catch (...) {
                }
            }
            i = j;
        }
    } else {
        for (auto& tok : tokenize(text)) raw.emplace_back(std::move(tok), 1.0f);
    }
    std::vector<QueryTerm> q;
    for (const auto& [word, weight] : raw) {
        const auto id = index.term_id(word);
        if (!id || weight <= 0) continue;
        auto it = std::find_if(q.begin(), q.end(), [&](const QueryTerm& t) { return t.term == *id; });
        if (it == q.end()) {
            q.push_back({*id, weight});
        } else {
            it->weight += weight;
        }
    }
    return q;
}

// Keeps the k best hits. Ties are broken by the lower document number, so every
// algorithm, which all visit documents in increasing order, agrees on the result.
class TopK {
public:
    explicit TopK(std::size_t k) : k_(k) {}

    float threshold() const {
        if (k_ == 0) return std::numeric_limits<float>::infinity();  // nothing can enter
        return heap_.size() < k_ ? -std::numeric_limits<float>::infinity() : heap_.top().score;
    }

    // Documents arrive in increasing order, so an equal score never displaces an earlier hit.
    void push(uint32_t doc, float score) {
        if (k_ == 0) return;
        if (heap_.size() < k_) {
            heap_.push({doc, score});
        } else if (score > heap_.top().score) {
            heap_.pop();
            heap_.push({doc, score});
        }
    }

    std::vector<Hit> sorted() && {
        std::vector<Hit> out;
        out.reserve(heap_.size());
        while (!heap_.empty()) {
            out.push_back(heap_.top());
            heap_.pop();
        }
        std::sort(out.begin(), out.end(), [](const Hit& a, const Hit& b) {
            return a.score != b.score ? a.score > b.score : a.doc < b.doc;
        });
        return out;
    }

private:
    struct Worse {
        // The top of the heap is the worst hit: lowest score, then highest doc.
        bool operator()(const Hit& a, const Hit& b) const {
            return a.score != b.score ? a.score > b.score : a.doc < b.doc;
        }
    };
    std::size_t k_;
    std::priority_queue<Hit, std::vector<Hit>, Worse> heap_;
};

namespace detail {

// Bounds are sums of floats in a different order than the real score, so they get a
// tiny margin; otherwise rounding could prune a document that belongs in the top k.
inline float inflate(float bound) { return bound * 1.0001f + 1e-6f; }

struct State {
    const Index& index;
    const std::vector<QueryTerm>& query;
    std::vector<Cursor> cursors;
    std::vector<float> max_contrib;  // weight * list max score
    SearchStats* stats;

    State(const Index& idx, const std::vector<QueryTerm>& q, SearchStats* s) : index(idx), query(q), stats(s) {
        cursors.reserve(q.size());
        for (const auto& t : q) {
            cursors.emplace_back(idx.postings[t.term]);
            max_contrib.push_back(t.weight * idx.postings[t.term].max_score);
        }
    }

    // Scores `doc` summing terms in query order, so every algorithm gets the same float.
    float score(uint32_t doc) const {
        float s = 0;
        for (std::size_t i = 0; i < cursors.size(); ++i) {
            if (cursors[i].doc() == doc) {
                s += query[i].weight * index.term_score(query[i].term, doc, cursors[i].value());
            }
        }
        if (stats) ++stats->docs_scored;
        return s;
    }

    void finish() {
        if (!stats) return;
        for (const auto& c : cursors) stats->blocks_decoded += c.blocks_decoded();
    }
};

inline void sort_by_doc(std::vector<std::size_t>& order, const std::vector<Cursor>& cursors) {
    // Insertion sort: after one step the order is almost sorted already.
    for (std::size_t i = 1; i < order.size(); ++i) {
        const std::size_t v = order[i];
        std::size_t j = i;
        while (j > 0 && cursors[order[j - 1]].doc() > cursors[v].doc()) {
            order[j] = order[j - 1];
            --j;
        }
        order[j] = v;
    }
}

}  // namespace detail

inline std::vector<Hit> search(const Index& index, const std::vector<QueryTerm>& query, std::size_t k,
                               Algorithm algo = Algorithm::BlockMaxWand, SearchStats* stats = nullptr) {
    detail::State st(index, query, stats);
    auto& cur = st.cursors;
    TopK top(k);
    std::vector<std::size_t> order(cur.size());
    std::iota(order.begin(), order.end(), 0);

    if (algo == Algorithm::Exhaustive) {
        for (;;) {
            uint32_t d = kEndDoc;
            for (const auto& c : cur) d = std::min(d, c.doc());
            if (d == kEndDoc) break;
            top.push(d, st.score(d));
            for (auto& c : cur) {
                if (c.doc() == d) c.next();
            }
        }
        st.finish();
        return std::move(top).sorted();
    }

    for (;;) {
        detail::sort_by_doc(order, cur);
        const float threshold = top.threshold();

        // Find the pivot: the first cursor where the summed upper bounds can beat the threshold.
        float acc = 0;
        std::size_t pivot = order.size();
        for (std::size_t p = 0; p < order.size(); ++p) {
            if (cur[order[p]].doc() == kEndDoc) break;
            acc += st.max_contrib[order[p]];
            if (detail::inflate(acc) > threshold) {
                pivot = p;
                break;
            }
        }
        if (pivot == order.size()) break;
        const uint32_t pivot_doc = cur[order[pivot]].doc();
        // Every cursor already at the pivot document takes part.
        while (pivot + 1 < order.size() && cur[order[pivot + 1]].doc() == pivot_doc) ++pivot;

        if (algo == Algorithm::BlockMaxWand) {
            float block_bound = 0;
            uint32_t next = kEndDoc;
            for (std::size_t p = 0; p <= pivot; ++p) {
                const auto [block_max, block_last] = cur[order[p]].shallow(pivot_doc);
                block_bound += query[order[p]].weight * block_max;
                if (block_last != kEndDoc) next = std::min(next, block_last + 1);
            }
            if (detail::inflate(block_bound) <= threshold) {
                // No document up to the end of the shortest current block can make it:
                // jump past it, but not past the next cursor that is not yet involved.
                if (pivot + 1 < order.size()) next = std::min(next, cur[order[pivot + 1]].doc());
                if (next <= pivot_doc) next = pivot_doc + 1;
                for (std::size_t p = 0; p <= pivot; ++p) cur[order[p]].next_geq(next);
                continue;
            }
        }

        if (cur[order[0]].doc() == pivot_doc) {
            top.push(pivot_doc, st.score(pivot_doc));
            for (std::size_t p = 0; p <= pivot; ++p) cur[order[p]].next();
        } else {
            // Documents before the pivot cannot reach the threshold: skip them.
            for (std::size_t p = 0; p < pivot; ++p) {
                if (cur[order[p]].doc() < pivot_doc) cur[order[p]].next_geq(pivot_doc);
            }
        }
    }
    st.finish();
    return std::move(top).sorted();
}

}  // namespace sparse
