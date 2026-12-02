// Binary index files.
//
// Layout (little-endian):
//   "SPRS" u32 version u8 scoring f32 k1 f32 b f32 impact_scale
//   u32 num_docs   { u32 len, bytes id, u32 doc_len } * num_docs
//   u32 num_terms  { u32 len, bytes term, u32 df, f32 max_score,
//                    u32 num_blocks { u32 last_doc, u32 offset, u32 count, f32 max_score } *,
//                    u32 data_len, bytes data } * num_terms
#pragma once

#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "index.hpp"

namespace sparse {

inline constexpr char kMagic[4] = {'S', 'P', 'R', 'S'};
inline constexpr uint32_t kFormatVersion = 1;

namespace detail {

template <typename T>
void put(std::ostream& out, T v) {
    static_assert(std::is_trivially_copyable_v<T>);
    out.write(reinterpret_cast<const char*>(&v), sizeof(T));
}

inline void put_str(std::ostream& out, const std::string& s) {
    put<uint32_t>(out, static_cast<uint32_t>(s.size()));
    out.write(s.data(), static_cast<std::streamsize>(s.size()));
}

template <typename T>
T get(std::istream& in) {
    T v{};
    in.read(reinterpret_cast<char*>(&v), sizeof(T));
    if (!in) throw std::runtime_error("index file is truncated");
    return v;
}

inline std::string get_str(std::istream& in, uint32_t max_len = 1u << 20) {
    const auto n = get<uint32_t>(in);
    if (n > max_len) throw std::runtime_error("index file is corrupt (string too long)");
    std::string s(n, '\0');
    in.read(s.data(), n);
    if (!in) throw std::runtime_error("index file is truncated");
    return s;
}

}  // namespace detail

inline void save(const Index& idx, const std::string& path) {
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot write " + path);
    using detail::put;
    out.write(kMagic, 4);
    put<uint32_t>(out, kFormatVersion);
    put<uint8_t>(out, static_cast<uint8_t>(idx.scoring));
    put<float>(out, idx.bm25.k1);
    put<float>(out, idx.bm25.b);
    put<float>(out, idx.impact_scale);
    put<uint32_t>(out, static_cast<uint32_t>(idx.num_docs()));
    for (std::size_t d = 0; d < idx.num_docs(); ++d) {
        detail::put_str(out, idx.doc_ids[d]);
        put<uint32_t>(out, idx.doc_len[d]);
    }
    put<uint32_t>(out, static_cast<uint32_t>(idx.num_terms()));
    for (std::size_t t = 0; t < idx.num_terms(); ++t) {
        const auto& pl = idx.postings[t];
        detail::put_str(out, idx.terms[t]);
        put<uint32_t>(out, pl.df);
        put<float>(out, pl.max_score);
        put<uint32_t>(out, static_cast<uint32_t>(pl.blocks.size()));
        for (const auto& b : pl.blocks) {
            put<uint32_t>(out, b.last_doc);
            put<uint32_t>(out, b.offset);
            put<uint32_t>(out, b.count);
            put<float>(out, b.max_score);
        }
        put<uint32_t>(out, static_cast<uint32_t>(pl.data.size()));
        out.write(reinterpret_cast<const char*>(pl.data.data()), static_cast<std::streamsize>(pl.data.size()));
    }
    if (!out) throw std::runtime_error("error while writing " + path);
}

inline Index load(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path);
    using detail::get;
    char magic[4];
    in.read(magic, 4);
    if (!in || std::memcmp(magic, kMagic, 4) != 0) throw std::runtime_error(path + " is not a sparse-search index");
    if (const auto v = get<uint32_t>(in); v != kFormatVersion) {
        throw std::runtime_error("unsupported index version " + std::to_string(v));
    }
    Index idx;
    const auto scoring = get<uint8_t>(in);
    if (scoring > 1) throw std::runtime_error("index file is corrupt (scoring)");
    idx.scoring = static_cast<Scoring>(scoring);
    idx.bm25.k1 = get<float>(in);
    idx.bm25.b = get<float>(in);
    idx.impact_scale = get<float>(in);
    const auto num_docs = get<uint32_t>(in);
    idx.doc_ids.resize(num_docs);
    idx.doc_len.resize(num_docs);
    for (uint32_t d = 0; d < num_docs; ++d) {
        idx.doc_ids[d] = detail::get_str(in);
        idx.doc_len[d] = get<uint32_t>(in);
    }
    const auto num_terms = get<uint32_t>(in);
    idx.terms.resize(num_terms);
    idx.postings.resize(num_terms);
    for (uint32_t t = 0; t < num_terms; ++t) {
        auto& pl = idx.postings[t];
        idx.terms[t] = detail::get_str(in);
        pl.df = get<uint32_t>(in);
        pl.max_score = get<float>(in);
        const auto nb = get<uint32_t>(in);
        if (nb > num_docs / kBlockSize + 1) throw std::runtime_error("index file is corrupt (blocks)");
        pl.blocks.resize(nb);
        for (auto& b : pl.blocks) {
            b.last_doc = get<uint32_t>(in);
            b.offset = get<uint32_t>(in);
            b.count = get<uint32_t>(in);
            b.max_score = get<float>(in);
            if (b.count == 0 || b.count > kBlockSize) throw std::runtime_error("index file is corrupt (block size)");
        }
        const auto n = get<uint32_t>(in);
        if (n > 10u * kBlockSize * nb) throw std::runtime_error("index file is corrupt (postings)");
        pl.data.resize(n);
        in.read(reinterpret_cast<char*>(pl.data.data()), n);
        if (!in) throw std::runtime_error("index file is truncated");
    }
    idx.finalize();
    return idx;
}

}  // namespace sparse
