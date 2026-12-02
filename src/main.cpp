// sparse-search: build, query and benchmark sparse inverted indexes.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "sparse/io.hpp"
#include "sparse/search.hpp"

namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

const char* kUsage = R"(sparse-search: a C++20 inverted index with BM25, learned sparse retrieval,
WAND and Block-Max WAND.

usage:
  sparse-search index <input.tsv> <output.idx> [--impact] [--k1 0.9] [--b 0.4]
      BM25:    one document per line: id<TAB>text
      --impact one document per line: id<TAB>term:weight term:weight ...  (e.g. SPLADE)

  sparse-search search <index.idx> [-k 10] [--algo bmw|wand|exhaustive] [--trec] [query ...]
      Without a query, reads one query per line from stdin (id<TAB>query with --trec).

  sparse-search stats <index.idx>

  sparse-search bench [--docs 1000000] [--vocab 100000] [--doc-len 60] [--queries 1000]
                      [-k 10] [--zipf 1.0] [--seed 42] [--skip-top 25] [--impact]
      Builds a synthetic Zipf-distributed collection, runs every algorithm on the same
      queries and checks that they return identical rankings. Query terms are drawn from
      the same distribution, minus the --skip-top most frequent (stopword-like) terms.
)";

struct Args {
    std::vector<std::string> positional;
    std::map<std::string, std::string> options;
    bool flag(const std::string& name) const { return options.count(name) > 0; }
    std::string get(const std::string& name, const std::string& def) const {
        auto it = options.find(name);
        return it == options.end() ? def : it->second;
    }
    double num(const std::string& name, double def) const {
        auto it = options.find(name);
        if (it == options.end()) return def;
        try {
            return std::stod(it->second);
        } catch (...) {
            throw std::runtime_error("--" + name + " needs a number, got `" + it->second + "`");
        }
    }
};

Args parse_args(int argc, char** argv, int start) {
    static const std::vector<std::string> kFlags = {"impact", "trec"};
    Args a;
    for (int i = start; i < argc; ++i) {
        std::string s = argv[i];
        if (s == "-k") s = "--k";
        if (s.rfind("--", 0) == 0 && s.size() > 2) {
            const std::string name = s.substr(2);
            if (std::find(kFlags.begin(), kFlags.end(), name) != kFlags.end()) {
                a.options[name] = "1";
            } else if (i + 1 < argc) {
                a.options[name] = argv[++i];
            } else {
                throw std::runtime_error("--" + name + " needs a value");
            }
        } else {
            a.positional.push_back(s);
        }
    }
    return a;
}

sparse::Algorithm parse_algo(const std::string& s) {
    if (s == "bmw" || s == "block-max-wand") return sparse::Algorithm::BlockMaxWand;
    if (s == "wand") return sparse::Algorithm::Wand;
    if (s == "exhaustive" || s == "daat") return sparse::Algorithm::Exhaustive;
    throw std::runtime_error("unknown algorithm `" + s + "` (bmw, wand, exhaustive)");
}

std::string human_bytes(double b) {
    const char* units[] = {"B", "KB", "MB", "GB"};
    int u = 0;
    while (b >= 1024 && u < 3) {
        b /= 1024;
        ++u;
    }
    char buf[32];
    std::snprintf(buf, sizeof buf, "%.1f %s", b, units[u]);
    return buf;
}

int cmd_index(const Args& a) {
    if (a.positional.size() != 2) throw std::runtime_error("usage: sparse-search index <input.tsv> <output.idx>");
    const bool impact = a.flag("impact");
    sparse::Bm25Params params{static_cast<float>(a.num("k1", 0.9)), static_cast<float>(a.num("b", 0.4))};
    sparse::IndexBuilder builder(impact ? sparse::Scoring::Impact : sparse::Scoring::BM25, params);
    std::ifstream in(a.positional[0]);
    if (!in) throw std::runtime_error("cannot open " + a.positional[0]);
    const auto t0 = Clock::now();
    std::string line;
    std::size_t lineno = 0;
    while (std::getline(in, line)) {
        ++lineno;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        const auto tab = line.find('\t');
        if (tab == std::string::npos) {
            std::cerr << "line " << lineno << ": no tab, skipped\n";
            continue;
        }
        std::string id = line.substr(0, tab);
        const std::string_view body(line.data() + tab + 1, line.size() - tab - 1);
        if (impact) {
            std::vector<std::pair<std::string, float>> weights;
            std::istringstream ss{std::string(body)};
            std::string tok;
            while (ss >> tok) {
                const auto colon = tok.rfind(':');
                if (colon == std::string::npos || colon == 0) continue;
                try {
                    weights.emplace_back(tok.substr(0, colon), std::stof(tok.substr(colon + 1)));
                } catch (...) {
                }
            }
            builder.add_vector(std::move(id), weights);
        } else {
            builder.add_text(std::move(id), body);
        }
    }
    const auto docs = builder.size();
    const sparse::Index idx = std::move(builder).build();
    sparse::save(idx, a.positional[1]);
    std::printf("indexed %zu documents, %zu terms, %zu postings in %.0f ms -> %s (%s postings)\n", docs,
                idx.num_terms(), idx.num_postings(), ms_since(t0), a.positional[1].c_str(),
                human_bytes(static_cast<double>(idx.postings_bytes())).c_str());
    return 0;
}

int cmd_search(const Args& a) {
    if (a.positional.empty()) throw std::runtime_error("usage: sparse-search search <index.idx> [query ...]");
    const sparse::Index idx = sparse::load(a.positional[0]);
    const auto k = static_cast<std::size_t>(a.num("k", 10));
    const auto algo = parse_algo(a.get("algo", "bmw"));
    const bool trec = a.flag("trec");

    auto run = [&](const std::string& qid, const std::string& text) {
        const auto q = sparse::parse_query(idx, text);
        sparse::SearchStats st;
        const auto t0 = Clock::now();
        const auto hits = sparse::search(idx, q, k, algo, &st);
        const double ms = ms_since(t0);
        if (trec) {
            for (std::size_t r = 0; r < hits.size(); ++r) {
                std::printf("%s Q0 %s %zu %.6f sparse-search\n", qid.c_str(), idx.doc_ids[hits[r].doc].c_str(), r + 1,
                            hits[r].score);
            }
            return;
        }
        std::printf("query: %s\n", text.c_str());
        if (q.empty()) std::printf("  (no query terms are in the index)\n");
        for (std::size_t r = 0; r < hits.size(); ++r) {
            std::printf("  %2zu. %-24s %8.4f\n", r + 1, idx.doc_ids[hits[r].doc].c_str(), hits[r].score);
        }
        std::printf("  %zu hits, %zu documents scored, %.3f ms (%s)\n\n", hits.size(), st.docs_scored, ms,
                    sparse::to_string(algo));
    };

    if (a.positional.size() > 1) {
        std::string text;
        for (std::size_t i = 1; i < a.positional.size(); ++i) text += (i > 1 ? " " : "") + a.positional[i];
        run("1", text);
        return 0;
    }
    std::string line;
    std::size_t n = 0;
    while (std::getline(std::cin, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        ++n;
        const auto tab = line.find('\t');
        if (trec && tab != std::string::npos) {
            run(line.substr(0, tab), line.substr(tab + 1));
        } else {
            run(std::to_string(n), line);
        }
    }
    return 0;
}

int cmd_stats(const Args& a) {
    if (a.positional.size() != 1) throw std::runtime_error("usage: sparse-search stats <index.idx>");
    const sparse::Index idx = sparse::load(a.positional[0]);
    const auto postings = idx.num_postings();
    std::printf("scoring        %s\n", idx.scoring == sparse::Scoring::BM25 ? "BM25" : "impact (learned sparse)");
    if (idx.scoring == sparse::Scoring::BM25) std::printf("bm25           k1=%.2f b=%.2f\n", idx.bm25.k1, idx.bm25.b);
    std::printf("documents      %zu (avg length %.1f)\n", idx.num_docs(), idx.avg_len());
    std::printf("terms          %zu\n", idx.num_terms());
    std::printf("postings       %zu\n", postings);
    std::printf("postings size  %s (%.2f bytes per posting)\n", human_bytes(double(idx.postings_bytes())).c_str(),
                postings ? double(idx.postings_bytes()) / double(postings) : 0.0);
    std::vector<uint32_t> order(idx.num_terms());
    for (uint32_t i = 0; i < order.size(); ++i) order[i] = i;
    const std::size_t top = std::min<std::size_t>(10, order.size());
    std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(top), order.end(),
                      [&](uint32_t x, uint32_t y) { return idx.postings[x].df > idx.postings[y].df; });
    std::printf("most frequent ");
    for (std::size_t i = 0; i < top; ++i) {
        std::printf(" %s(%u)", idx.terms[order[i]].c_str(), idx.postings[order[i]].df);
    }
    std::printf("\n");
    return 0;
}

// Samples ranks 0..n-1 with probability proportional to 1 / (rank + 1)^s.
class Zipf {
public:
    Zipf(std::size_t n, double s) : cdf_(n) {
        double sum = 0;
        for (std::size_t i = 0; i < n; ++i) cdf_[i] = (sum += 1.0 / std::pow(double(i + 1), s));
        for (auto& c : cdf_) c /= sum;
    }
    template <typename Rng>
    uint32_t operator()(Rng& rng) {
        const double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
        return static_cast<uint32_t>(std::lower_bound(cdf_.begin(), cdf_.end(), u) - cdf_.begin());
    }

private:
    std::vector<double> cdf_;
};

int cmd_bench(const Args& a) {
    const auto n_docs = static_cast<std::size_t>(a.num("docs", 1'000'000));
    const auto vocab = static_cast<std::size_t>(a.num("vocab", 100'000));
    const auto doc_len = static_cast<std::size_t>(a.num("doc-len", 60));
    const auto n_queries = static_cast<std::size_t>(a.num("queries", 1000));
    const auto k = static_cast<std::size_t>(a.num("k", 10));
    const double s = a.num("zipf", 1.0);
    const bool impact = a.flag("impact");
    const auto skip_top = static_cast<uint32_t>(a.num("skip-top", 25));
    std::mt19937_64 rng(static_cast<uint64_t>(a.num("seed", 42)));
    Zipf zipf(vocab, s);

    std::printf("synthetic collection: %zu docs, vocabulary %zu, ~%zu tokens/doc, Zipf s=%.2f, %s scoring\n", n_docs,
                vocab, doc_len, s, impact ? "impact" : "BM25");
    auto t0 = Clock::now();
    sparse::IndexBuilder builder(impact ? sparse::Scoring::Impact : sparse::Scoring::BM25);
    std::uniform_int_distribution<std::size_t> len_dist(doc_len / 2, doc_len + doc_len / 2);
    std::exponential_distribution<float> weight_dist(1.5f);
    std::map<uint32_t, uint32_t> counts;
    std::vector<std::pair<uint32_t, uint32_t>> tc;
    std::vector<std::pair<std::string, float>> vec;
    for (std::size_t d = 0; d < n_docs; ++d) {
        counts.clear();
        const std::size_t len = std::max<std::size_t>(1, len_dist(rng));
        for (std::size_t i = 0; i < len; ++i) ++counts[zipf(rng)];
        if (impact) {
            vec.clear();
            for (auto [t, c] : counts) vec.emplace_back("t" + std::to_string(t), weight_dist(rng) * float(c));
            builder.add_vector("d" + std::to_string(d), vec);
        } else {
            tc.assign(counts.begin(), counts.end());
            builder.add_counts("d" + std::to_string(d), tc, static_cast<uint32_t>(len));
        }
    }
    const sparse::Index idx = std::move(builder).build();
    const double build_ms = ms_since(t0);
    const auto postings = idx.num_postings();
    std::printf("built in %.1f s: %zu postings, %s (%.2f bytes per posting)\n\n", build_ms / 1000, postings,
                human_bytes(double(idx.postings_bytes())).c_str(), double(idx.postings_bytes()) / double(postings));

    // Queries of 2-6 terms, avoiding the most frequent (stopword-like) terms.
    std::vector<std::vector<sparse::QueryTerm>> queries;
    std::uniform_int_distribution<int> qlen(2, 6);
    for (std::size_t i = 0; i < n_queries; ++i) {
        std::vector<sparse::QueryTerm> q;
        const int n = qlen(rng);
        while (static_cast<int>(q.size()) < n) {
            const uint32_t rank = zipf(rng);
            if (rank < skip_top) continue;
            const auto id = idx.term_id("t" + std::to_string(rank));
            if (!id) continue;
            if (std::none_of(q.begin(), q.end(), [&](const auto& t) { return t.term == *id; })) {
                q.push_back({*id, impact ? 0.5f + weight_dist(rng) : 1.0f});
            }
        }
        queries.push_back(std::move(q));
    }

    std::vector<std::vector<sparse::Hit>> reference;
    std::printf("%-12s %10s %10s %10s %12s %14s %10s\n", "algorithm", "QPS", "mean ms", "p99 ms", "docs scored",
                "blocks decoded", "speed-up");
    double base_ms = 0;
    for (auto algo : {sparse::Algorithm::Exhaustive, sparse::Algorithm::Wand, sparse::Algorithm::BlockMaxWand}) {
        std::vector<double> lat;
        lat.reserve(queries.size());
        sparse::SearchStats st;
        std::size_t mismatches = 0;
        const auto start = Clock::now();
        for (std::size_t i = 0; i < queries.size(); ++i) {
            const auto q0 = Clock::now();
            auto hits = sparse::search(idx, queries[i], k, algo, &st);
            lat.push_back(ms_since(q0));
            if (algo == sparse::Algorithm::Exhaustive) {
                reference.push_back(std::move(hits));
            } else {
                const auto& ref = reference[i];
                bool same = ref.size() == hits.size();
                for (std::size_t r = 0; same && r < ref.size(); ++r) {
                    same = ref[r].doc == hits[r].doc && ref[r].score == hits[r].score;
                }
                mismatches += !same;
            }
        }
        const double total = ms_since(start);
        if (algo == sparse::Algorithm::Exhaustive) base_ms = total;
        std::sort(lat.begin(), lat.end());
        const double p99 = lat[std::min(lat.size() - 1, lat.size() * 99 / 100)];
        std::printf("%-12s %10.0f %10.3f %10.3f %12.0f %14.0f %9.1fx%s\n", sparse::to_string(algo),
                    double(queries.size()) / (total / 1000), total / double(queries.size()), p99,
                    double(st.docs_scored) / double(queries.size()), double(st.blocks_decoded) / double(queries.size()),
                    base_ms / total, mismatches ? "  RESULTS DIFFER" : "");
        if (mismatches) {
            std::fprintf(stderr, "%zu queries returned a different top-%zu than exhaustive search\n", mismatches, k);
            return 2;
        }
    }
    std::printf("\nall algorithms returned identical top-%zu rankings for %zu queries\n", k, queries.size());
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2 || std::string(argv[1]) == "-h" || std::string(argv[1]) == "--help") {
        std::fputs(kUsage, argc < 2 ? stderr : stdout);
        return argc < 2 ? 1 : 0;
    }
    const std::string cmd = argv[1];
    try {
        const Args a = parse_args(argc, argv, 2);
        if (cmd == "index") return cmd_index(a);
        if (cmd == "search") return cmd_search(a);
        if (cmd == "stats") return cmd_stats(a);
        if (cmd == "bench") return cmd_bench(a);
        std::fprintf(stderr, "unknown command `%s`\n\n%s", cmd.c_str(), kUsage);
        return 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
