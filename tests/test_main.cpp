// Unit and property tests. No framework needed: each TEST registers itself.
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include "sparse/io.hpp"
#include "sparse/search.hpp"

namespace {

struct Test {
    const char* name;
    std::function<void()> fn;
};
std::vector<Test>& registry() {
    static std::vector<Test> r;
    return r;
}
struct Register {
    Register(const char* name, std::function<void()> fn) { registry().push_back({name, std::move(fn)}); }
};
int g_failures = 0;

#define TEST(name)                                     \
    void test_##name();                                \
    const Register reg_##name(#name, test_##name);     \
    void test_##name()

#define CHECK(cond)                                                                 \
    do {                                                                            \
        if (!(cond)) {                                                              \
            std::fprintf(stderr, "  %s:%d: CHECK(%s) failed\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                           \
        }                                                                           \
    } while (0)

#define CHECK_NEAR(a, b, eps) CHECK(std::fabs(double(a) - double(b)) <= (eps))

using namespace sparse;

TEST(vbyte_round_trip) {
    std::vector<uint8_t> buf;
    const std::vector<uint32_t> values = {0, 1, 127, 128, 255, 16383, 16384, 1u << 21, 0xFFFFFFFFu};
    for (auto v : values) vbyte_encode(v, buf);
    CHECK(buf.size() == 1 + 1 + 1 + 2 + 2 + 2 + 3 + 4 + 5);
    const uint8_t* p = buf.data();
    for (auto v : values) CHECK(vbyte_decode(p) == v);
    CHECK(p == buf.data() + buf.size());
}

TEST(tokenizer) {
    const auto t = tokenize("The Wind-Turbine's output, at 12 m/s, is RATED power!");
    const std::vector<std::string> want = {"wind", "turbine", "s", "output", "12", "m", "s", "rated", "power"};
    CHECK(t == want);
    CHECK(tokenize("Ørsted énergie").size() == 2);
    CHECK(tokenize("the and of", false).size() == 3);
    CHECK(tokenize("the and of").empty());
}

Index tiny_bm25() {
    IndexBuilder b(Scoring::BM25);
    b.add_text("d0", "wind power forecasting with neural networks");
    b.add_text("d1", "solar power forecasting for photovoltaic plants");
    b.add_text("d2", "heat pump wall controller protocol");
    b.add_text("d3", "wind wind wind offshore wind farm");
    b.add_text("d4", "graph neural networks for weather");
    return std::move(b).build();
}

TEST(bm25_scores_match_formula) {
    const Index idx = tiny_bm25();
    CHECK(idx.num_docs() == 5);
    const auto wind = *idx.term_id("wind");
    CHECK(idx.postings[wind].df == 2);
    // Lucene idf with N = 5, df = 2.
    CHECK_NEAR(idx.idf(wind), std::log(1.0 + (5 - 2 + 0.5) / (2 + 0.5)), 1e-6);
    const auto hits = search(idx, parse_query(idx, "wind"), 10, Algorithm::Exhaustive);
    CHECK(hits.size() == 2);
    CHECK(idx.doc_ids[hits[0].doc] == "d3");  // tf = 4 beats tf = 1
    // Recompute d3's score by hand.
    const double avg = idx.avg_len();
    const double k1 = 0.9, bb = 0.4, tf = 4, len = idx.doc_len[3];
    const double expect = idx.idf(wind) * tf * (k1 + 1) / (tf + k1 * (1 - bb + bb * len / avg));
    CHECK_NEAR(hits[0].score, expect, 1e-5);
}

TEST(multi_term_query_and_unknown_words) {
    const Index idx = tiny_bm25();
    const auto q = parse_query(idx, "neural power forecasting zebra");
    CHECK(q.size() == 3);  // zebra is not in the index
    const auto hits = search(idx, q, 2);
    CHECK(hits.size() == 2);
    CHECK(idx.doc_ids[hits[0].doc] == "d0");  // the only document with all three terms
    CHECK(search(idx, parse_query(idx, "zebra"), 10).empty());
    CHECK(search(idx, q, 0).empty());
}

TEST(impact_scoring_is_a_dot_product) {
    IndexBuilder b(Scoring::Impact);
    b.add_vector("a", {{"wind", 2.0f}, {"energy", 1.0f}});
    b.add_vector("b", {{"solar", 3.0f}, {"energy", 0.5f}});
    b.add_vector("c", {{"wind", 0.5f}, {"solar", 0.5f}, {"ignored", -1.0f}});
    const Index idx = std::move(b).build();
    CHECK(!idx.term_id("ignored").has_value() || idx.postings[*idx.term_id("ignored")].df == 0);
    const auto q = parse_query(idx, "wind:1.0 energy:2.0");
    CHECK(q.size() == 2);
    const auto hits = search(idx, q, 3);
    CHECK(hits.size() == 3);
    CHECK(idx.doc_ids[hits[0].doc] == "a");  // 2*1 + 1*2 = 4
    // Weights are 8-bit quantized against the max weight 3.0, so allow the rounding error.
    CHECK_NEAR(hits[0].score, 4.0, 3.0 / 255 * 3);
    CHECK_NEAR(hits[1].score, 1.0, 3.0 / 255 * 3);  // b: 0.5 * 2
}

TEST(cursor_skips_blocks) {
    IndexBuilder b(Scoring::BM25);
    for (int d = 0; d < 1000; ++d) b.add_text("d" + std::to_string(d), d % 3 == 0 ? "common rare" : "common");
    const Index idx = std::move(b).build();
    const auto& pl = idx.postings[*idx.term_id("common")];
    CHECK(pl.df == 1000);
    CHECK(pl.blocks.size() == (1000 + kBlockSize - 1) / kBlockSize);
    Cursor c(pl);
    c.next_geq(700);
    CHECK(c.doc() == 700);
    c.next();
    CHECK(c.doc() == 701);
    c.next_geq(999);
    CHECK(c.doc() == 999);
    c.next();
    CHECK(c.doc() == kEndDoc);
    Cursor r(idx.postings[*idx.term_id("rare")]);
    r.next_geq(500);
    CHECK(r.doc() == 501);
    CHECK(r.blocks_decoded() == 2);  // block 0, then straight to the block holding 501
}

// The core property: pruning never changes the result.
void check_algorithms_agree(Scoring scoring, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<int> len(1, 40);
    std::uniform_int_distribution<int> word_skew(0, 2);
    std::exponential_distribution<float> w(1.0f);
    IndexBuilder b(scoring);
    const int vocab = 300;
    for (int d = 0; d < 5000; ++d) {
        std::string text;
        std::vector<std::pair<std::string, float>> vec;
        const int n = len(rng);
        for (int i = 0; i < n; ++i) {
            // Skewed: low ids are much more frequent.
            int t = std::uniform_int_distribution<int>(0, vocab - 1)(rng);
            for (int s = word_skew(rng); s > 0; --s) t /= 3;
            const std::string word = "w" + std::to_string(t);
            text += word + " ";
            vec.emplace_back(word, w(rng));
        }
        if (scoring == Scoring::BM25) {
            b.add_text("d" + std::to_string(d), text);
        } else {
            b.add_vector("d" + std::to_string(d), vec);
        }
    }
    const Index idx = std::move(b).build();
    for (int qi = 0; qi < 300; ++qi) {
        std::string qtext;
        const int n = std::uniform_int_distribution<int>(1, 8)(rng);
        for (int i = 0; i < n; ++i) {
            qtext += "w" + std::to_string(std::uniform_int_distribution<int>(0, vocab - 1)(rng));
            if (scoring == Scoring::Impact) qtext += ":" + std::to_string(0.1f + w(rng));
            qtext += " ";
        }
        const auto q = parse_query(idx, qtext);
        for (std::size_t k : {1u, 10u, 100u}) {
            const auto ref = search(idx, q, k, Algorithm::Exhaustive);
            for (auto algo : {Algorithm::Wand, Algorithm::BlockMaxWand}) {
                SearchStats st;
                const auto got = search(idx, q, k, algo, &st);
                bool same = got.size() == ref.size();
                for (std::size_t i = 0; same && i < ref.size(); ++i) {
                    same = got[i].doc == ref[i].doc && got[i].score == ref[i].score;
                }
                if (!same) {
                    std::fprintf(stderr, "  %s k=%zu query `%s` differs from exhaustive\n", to_string(algo), k,
                                 qtext.c_str());
                }
                CHECK(same);
            }
        }
    }
}

TEST(wand_and_bmw_match_exhaustive_bm25) {
    check_algorithms_agree(Scoring::BM25, 1);
    check_algorithms_agree(Scoring::BM25, 2);
}

TEST(wand_and_bmw_match_exhaustive_impact) {
    check_algorithms_agree(Scoring::Impact, 3);
}

TEST(pruning_scores_fewer_documents) {
    IndexBuilder b(Scoring::BM25);
    std::mt19937_64 rng(7);
    for (int d = 0; d < 20000; ++d) {
        std::string text = "common filler ";
        if (d % 50 == 0) text += "rare ";
        if (std::uniform_int_distribution<int>(0, 3)(rng) == 0) text += "medium ";
        b.add_text("d" + std::to_string(d), text);
    }
    const Index idx = std::move(b).build();
    const auto q = parse_query(idx, "common rare medium");
    SearchStats ex, bmw;
    const auto r1 = search(idx, q, 10, Algorithm::Exhaustive, &ex);
    const auto r2 = search(idx, q, 10, Algorithm::BlockMaxWand, &bmw);
    CHECK(r1.size() == 10 && r2.size() == 10);
    CHECK(ex.docs_scored == 20000);
    CHECK(bmw.docs_scored * 10 < ex.docs_scored);
}

TEST(save_and_load) {
    const Index idx = tiny_bm25();
    const auto path = (std::filesystem::temp_directory_path() / "sparse_search_test.idx").string();
    save(idx, path);
    const Index back = load(path);
    std::filesystem::remove(path);
    CHECK(back.num_docs() == idx.num_docs());
    CHECK(back.terms == idx.terms);
    const auto q1 = parse_query(idx, "neural power");
    const auto q2 = parse_query(back, "neural power");
    const auto a = search(idx, q1, 5);
    const auto b = search(back, q2, 5);
    CHECK(a.size() == b.size());
    for (std::size_t i = 0; i < a.size() && i < b.size(); ++i) {
        CHECK(a[i].doc == b[i].doc);
        CHECK(a[i].score == b[i].score);
    }
}

TEST(load_rejects_garbage) {
    const auto path = (std::filesystem::temp_directory_path() / "sparse_search_bad.idx").string();
    {
        std::ofstream out(path, std::ios::binary);
        out << "not an index";
    }
    bool threw = false;
    try {
        (void)load(path);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    std::filesystem::remove(path);
    CHECK(threw);
}

}  // namespace

int main() {
    int failed_tests = 0;
    for (const auto& t : registry()) {
        const int before = g_failures;
        t.fn();
        const bool ok = g_failures == before;
        failed_tests += !ok;
        std::printf("%s %s\n", ok ? "ok  " : "FAIL", t.name);
    }
    std::printf("\n%zu tests, %d failed\n", registry().size(), failed_tests);
    return failed_tests == 0 ? 0 : 1;
}
