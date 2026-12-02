# sparse-search

[![CI](https://github.com/wouterharinghuizen/sparse-search/actions/workflows/ci.yml/badge.svg)](https://github.com/wouterharinghuizen/sparse-search/actions/workflows/ci.yml)
![C++20](https://img.shields.io/badge/C%2B%2B-20-blue)
![header-only](https://img.shields.io/badge/library-header--only-informational)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

A **header-only C++20 search engine for sparse retrieval**: a block-compressed inverted index with
**BM25** and **learned sparse (SPLADE-style) impact scoring**, and three top-k query algorithms
(exhaustive, **WAND** and **Block-Max WAND**) that are tested to return exactly the same rankings.

I built it after working on [conversational search with SPLADE](https://github.com/wouterharinghuizen/conversational-splade-search),
to understand what happens *below* the model: how a search engine finds the top 10 of a million documents
without scoring them all.

```console
$ sparse-search index examples/corpus.tsv demo.idx
indexed 12 documents, 111 terms, 131 postings in 1 ms -> demo.idx (2.0 KB postings)

$ sparse-search search demo.idx -k 3 "wind power forecast"
query: wind power forecast
   1. mixed-02                   4.0387
   2. energy-01                  2.3831
   3. ai-01                      1.6281
  3 hits, 5 documents scored, 0.003 ms (bmw)
```

## Benchmark

`sparse-search bench` generates a synthetic collection of **1 million documents** with a Zipf
vocabulary of 100k terms (~50M postings). It runs 1,000 queries of 2-6 terms with every algorithm,
and checks that all three return identical top-10 lists (documents **and** scores).

**BM25** (`sparse-search bench`)

| algorithm | QPS | mean latency | p99 latency | docs scored / query | speed-up |
|---|---:|---:|---:|---:|---:|
| exhaustive | 811 | 1.23 ms | 5.52 ms | 87,067 | 1.0× |
| WAND | 1,908 | 0.52 ms | 2.98 ms | 1,086 | 2.4× |
| **Block-Max WAND** | **2,051** | **0.49 ms** | 3.20 ms | **583** | **2.5×** |

**Learned sparse / impact scores** (`sparse-search bench --impact`)

| algorithm | QPS | mean latency | p99 latency | docs scored / query | speed-up |
|---|---:|---:|---:|---:|---:|
| exhaustive | 860 | 1.16 ms | 5.84 ms | 86,945 | 1.0× |
| WAND | 670 | 1.49 ms | 7.87 ms | 67,798 | 0.8× |
| **Block-Max WAND** | **1,283** | **0.78 ms** | 5.49 ms | **5,482** | **1.5×** |

*Single thread, Intel Core Ultra 7 155U (laptop), GCC 11 `-O3`, Ubuntu on WSL2. The index takes 126 MB,
2.6 bytes per posting.*

Two things stand out:

- **Pruning scores 150× fewer documents** for BM25, but the speed-up is "only" 2.5×. Most of the remaining time
  is spent decoding posting blocks, which every algorithm has to do for these short lists.
- **Plain WAND is slower than brute force on learned sparse weights.** Its per-term upper bounds are too loose
  when weights are spread out, so it pays the bookkeeping cost without skipping much. Block-Max WAND's
  per-block bounds fix that. This matches what research on learned sparse efficiency reports, e.g. Mackenzie et al.,
  *Wacky Weights in Learned Sparse Representations* (2021) and Mallia et al., *Faster Learned Sparse
  Retrieval with Guided Traversal* (SIGIR 2022).

The collection is synthetic, so absolute numbers on real data such as MS MARCO will differ.

## How it works

```mermaid
flowchart LR
    T[text or<br/>term:weight vectors] --> B[IndexBuilder]
    B --> P[posting lists<br/>blocks of 128]
    P --> |"VByte doc gaps + values<br/>last_doc, max_score per block"| F[(index file)]
    Q[query] --> C[Cursors]
    P --> C
    C --> E[exhaustive DAAT]
    C --> W[WAND<br/>list upper bounds]
    C --> M[Block-Max WAND<br/>block upper bounds]
    E & W & M --> K[top-k heap]
```

- **Index:** every term has a posting list of `(doc, value)` pairs in blocks of 128. Document gaps and values are
  **VByte-compressed**. Each block header stores its last document (to skip whole blocks without decoding them)
  and its highest score (for Block-Max WAND).
- **Scoring:** BM25 with Lucene's idf (`k1 = 0.9`, `b = 0.4`, Anserini's defaults), or a dot product of query and
  document weights quantized to 8 bits, the usual format for SPLADE indexes.
- **WAND** sorts cursors by their current document and finds the *pivot*: the first position where the summed
  upper bounds can beat the current 10th-best score. Every document before the pivot is skipped unseen.
- **Block-Max WAND** then checks the tighter bound from the blocks that *would* hold the pivot. It does this with
  shallow pointer moves, without decoding, and jumps past whole blocks when even that bound is too low.
- **Exactness:** all algorithms visit documents in order and sum term scores in query order, so they produce
  bit-identical floats. Upper bounds get a tiny margin so float rounding can never prune a winner. A property test
  checks thousands of random queries against exhaustive search.

## Usage

```console
# BM25: one document per line, id<TAB>text
sparse-search index corpus.tsv bm25.idx

# Learned sparse: id<TAB>term:weight term:weight ... (e.g. SPLADE output)
sparse-search index vectors.tsv splade.idx --impact
sparse-search search splade.idx "retrieval:1.0 sparse:0.8 search:0.3"

# Batch queries from stdin, TREC run format for trec_eval
sparse-search search bm25.idx -k 1000 --trec < queries.tsv > run.txt

sparse-search stats bm25.idx
sparse-search bench --docs 200000 --impact
```

As a library, add `include/` to your include path:

```cpp
#include "sparse/search.hpp"

sparse::IndexBuilder builder(sparse::Scoring::BM25);
builder.add_text("doc-1", "offshore wind power in the North Sea");
builder.add_text("doc-2", "solar power forecasting");
const sparse::Index index = std::move(builder).build();

const auto query = sparse::parse_query(index, "wind power");
for (const auto& hit : sparse::search(index, query, 10)) {
    std::printf("%s %.3f\n", index.doc_ids[hit.doc].c_str(), hit.score);
}
```

## Build

```console
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

CI builds with GCC, Clang, AppleClang and MSVC, and runs the tests under AddressSanitizer and UBSan.

## Limits

- The whole index is loaded into memory; there is no memory-mapping yet.
- Little-endian index files; no stemming; ASCII-only lowercasing.
- Single-threaded queries. Batch search parallelises trivially across queries, but that isn't built in.

## License

[MIT](LICENSE)
