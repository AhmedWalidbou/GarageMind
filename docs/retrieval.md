[Back to the README](../README.md)

# Module 3: Experience-Based Reasoning (EBR-RAG)

Retrieves relevant repair cases from a curated bilingual knowledge base, so the diagnostic agent (Module 4) reasons over documented cases rather than over model priors alone. Three retrieval systems are benchmarked against each other under one shared harness.

## Protocol

- The knowledge base holds 20 curated repair cases (14 vehicle systems: DPF, EGR, PureTech timing, turbo, AL4 gearbox, MAF, glow plugs, injectors, CAN network faults). Each case is validated at load time: malformed DTC codes, missing fields or duplicate ids are rejected rather than silently indexed.
- Each case is flattened into two monolingual documents (fr, en), 40 in total. Mixed-language documents pull embeddings toward the middle of both languages; monolingual ones do not.
- The evaluation set holds 25 queries phrased as a mechanic or a customer would ask them, deliberately not reusing corpus wording, so metrics measure retrieval rather than string overlap. Five queries accept several cases, two are generic DTC questions.
- Hit@k counts a query as solved at k if at least one acceptable case id appears in the top-k unique cases; MRR uses the rank of the first relevant case. Results are deduplicated by case id, keeping the best-scoring language variant.
- One harness scores all three systems: they expose the same `retrieve(query, top_k)` interface, so protocol divergence between them is impossible by construction.
- Raw scores are never compared across systems. Cosine similarities, BM25 scores and RRF sums live on different scales; only ranks and rank-based metrics are compared.

## Systems

Dense retrieval. `intfloat/multilingual-e5-small` (384 dimensions) over an embedded Qdrant index, cosine distance on L2-normalized vectors. The e5 asymmetric prefixes (`query:` / `passage:`) are applied in a single place in the code, since forgetting them silently degrades retrieval. Search runs across all 40 documents with no language filter: the multilingual space maps FR and EN to the same region, verified empirically before the design was adopted.

BM25 baseline. `BM25Okapi` over the same 40 documents, tokenized with lowercasing, NFKD accent stripping and alphanumeric runs, so DTC codes survive as whole tokens. Following the Module 2 principle, the neural system is only worth its cost if it beats a classical one. BM25 has no cross-lingual ability by construction: a French query only matches French tokens plus language-independent anchors.

Hybrid RRF. Reciprocal Rank Fusion of both rankings, `1/(60 + rank)` summed per case. The constant is the standard value from the literature and is deliberately left untuned: tuning it on the 25-query set would turn the evaluation into training data. Fusion was implemented only after complementarity was measured, not assumed.

## Results (25 queries, top_k=5, index of 40 documents)

| System | Hit@1 | Hit@3 | Hit@5 | MRR | Latency mean/p95 (ms) |
|--------|-------|-------|-------|-----|------------------------|
| dense (e5-small) | 0.88 | 0.96 | 1.00 | 0.9280 | 24 / 28 |
| bm25 | 0.92 | 1.00 | 1.00 | 0.9600 | < 1 / < 1 |
| hybrid (RRF) | 1.00 | 1.00 | 1.00 | 1.0000 | 23 / 30 |

Per-language slices are symmetric for the hybrid system (1.00 on both the 18 French and the 7 English queries). Full protocol, per-query rankings and latencies are versioned in `results/retrieval_benchmark.json`.

## Findings

BM25 beats the dense retriever on this corpus, which contradicts the prediction registered before the run. The mechanism: workshop vocabulary is narrow (mechanics and cases share a few hundred terms), case texts are long enough to offer many matching opportunities, and DTC codes act as near-unique lexical anchors. Paraphrasing alone does not defeat lexical matching on this terrain. The dense retriever's two closest failures were a pure DTC question and a photo-finish separated by less than 0.001 in cosine similarity, both symptoms of the same cause: e5 similarities are heavily compressed on this corpus, so only ranks are meaningful, never absolute scores.

The fusion result is stronger than a simple union of successes. Three queries were solved at rank 1 by exactly one system, and the hybrid captured all three; but query q-023 was solved at rank 1 by neither system, and the hybrid solves it. Consensus across two independent rankings outranks a single confident vote: a case placed second by both systems scores 2/62, above a case placed first by one system only at 1/61. Fusion produces a result neither component produced, at the cost of fifteen lines of code and no measurable latency, since the dense embedding dominates and BM25 is free.

The perfect score is a limitation, not an achievement. Hit@1 of 1.00 on 25 queries means the evaluation set has reached its resolution limit: no further improvement to the retriever could be measured with it. Any next step on this module therefore starts by widening the corpus and the query set, not by tuning the retrievers. Three follow-ups are deliberately deferred until then: metadata filtering by brand and vehicle system, calibration of a "no relevant case" threshold (which the compressed cosine range currently makes unreliable), and an ablation on a larger embedding model.

## Reproducing

```bash
# Build the persistent Qdrant index from the knowledge base
python scripts/build_index.py

# Benchmark dense, BM25 and hybrid retrieval on the 25 evaluation queries
python scripts/evaluate_retrieval.py
```
