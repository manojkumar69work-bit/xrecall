# Transfer check — the ladder, zero-shot, on public BEIR sets

`python -u -m scripts.transfer`. Test qrels, judged queries only. No graph row: public corpora have no service graph, so the final stack is `plus_rerank`.

nDCG@10 (recall@20)

| config | scifact | nfcorpus | fiqa |
|---|---|---|---|
| `bm25` | 0.6144 (0.7895) | 0.2948 (0.1666) | 0.2100 (0.3250) |
| `dense_base` | 0.7127 (0.8730) | 0.3438 (0.2004) | 0.4035 (0.5429) |
| `dense_ft` | 0.6828 (0.8502) | 0.3336 (0.1920) | 0.3529 (0.4688) |
| `hybrid_rrf` | 0.6858 (0.8656) | 0.3479 (0.2037) | 0.3279 (0.4919) |
| `hybrid_rrf_ft` | 0.6810 (0.8482) | 0.3434 (0.2032) | 0.3116 (0.4662) |
| `plus_rerank` | 0.6110 (0.8532) | 0.3276 (0.2037) | 0.2922 (0.4709) |
| `plus_rerank_msmarco` | 0.6929 (0.8706) | 0.3474 (0.2039) | 0.3386 (0.4849) |

Fine-tune and final stack against the off-the-shelf rows:

- **scifact**: dense_ft − dense_base -0.0299; plus_rerank − hybrid_rrf -0.0748; distilled − MS MARCO -0.0819; best row `dense_base` (0.7127).
- **nfcorpus**: dense_ft − dense_base -0.0102; plus_rerank − hybrid_rrf -0.0203; distilled − MS MARCO -0.0198; best row `hybrid_rrf` (0.3479).
- **fiqa**: dense_ft − dense_base -0.0506; plus_rerank − hybrid_rrf -0.0357; distilled − MS MARCO -0.0464; best row `dense_base` (0.4035).

Truncated at 512 tokens (silently, by the encoder; passage side, by the cross-encoder):

- **scifact**: 8.78% of passages, 12.39% of rerank pairs
- **nfcorpus**: 9.08% of passages, 8.25% of rerank pairs
- **fiqa**: 4.19% of passages, 8.05% of rerank pairs
