"""Part 5 — contrastive fine-tune of the bi-encoder.

Base model: a small sentence-transformers-family bi-encoder, 33M-150M. Verify current
availability, licence and max sequence length yourself — the landscape moves monthly, and the
max_seq_length is what retrieval/index.py asserts chunks against.

Loss: MultipleNegativesRankingLoss (InfoNCE), in-batch negatives PLUS the mined ones.

BATCH SIZE IS A HYPERPARAMETER WITH TEETH. In-batch negatives mean a larger batch is a harder
task, and quality tracks batch size more than it tracks epochs. Gradient checkpointing, largest
batch that fits — this is one of the few places 16 GB genuinely limits the work, so it is the
candidate for the rented GPU session.

1-3 epochs, and WATCH DEV nDCG PER EPOCH, NOT LOSS. Contrastive loss falls smoothly well past
the point where retrieval quality peaked and began degrading (pitfall 10). Same lesson as
X-World's "validation loss diverged from task success", different loss function.

Catastrophic-forgetting check: run before and after on a public benchmark subset. If in-domain
gains cost 15 points on general retrieval, SAY SO — it is an honest and interesting finding
about domain-adapted embeddings, and hiding it is how you get caught.

Deliverable: results/embed_training.csv — per-epoch dev nDCG, in-domain delta, out-of-domain
delta, false-negative rate in mining, batch-size sensitivity.
"""

raise NotImplementedError
