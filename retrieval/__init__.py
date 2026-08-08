"""The retrieval stack: indexing, fusion, reranking, decomposition, answering.

Depends on torch and friends — deliberately kept out of `xrecall_bench`, which must import
without them so anyone can score their own retriever against the benchmark.
"""
