"""Shared fixtures.

The corpus is generated once per session and reused. Generation is fast (~0.5s) but it is not
free, and every test in the suite needs the same corpus — regenerating per test would make the
suite slow enough that it stops being run, which is the only way these assertions fail to do
their job.

`session` scope is safe here precisely because the corpus is immutable and deterministic: two
generations from the same seed are byte-identical, which `test_corpus_is_deterministic` proves
rather than assumes.
"""

from __future__ import annotations

import pytest

from xrecall_bench import questions
from xrecall_bench.corpus import generate

SEED = 1


@pytest.fixture(scope="session")
def corpus_dir(tmp_path_factory):
    return str(tmp_path_factory.mktemp("corpus"))


@pytest.fixture(scope="session")
def corpus(corpus_dir):
    return generate(seed=SEED, out_dir=corpus_dir)


@pytest.fixture(scope="session")
def qs(corpus):
    return questions.generate(corpus, seed=SEED)
