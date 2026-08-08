"""Query decomposition for families 3, 4 and 7 — the multi-hop, temporal and synthesis families,
where the question must be broken into sub-queries before anything can retrieve.

Collect a few hundred decompositions from the teacher, then — if X-World's student is trained and
sitting there — SFT it on them. That is optional and it is the FIRST thing to cut if the schedule
slips (Part 12). But if it is done, a model trained in one project is running as a component of a
second one, which is a sentence with real weight in an interview.
"""


def decompose(question: str, *, backend: str = "teacher") -> list[str]:
    """Break a question into sub-queries. `backend` is "teacher" or "xworld_student"."""
    raise NotImplementedError


def collect_decompositions(questions, out_path: str) -> None:
    """Teacher decompositions -> SFT data for the X-World student."""
    raise NotImplementedError
