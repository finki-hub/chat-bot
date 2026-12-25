from dataclasses import dataclass
from typing import Final

# Replaying cited answers, 20 per kind kept every cited source that 30 did, and the
# reranker scores a third fewer passages, which is most of the search time.
_MIN_INITIAL_K: Final[int] = 20
# The spellings of a romanized question do not find the same passages equally well, so
# each still searches this deep.
_MIN_PER_VARIANT_K: Final[int] = 16


@dataclass(frozen=True, slots=True)
class RetrievalBudget:
    initial_k: int
    per_query_k: int


def retrieval_budget(
    requested_initial_k: int,
    *,
    variant_count: int = 1,
) -> RetrievalBudget:
    """Split the candidate budget across the query variants."""
    initial_k = max(requested_initial_k, _MIN_INITIAL_K)
    return RetrievalBudget(
        initial_k=initial_k,
        per_query_k=max(initial_k // variant_count + 1, _MIN_PER_VARIANT_K),
    )
