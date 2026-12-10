"""Hybrid retrieval: reciprocal rank fusion (RRF) of BM25 and vector rankings."""

from changesrequested.retrieval.base import Retriever, ScoredChunk, check_k

# The constant from Cormack, Clarke and Buettcher (2009), "Reciprocal Rank
# Fusion outperforms Condorcet and individual rank learning methods". It damps
# the weight of the very top ranks so one list cannot dominate the fusion.
RRF_K = 60

# How many results to pull from each underlying retriever before fusing. A
# chunk ranked just below k in both lists can outscore one ranked first in only
# one list, so fusing only the top k of each would miss it. 50 is several times
# the k used in Study A (5 and 8), and pulling deeper changes little because a
# rank-50 contribution (1/110) is already small. BM25 may return fewer.
CANDIDATE_DEPTH = 50


def rrf_scores(rankings: list[list[ScoredChunk]]) -> dict[int, float]:
    """Sum of 1 / (RRF_K + rank) over the rankings, rank 1-based, by chunk id."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking, start=1):
            scores[hit.chunk_id] = scores.get(hit.chunk_id, 0.0) + 1.0 / (RRF_K + rank)
    return scores


class HybridRetriever:
    """Fuses a lexical (BM25) and a dense (vector) retriever with RRF.

    Both must be built from the same index, so a chunk id names the same chunk
    in both. The score is the RRF score; ties break on the lower chunk id.
    """

    def __init__(self, lexical: Retriever, dense: Retriever) -> None:
        self.retrievers = [lexical, dense]

    def retrieve(self, query: str, k: int) -> list[ScoredChunk]:
        check_k(k)
        if k == 0 or not query.strip():
            return []
        depth = max(k, CANDIDATE_DEPTH)
        rankings = [r.retrieve(query, depth) for r in self.retrievers]
        chunks = {hit.chunk_id: hit.chunk for ranking in rankings for hit in ranking}
        scores = rrf_scores(rankings)
        order = sorted(scores, key=lambda chunk_id: (-scores[chunk_id], chunk_id))
        return [ScoredChunk(i, chunks[i], scores[i]) for i in order[:k]]
