from collections import defaultdict
from typing import Dict, Hashable, List, Tuple


def reciprocal_rank_fusion(
    rankings: Dict[str, List[Hashable]],
    weights: Dict[str, float] = None,
    k: int = 60,
) -> List[Tuple[Hashable, float, List[str]]]:
    """Weighted Reciprocal Rank Fusion.

    rankings: {"vector": [id, id, ...], "graph": [id, ...]}  (best first)
    returns:  [(id, fused_score, [names of the retrievers that found it])]
            best first. Ties are broken by id so results are deterministic.

    score(id) = sum over retrievers of  weight / (k + rank)   (rank starts at 1)
    Only ranks are used, so retrievers with different score scales mix fairly.
    """
    weights = weights or {}
    scores: Dict[Hashable, float] = defaultdict(float)
    origins: Dict[Hashable, List[str]] = defaultdict(list)

    for name, ids in rankings.items():
        weight = weights.get(name, 1.0)
        seen = set()
        for rank, item in enumerate(ids, start=1):
            if item in seen:                 # a retriever counts once per item
                continue
            seen.add(item)
            scores[item] += weight / (k + rank)
            origins[item].append(name)

    ordered = sorted(scores, key=lambda i: (-scores[i], str(i)))
    return [(i, scores[i], origins[i]) for i in ordered]