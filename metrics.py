import numpy as np


def precision_at_k(recommended, relevant, k=10):
    """recommended: ordered list of item ids; relevant: set of item ids."""
    top_k = recommended[:k]
    return len(set(top_k) & relevant) / k


def recall_at_k(recommended, relevant, k=10):
    if not relevant:
        return 0.0
    top_k = recommended[:k]
    return len(set(top_k) & relevant) / len(relevant)


def ndcg_at_k(recommended, relevant, k=10):
    top_k = recommended[:k]
    dcg = sum(1 / np.log2(i + 2) for i, item in enumerate(top_k) if item in relevant)
    ideal_hits = min(len(relevant), k)
    idcg = sum(1 / np.log2(i + 2) for i in range(ideal_hits))
    return dcg / idcg if idcg > 0 else 0.0


def coverage(all_recommendations, catalogue_size):
    """all_recommendations: list of recommendation lists, one per user."""
    unique_items = {item for recs in all_recommendations for item in recs}
    return len(unique_items) / catalogue_size