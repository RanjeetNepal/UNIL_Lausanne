"""
Evaluation of the recommenders with MAP@K (the competition metric).

We loop over the users, take the top-K items with np.argsort and compare
them with the ground truth matrix.
"""

import numpy as np


def average_precision_at_k(top_k_items, relevant_row, k=10):
    """
    Average Precision@K for ONE user.

    top_k_items: the K recommended item ids, best first.
    relevant_row: the user's row of the ground truth matrix (1 = relevant).

    Each time a recommended item is relevant, we add the precision at that
    position. The sum is divided by min(number of relevant items, K).
    Unlike Precision@K, a hit at position 1 is worth more than a hit at position 10.
    """
    total_relevant_items = np.sum(relevant_row)
    if total_relevant_items == 0:
        return 0

    hits = 0
    score = 0
    for position, item in enumerate(top_k_items):
        if relevant_row[item] == 1:
            hits += 1
            score += hits / (position + 1)  # precision at this position

    return score / min(total_relevant_items, k)


def map_at_k(prediction, ground_truth, k=10):
    """
    Mean Average Precision@K over all users.

    prediction: matrix (n_users, n_items) of scores, higher = better.
    ground_truth: binary matrix (n_users, n_items) of the test interactions.
    Users without any test interaction are skipped.
    """
    total_score = 0
    n_evaluated_users = 0

    for user in range(prediction.shape[0]):
        if np.sum(ground_truth[user]) == 0:
            continue
        top_k_items = np.argsort(prediction[user])[::-1][:k]
        total_score += average_precision_at_k(top_k_items, ground_truth[user], k)
        n_evaluated_users += 1

    return total_score / n_evaluated_users
