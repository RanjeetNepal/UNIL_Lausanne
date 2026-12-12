"""
Pre-computes the top-10 recommendations of every model for every user and
saves them in one CSV file. The website only reads this file, so it runs
fully offline and instantly (no model is trained when the site is used).

Columns of the file:
    user_id, model, rank, item_id, reason, reason_item_id
reason is one of:
    "history"  -> the user already borrowed this book
    "popular"  -> popular book used to complete a short list
    "cf"       -> readers who borrowed `reason_item_id` also borrowed this book
    "content"  -> this book has a similar description to `reason_item_id`
    "baseline" -> no explanation (classical item-based CF baseline)
"""

import pandas as pd


def borrowed_items_per_user(interactions):
    """Series: user_id -> array of the distinct books the user borrowed."""
    return interactions.groupby("user_id")["item_id"].unique()


def empty_reasons(top_k, reason):
    """Lists of lists (one list of k values per user) filled with the same reason and no explanation item."""
    reasons = [[reason for _ in row] for row in top_k]
    reason_items = [[-1 for _ in row] for row in top_k]
    return reasons, reason_items


def add_explanations(top_k, reasons, reason_items, borrowed, reason, model):
    """
    For every recommendation whose reason is `reason`, finds the borrowed book
    that is the most similar to it according to `model` (a fitted SimilarityRecommender).
    `reason_items` is modified in place.
    """
    for user in range(len(top_k)):
        for position in range(len(top_k[user])):
            if reasons[user][position] == reason:
                similar_item, _ = model.most_similar_borrowed(borrowed[user], top_k[user][position])
                reason_items[user][position] = similar_item


def recommendations_to_rows(model_name, top_k, reasons, reason_items):
    """Turns the top-k matrix and its explanations into a long DataFrame (one row per recommendation)."""
    user_ids, ranks, item_ids, reason_list, reason_item_list = [], [], [], [], []
    for user in range(len(top_k)):
        for position in range(len(top_k[user])):
            user_ids.append(user)
            ranks.append(position + 1)
            item_ids.append(top_k[user][position])
            reason_list.append(reasons[user][position])
            reason_item_list.append(reason_items[user][position])

    return pd.DataFrame({"user_id": user_ids, "model": model_name, "rank": ranks, "item_id": item_ids,
                         "reason": reason_list, "reason_item_id": reason_item_list})
