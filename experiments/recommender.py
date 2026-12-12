"""Item-item collaborative filtering from Item_Repeat_Neighbor_Tuning.ipynb.

Only SciPy, Pandas and NumPy are used. The equations and top-10 ranking
match the original notebook for n_neighbors=200 and repeat_boost=1.2.
"""
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, diags


class ItemItemRecommender:
    def __init__(self, users, items, n_neighbors=200, repeat_boost=1.2):
        self.user_ids = np.sort(np.asarray(users))
        self.item_ids = np.sort(np.asarray(items))
        self.user_to_index = {int(u): j for j, u in enumerate(self.user_ids)}
        self.item_to_index = {int(i): j for j, i in enumerate(self.item_ids)}
        self.n_neighbors = n_neighbors
        self.repeat_boost = repeat_boost

    def create_matrix(self, rows, values):
        return csr_matrix(
            (np.asarray(values, dtype=np.float32),
             (rows['u'].map(self.user_to_index), rows['i'].map(self.item_to_index))),
            shape=(len(self.user_ids), len(self.item_ids)), dtype=np.float32
        )

    @staticmethod
    def keep_best_neighbors(similarity, n_neighbors=200):
        similarity = similarity.tocsr().copy()
        similarity.setdiag(0)
        similarity.eliminate_zeros()
        row_numbers, col_numbers, values = [], [], []
        for book_index in range(similarity.shape[0]):
            row = similarity.getrow(book_index)
            neighbor_books = row.indices
            neighbor_scores = row.data
            if len(neighbor_scores) > n_neighbors:
                best = np.argpartition(neighbor_scores, -n_neighbors)[-n_neighbors:]
                neighbor_books = neighbor_books[best]
                neighbor_scores = neighbor_scores[best]
            row_numbers.extend([book_index] * len(neighbor_books))
            col_numbers.extend(neighbor_books)
            values.extend(neighbor_scores)
        return csr_matrix(
            (np.asarray(values, dtype=np.float32), (row_numbers, col_numbers)),
            shape=similarity.shape, dtype=np.float32
        )

    @staticmethod
    def normalize_scores(scores):
        scores = scores.tocsr()
        maximum = np.asarray(scores.max(axis=1).toarray()).ravel()
        return (diags(1 / np.maximum(maximum, 1e-9)) @ scores).tocsr()

    def fit(self, data):
        """Fit on borrowing interactions with columns u, i, t (Unix seconds)."""
        history = (data.groupby(['u', 'i'])
                   .agg(last_time=('t', 'max'), borrow_count=('t', 'size'))
                   .reset_index())
        latest_user_time = data.groupby('u')['t'].max()
        age_days = (history['u'].map(latest_user_time).to_numpy()
                    - history['last_time'].to_numpy()) / 86400

        R = self.create_matrix(history, np.ones(len(history)))
        recent_weight = 0.35 + 0.65 * np.exp(-age_days / 90)
        W = self.create_matrix(history, recent_weight)

        repeat_weight = ((0.2 + 0.8 * np.exp(-age_days / 90)) *
                         (1 + 0.2 * np.log1p(history['borrow_count'].to_numpy() - 1)))
        self.repeat_scores = self.normalize_scores(self.create_matrix(history, repeat_weight))

        books_per_user = np.asarray(R.sum(axis=1)).ravel()
        user_weight = 1 / np.sqrt(np.maximum(books_per_user, 1))
        R_normalized = R.multiply(user_weight[:, None]).tocsr()
        shared = (R_normalized.T @ R_normalized).tocsr()
        book_frequency = np.asarray(R_normalized.power(2).sum(axis=0)).ravel()
        book_frequency = np.maximum(book_frequency, 1e-9)
        similarity = shared.multiply(book_frequency[:, None] ** -0.8)
        similarity = similarity.multiply(book_frequency[None, :] ** -0.2).tocsr()
        similarity = self.keep_best_neighbors(similarity, self.n_neighbors)

        self.item_scores = self.normalize_scores(W @ similarity)
        self.popularity = np.asarray(R.sum(axis=0)).ravel()
        return self

    def recommend_books(self, user_id, k=10):
        user_idx = self.user_to_index[int(user_id)]
        combined_scores = (self.item_scores.getrow(user_idx) +
                           self.repeat_boost * self.repeat_scores.getrow(user_idx)).tocsr()
        candidate_books = combined_scores.indices
        scores = combined_scores.data
        if len(scores) >= k:
            best = np.argpartition(scores, -k)[-k:]
            best = best[np.lexsort((candidate_books[best], -scores[best]))]
            chosen = candidate_books[best].tolist()
        else:
            chosen = candidate_books[np.argsort(-scores)].tolist()
        if len(chosen) < k:
            popular_books = np.argsort(-self.popularity)
            for book_idx in popular_books:
                if int(book_idx) not in chosen:
                    chosen.append(int(book_idx))
                if len(chosen) == k:
                    break
        return self.item_ids[chosen[:k]].tolist()

    def calculate_map10(self, holdout, k=10):
        true_books = holdout.groupby('u')['i'].apply(set).to_dict()
        average_precisions = []
        for user_id, relevant_books in true_books.items():
            recommendations = self.recommend_books(user_id, k=k)
            hits = 0
            precision_sum = 0
            for rank, book_id in enumerate(recommendations, start=1):
                if book_id in relevant_books:
                    hits += 1
                    precision_sum += hits / rank
            average_precisions.append(precision_sum / min(len(relevant_books), k))
        return float(np.mean(average_precisions)) if average_precisions else 0.0
