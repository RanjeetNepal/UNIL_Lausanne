"""
Recommender models.

Every model has the same two methods:
    fit(train_data, data)  -> learns from the training interactions
    predict()              -> returns a score matrix (n_users, n_items)
so they can all be evaluated and compared in the same way.
"""

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer


class PopularityRecommender:
    """Recommends the most borrowed books to everyone (non-personalised reference)."""

    def fit(self, train_data, data):
        self.n_users = data.n_users
        self.train_matrix = data.create_data_matrix(train_data)
        # Popularity of an item = number of users who borrowed it
        self.popularity = self.train_matrix.sum(axis=0)
        return self

    def predict(self):
        # Same popularity vector for every user (added to a matrix of zeros)
        return np.zeros((self.n_users, len(self.popularity)), dtype=np.float32) + self.popularity


class HistoryRecommender:
    """
    Recommends each user's OWN past books again (re-borrowing).

    score(u, i) = number of times u borrowed i  +  recency of the last borrow
    The recency is the percentage rank of the last borrow among the user's
    books (between 0 and 1), so it only breaks ties between equal counts.
    """

    """
        Final recommendation model.

        Combines three normalized scores:

        1. History: predicts books a user may borrow again.
        2. Item-CF: recommends books with similar borrowing patterns.
        3. Content: recommends books with similar metadata.

        Final score:
            History + 0.05 * ItemCF + 0.10 * Content
        """

    def fit(self, train_data, data):
        # Number of borrows of each (user, item) pair
        counts = train_data.groupby(["user_id", "item_id"])["timestamp"].count().reset_index()
        counts.columns = ["user_id", "item_id", "n_borrows"]

        # Date of the last borrow of each (user, item) pair
        last = train_data.groupby(["user_id", "item_id"])["timestamp"].max().reset_index()
        last.columns = ["user_id", "item_id", "last_borrow"]

        stats = pd.merge(counts, last, on=["user_id", "item_id"])
        stats["recency"] = stats.groupby("user_id")["last_borrow"].rank(pct=True)

        self.scores = np.zeros((data.n_users, data.n_items), dtype=np.float32)
        self.scores[stats["user_id"].values, stats["item_id"].values] = stats["n_borrows"].values + stats["recency"].values
        return self

    def predict(self):
        return self.scores


class ItemBasedCF:
    """
    Classical item-to-item collaborative filtering:
        p_u(i) = sum_i' sim(i, i') * R_u(i') / sum_i' sim(i, i')
    This is our reproduction of the "classical CF" baseline of the competition.
    """

    def __init__(self, epsilon=1e-9):
        self.epsilon = epsilon

    def fit(self, train_data, data):
        self.train_matrix = data.create_data_matrix(train_data)
        self.item_similarity = cosine_similarity(self.train_matrix.T)
        return self

    def predict(self):
        pred = self.train_matrix.dot(self.item_similarity)
        pred = pred / (self.item_similarity.sum(axis=1)[np.newaxis, :] + self.epsilon)
        return pred


class UserBasedCF:
    """
    Classical user-to-user collaborative filtering:
        p_u(i) = sum_u' sim(u, u') * R_u'(i) / sum_u' |sim(u, u')|
    """

    def __init__(self, epsilon=1e-9):
        self.epsilon = epsilon

    def fit(self, train_data, data):
        self.train_matrix = data.create_data_matrix(train_data)
        self.user_similarity = cosine_similarity(self.train_matrix)
        return self

    def predict(self):
        pred = self.user_similarity.dot(self.train_matrix)
        pred = pred / (np.abs(self.user_similarity).sum(axis=1)[:, np.newaxis] + self.epsilon)
        return pred


# ---------------------------------------------------------------------------
# Improved models (notebook 2)
# ---------------------------------------------------------------------------

def normalize_rows(matrix, epsilon=1e-9):
    """Divides each user's scores by his maximum score, so every row is between 0 and 1.
    This puts models with very different score scales on the same scale before mixing them."""
    return matrix / (matrix.max(axis=1)[:, np.newaxis] + epsilon)


def recency_profile(train_data, data, power=2):
    """
    User-item matrix where each borrowed book is weighted by how recent it is for the user:
        weight = (percentage rank of the last borrow among the user's books) ** power
    The most recent book has weight 1, older books have smaller weights.
    power = 0 gives the binary matrix (all weights = 1).
    """
    last = train_data.groupby(["user_id", "item_id"])["timestamp"].max().reset_index()
    last["recency"] = last.groupby("user_id")["timestamp"].rank(pct=True)

    profile = np.zeros((data.n_users, data.n_items), dtype=np.float32)
    profile[last["user_id"].values, last["item_id"].values] = last["recency"].values ** power
    return profile


class SimilarityRecommender:
    """
    Item-to-item recommender (classical formula without the normalisation):
        score(u, i) = sum over the user's books j of weight(u, j) * sim(i, j)
    The similarity between a book and itself is set to 0, so this model only
    looks for OTHER books (discovery); re-borrowing is handled by HistoryRecommender.

    The child classes only change how the item-item similarity is computed.
    """

    def __init__(self, power=2):
        self.power = power  # recency weighting of the user's books (0 = all equal)

    def compute_similarity(self, train_data, data):
        raise NotImplementedError

    def fit(self, train_data, data):
        self.profile = recency_profile(train_data, data, self.power)
        self.similarity = self.compute_similarity(train_data, data)
        np.fill_diagonal(self.similarity, 0)  # a book is not "similar to itself"
        return self

    def predict(self):
        return normalize_rows(self.profile.dot(self.similarity))

    def most_similar_borrowed(self, user_items, item):
        """Among the books the user borrowed, returns the one most similar to `item` (for explanations)."""
        similarities = self.similarity[item, user_items]
        best = np.argmax(similarities)
        return user_items[best], similarities[best]


class ItemCFRecommender(SimilarityRecommender):
    """Collaborative similarity: two books are similar if the same users borrowed them (cosine similarity)."""

    def compute_similarity(self, train_data, data):
        train_matrix = data.create_data_matrix(train_data)
        return cosine_similarity(train_matrix.T)


class ContentRecommender(SimilarityRecommender):
    """
    Content similarity: two books are similar if their metadata (title, author,
    subjects, publisher) use the same words. Books are represented with TF-IDF.
    It also works for books that were borrowed only once (no need for other users).
    """

    def __init__(self, power=2, min_df=2):
        super().__init__(power)
        self.min_df = min_df

    def compute_similarity(self, train_data, data):
        items = data.items
        text = (items["Title"].fillna("") + " " + items["Author"].fillna("") + " " +
                items["Subjects"].fillna("") + " " + items["Publisher"].fillna(""))
        tfidf = TfidfVectorizer(min_df=self.min_df, sublinear_tf=True)
        # float32 halves the memory: the result is a dense (n_items, n_items) matrix (~0.9 GB)
        features = tfidf.fit_transform(text.values).astype(np.float32)
        return cosine_similarity(features)


class HybridRecommender:
    """
    Mixes the three signals (each normalised between 0 and 1 per user):
        score = history + w_cf * item-CF + w_content * content
    History puts the books the user will probably borrow again on top,
    the two similarity models fill the rest of the top-10 with new books.
    """

    def __init__(self, w_cf=0.05, w_content=0.1):
        self.w_cf = w_cf
        self.w_content = w_content

    def combine(self, history_scores, cf_scores, content_scores):
        return normalize_rows(history_scores) + self.w_cf * cf_scores + self.w_content * content_scores


def top_k_recommendations(prediction, k=10):
    """Returns a matrix (n_users, k) with the k best item ids for each user."""
    top_k = np.zeros((prediction.shape[0], k), dtype=int)
    for user in range(prediction.shape[0]):
        top_k[user] = np.argsort(prediction[user])[::-1][:k]
    return top_k
