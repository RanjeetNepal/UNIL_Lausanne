"""
Data loading and preparation for the Lazy Librarian project.

The LibraryData class loads the three competition files, splits the
interactions over time and builds user-item matrices.
"""

import numpy as np
import pandas as pd


class LibraryData:
    """Loads the competition data and prepares it for the recommenders."""

    def __init__(self, data_folder="../data"):
        # Load the three base datasets
        raw_interactions = pd.read_csv(f"{data_folder}/interactions.csv")
        self.items = pd.read_csv(f"{data_folder}/items.csv")
        self.sample_submission = pd.read_csv(f"{data_folder}/sample_submission.csv")

        # Give clearer names to the short column names (u, i, t)
        self.interactions = pd.DataFrame({"user_id": raw_interactions["u"],
                                          "item_id": raw_interactions["i"],
                                          "timestamp": raw_interactions["t"]})
        self.items["item_id"] = self.items["i"]

        # Ids go from 0 to max, so the matrix sizes are max + 1
        self.n_users = self.interactions["user_id"].max() + 1
        self.n_items = self.items["item_id"].max() + 1

    def temporal_split(self, train_ratio=0.8):
        """
        Splits the interactions of each user over time:
        the first `train_ratio` of each user's interactions go to the training
        set, the most recent ones go to the test set.
        """
        data = self.interactions.sort_values(["user_id", "timestamp"])
        data["pct_rank"] = data.groupby("user_id")["timestamp"].rank(pct=True, method="dense")
        data = data.reset_index(drop=True)

        train_data = data[data["pct_rank"] < train_ratio]
        test_data = data[data["pct_rank"] >= train_ratio]
        return train_data, test_data

    def create_data_matrix(self, data):
        """
        Returns a binary user-item matrix of shape (n_users, n_items).
        A cell is 1 if the user borrowed the item at least once.
        float32 is used instead of float64 to halve the memory used.
        """
        data_matrix = np.zeros((self.n_users, self.n_items), dtype=np.float32)
        data_matrix[data["user_id"].values, data["item_id"].values] = 1
        return data_matrix

    def get_title(self, item_id):
        """Returns the title of a book (used to show examples)."""
        return self.items[self.items["item_id"] == item_id]["Title"].values[0]
