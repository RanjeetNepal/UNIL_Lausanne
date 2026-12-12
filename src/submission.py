"""Creates the Kaggle submission file from a score matrix."""

import pandas as pd

from src.models import top_k_recommendations


def create_submission(prediction, sample_submission, path, k=10):
    """
    Writes a CSV in the competition format:
        user_id,recommendation
        0,12 845 3 ...   (k item ids separated by spaces)
    The users are taken from the sample submission, in the same order.
    """
    top_k = top_k_recommendations(prediction, k)

    recommendations = []
    for user in sample_submission["user_id"].values:
        recommendations.append(" ".join(str(item) for item in top_k[user]))

    submission = pd.DataFrame({"user_id": sample_submission["user_id"].values,
                               "recommendation": recommendations})
    submission.to_csv(path, index=False)
    return submission
