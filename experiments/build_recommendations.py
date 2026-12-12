"""Run once after putting the three course CSV files in the data/ folder.

Command: python build_recommendations.py
"""
from pathlib import Path
import pandas as pd
from recommender import ItemItemRecommender

BASE = Path(__file__).resolve().parent
DATA = BASE / 'data'
ARTIFACTS = BASE / 'artifacts'
ARTIFACTS.mkdir(exist_ok=True)


def main():
    interactions = pd.read_csv(DATA / 'interactions_train.csv')
    items = pd.read_csv(DATA / 'items.csv')
    submission = pd.read_csv(DATA / 'sample_submission.csv')

    print('Training item-item model (200 neighbors, repeat boost 1.2)...')
    model = ItemItemRecommender(submission['user_id'].unique(), items['i'].unique(),
                                n_neighbors=200, repeat_boost=1.2)
    model.fit(interactions)

    result = submission[['user_id']].copy()
    result['recommendation'] = result['user_id'].apply(
        lambda user: ' '.join(map(str, model.recommend_books(user, k=10))))

    assert result['recommendation'].str.split().map(len).eq(10).all()
    assert result['recommendation'].str.split().map(lambda x: len(set(x)) == 10).all()
    output = ARTIFACTS / 'best_recommendations.csv'
    result.to_csv(output, index=False)
    print(f'Saved {output} ({len(result)} users)')
    print('Same model settings as the 0.16858 Kaggle submission.')
    print('The 0.16858 score is a historical Kaggle result, not computed by this script.')


if __name__ == '__main__':
    main()
