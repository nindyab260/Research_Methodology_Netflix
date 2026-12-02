
from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent / "data" / "processed"

TRAIN_FILE = DATA_DIR / "ncf_train_sampled.csv"
TEST_FILE = DATA_DIR / "ncf_test.csv"
ALL_FILE = DATA_DIR / "ncf_interactions.csv"

NUM_MOVIES = 1000
TOP_K = 10
RANDOM_SEED = 42

train = pd.read_csv(TRAIN_FILE)
test = pd.read_csv(TEST_FILE)
all_data = pd.read_csv(ALL_FILE)

train_positive = train[train["label"] == 1]

known_positive = (
    all_data.groupby("user_idx")["movie_idx"]
    .apply(set)
    .to_dict()
)

test_by_user = (
    test.groupby("user_idx")["movie_idx"]
    .apply(set)
    .to_dict()
)

# Popularity based only on training positives
popularity = (
    train_positive.groupby("movie_idx")
    .size()
    .to_dict()
)

rng = np.random.default_rng(RANDOM_SEED)

results = {
    "Random": {"precision": [], "recall": [], "ndcg": []},
    "Popularity": {"precision": [], "recall": [], "ndcg": []}
}

for user_idx, relevant in test_by_user.items():

    seen = known_positive[user_idx] - relevant

    candidates = [
        movie for movie in range(NUM_MOVIES)
        if movie not in seen
    ]

    # Random ranking
    random_ranking = rng.permutation(candidates)[:TOP_K]

    # Popularity ranking
    popularity_ranking = sorted(
        candidates,
        key=lambda movie: popularity.get(movie, 0),
        reverse=True
    )[:TOP_K]

    for name, ranking in [
        ("Random", random_ranking),
        ("Popularity", popularity_ranking)
    ]:

        hits = np.array([
            1 if movie in relevant else 0
            for movie in ranking
        ])

        precision = hits.sum() / TOP_K
        recall = hits.sum() / len(relevant)

        discounts = np.log2(np.arange(2, TOP_K + 2))

        dcg = np.sum(hits / discounts)

        ideal_hits = min(len(relevant), TOP_K)
        idcg = np.sum(1 / discounts[:ideal_hits])

        ndcg = dcg / idcg if idcg > 0 else 0

        results[name]["precision"].append(precision)
        results[name]["recall"].append(recall)
        results[name]["ndcg"].append(ndcg)

print("\n=== BASELINE RANKING EVALUATION ===")

for name, metrics in results.items():
    print(f"\n{name}")
    print("Precision@10:", round(float(np.mean(metrics["precision"])), 4))
    print("Recall@10:", round(float(np.mean(metrics["recall"])), 4))
    print("NDCG@10:", round(float(np.mean(metrics["ndcg"])), 4))
