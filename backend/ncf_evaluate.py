
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from ncf_model import NCF


# =========================
# CONFIGURATION
# =========================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent / "data" / "processed"
MODEL_FILE = BASE_DIR / "models" / "ncf_best.pth"

TEST_FILE = DATA_DIR / "ncf_test.csv"
INTERACTIONS_FILE = DATA_DIR / "ncf_interactions.csv"

NUM_USERS = 10000
NUM_MOVIES = 1000
EMBEDDING_DIM = 32
TOP_K = 10


# =========================
# DEVICE
# =========================

if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")

print("Using device:", DEVICE)


# =========================
# LOAD MODEL
# =========================

checkpoint = torch.load(
    MODEL_FILE,
    map_location=DEVICE,
    weights_only=True
)

model = NCF(
    num_users=NUM_USERS,
    num_movies=NUM_MOVIES,
    embedding_dim=EMBEDDING_DIM
).to(DEVICE)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print("NCF model loaded successfully.")


# =========================
# LOAD DATA
# =========================

test_df = pd.read_csv(TEST_FILE)
all_interactions = pd.read_csv(INTERACTIONS_FILE)

known_positive = (
    all_interactions.groupby("user_idx")["movie_idx"]
    .apply(set)
    .to_dict()
)

test_by_user = (
    test_df.groupby("user_idx")["movie_idx"]
    .apply(set)
    .to_dict()
)

print("Test interactions:", len(test_df))
print("Test users:", len(test_by_user))


# =========================
# RANKING EVALUATION
# =========================

precision_scores = []
recall_scores = []
ndcg_scores = []

for user_idx, relevant_items in test_by_user.items():

    # Candidate movies exclude all observed training/test interactions.
    # Test positives are added back as ranking targets.
    seen_items = known_positive[user_idx] - relevant_items

    candidate_items = [
        movie for movie in range(NUM_MOVIES)
        if movie not in seen_items
    ]

    users_tensor = torch.full(
        (len(candidate_items),),
        user_idx,
        dtype=torch.long,
        device=DEVICE
    )

    movies_tensor = torch.tensor(
        candidate_items,
        dtype=torch.long,
        device=DEVICE
    )

    with torch.no_grad():
        scores = model(users_tensor, movies_tensor)

    scores = scores.detach().cpu().numpy()

    top_indices = np.argsort(scores)[::-1][:TOP_K]

    recommended_items = [
        candidate_items[index] for index in top_indices
    ]

    hits = [
        1 if movie in relevant_items else 0
        for movie in recommended_items
    ]

    precision = sum(hits) / TOP_K
    recall = (
        sum(hits) / len(relevant_items)
        if relevant_items else 0
    )

    discounts = np.log2(np.arange(2, TOP_K + 2))

    dcg = sum(
        hit / discount
        for hit, discount in zip(hits, discounts)
    )

    ideal_hits = min(len(relevant_items), TOP_K)

    idcg = sum(
        1 / discount
        for discount in discounts[:ideal_hits]
    )

    ndcg = dcg / idcg if idcg > 0 else 0

    precision_scores.append(precision)
    recall_scores.append(recall)
    ndcg_scores.append(ndcg)


# =========================
# RESULTS
# =========================

print("\n=== NCF RANKING EVALUATION ===")

print("Users evaluated:", len(precision_scores))
print("Precision@10:", round(float(np.mean(precision_scores)), 4))
print("Recall@10:", round(float(np.mean(recall_scores)), 4))
print("NDCG@10:", round(float(np.mean(ndcg_scores)), 4))

print("\n=== STANDARD DEVIATION ===")
print("Precision@10:", round(float(np.std(precision_scores)), 4))
print("Recall@10:", round(float(np.std(recall_scores)), 4))
print("NDCG@10:", round(float(np.std(ndcg_scores)), 4))
