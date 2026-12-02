
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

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

RANDOM_SEED = 42

torch.manual_seed(RANDOM_SEED)
rng = np.random.default_rng(RANDOM_SEED)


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
all_data = pd.read_csv(INTERACTIONS_FILE)

known_positive = (
    all_data.groupby("user_idx")["movie_idx"]
    .apply(set)
    .to_dict()
)

test_by_user = (
    test_df.groupby("user_idx")["movie_idx"]
    .apply(set)
    .to_dict()
)


# =========================
# GENERATE EVALUATION SAMPLES
# =========================

evaluation_users = []
evaluation_movies = []
evaluation_labels = []

for user_idx, relevant_items in test_by_user.items():

    # Test positives
    for movie_idx in relevant_items:
        evaluation_users.append(user_idx)
        evaluation_movies.append(movie_idx)
        evaluation_labels.append(1)

    # Unobserved negative samples
    candidates = np.array([
        movie for movie in range(NUM_MOVIES)
        if movie not in known_positive[user_idx]
    ])

    sampled_negatives = rng.choice(
        candidates,
        size=len(relevant_items),
        replace=False
    )

    for movie_idx in sampled_negatives:
        evaluation_users.append(user_idx)
        evaluation_movies.append(movie_idx)
        evaluation_labels.append(0)


# =========================
# PREDICTION
# =========================

users_tensor = torch.tensor(
    evaluation_users,
    dtype=torch.long,
    device=DEVICE
)

movies_tensor = torch.tensor(
    evaluation_movies,
    dtype=torch.long,
    device=DEVICE
)

with torch.no_grad():
    scores = model(users_tensor, movies_tensor)

scores = scores.detach().cpu().numpy()

labels = np.array(evaluation_labels)


# =========================
# ROC-AUC
# =========================

auc = roc_auc_score(labels, scores)

print("\n=== NCF ROC-AUC EVALUATION ===")
print("Evaluation samples:", len(labels))
print("Positive samples:", int((labels == 1).sum()))
print("Negative samples:", int((labels == 0).sum()))
print("ROC-AUC:", round(float(auc), 4))
