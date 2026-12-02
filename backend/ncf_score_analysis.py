from pathlib import Path
import numpy as np
import pandas as pd
import torch
from ncf_model import NCF

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent / "data" / "processed"
MODEL_FILE = BASE_DIR / "models" / "ncf_best.pth"
TEST_FILE = DATA_DIR / "ncf_test.csv"
INTERACTIONS_FILE = DATA_DIR / "ncf_interactions.csv"

NUM_USERS = 10000
NUM_MOVIES = 1000
EMBEDDING_DIM = 32
RANDOM_SEED = 42

rng = np.random.default_rng(RANDOM_SEED)

if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")

print("Using device:", DEVICE)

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

evaluation_users = []
evaluation_movies = []
evaluation_labels = []

for user_idx, relevant_items in test_by_user.items():

    for movie_idx in relevant_items:
        evaluation_users.append(user_idx)
        evaluation_movies.append(movie_idx)
        evaluation_labels.append(1)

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

positive_scores = scores[labels == 1]
negative_scores = scores[labels == 0]

print("\n=== NCF SCORE DISTRIBUTION ===")

print("\nPositive interactions:")
print("Count:", len(positive_scores))
print("Mean:", round(float(positive_scores.mean()), 4))
print("Std:", round(float(positive_scores.std()), 4))
print("Min:", round(float(positive_scores.min()), 4))
print("Max:", round(float(positive_scores.max()), 4))

print("\nUnobserved interactions (sampled negatives):")
print("Count:", len(negative_scores))
print("Mean:", round(float(negative_scores.mean()), 4))
print("Std:", round(float(negative_scores.std()), 4))
print("Min:", round(float(negative_scores.min()), 4))
print("Max:", round(float(negative_scores.max()), 4))

print("\n=== SCORE DIFFERENCE ===")
print(
    "Mean difference:",
    round(
        float(positive_scores.mean() - negative_scores.mean()),
        4
    )
)