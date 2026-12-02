
from pathlib import Path
import copy
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from ncf_model import NCF


# =========================
# CONFIGURATION
# =========================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(exist_ok=True)

TRAIN_FILE = DATA_DIR / "ncf_train_sampled.csv"
TEST_FILE = DATA_DIR / "ncf_test.csv"

NUM_USERS = 10000
NUM_MOVIES = 1000
EMBEDDING_DIM = 32

BATCH_SIZE = 1024
EPOCHS = 10
LEARNING_RATE = 0.001
RANDOM_SEED = 42


# =========================
# REPRODUCIBILITY
# =========================

torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")

print("Using device:", DEVICE)


# =========================
# DATASET
# =========================

class InteractionDataset(Dataset):
    def __init__(self, dataframe):
        self.users = torch.tensor(
            dataframe["user_idx"].values,
            dtype=torch.long
        )

        self.movies = torch.tensor(
            dataframe["movie_idx"].values,
            dtype=torch.long
        )

        self.labels = torch.tensor(
            dataframe["label"].values
            if "label" in dataframe.columns
            else np.ones(len(dataframe)),
            dtype=torch.float32
        )

    def __len__(self):
        return len(self.users)

    def __getitem__(self, idx):
        return (
            self.users[idx],
            self.movies[idx],
            self.labels[idx]
        )


# =========================
# LOAD DATA
# =========================

print("\nLoading training data...")

train_df = pd.read_csv(TRAIN_FILE)
test_df = pd.read_csv(TEST_FILE)

print("Training samples:", len(train_df))
print("Testing positive interactions:", len(test_df))




# =========================
# VALIDATION SPLIT
# =========================

# Extract positive interactions from original training split
positive_train = train_df[
    train_df["label"] == 1
].copy()

# Split positive interactions per user
validation_parts = []

for user_idx, group in positive_train.groupby("user_idx"):
    if len(group) >= 2:
        n_validation = max(1, round(len(group) * 0.1))
        n_validation = min(n_validation, len(group) - 1)

        sampled = group.sample(
            n=n_validation,
            random_state=RANDOM_SEED
        )

        validation_parts.append(sampled)

validation_positive = pd.concat(validation_parts)

training_positive = positive_train.drop(
    validation_positive.index
).copy()

# Load all known positive interactions
all_interactions = pd.read_csv(
    DATA_DIR / "ncf_interactions.csv"
)

known_positive = (
    all_interactions.groupby("user_idx")["movie_idx"]
    .apply(set)
    .to_dict()
)

rng = np.random.default_rng(RANDOM_SEED)


# Generate disjoint training and validation negatives
training_negative = []
validation_negative = []

validation_by_user = {
    user_idx: group
    for user_idx, group in validation_positive.groupby("user_idx")
}

for user_idx, group in training_positive.groupby("user_idx"):

    validation_group = validation_by_user.get(user_idx)

    n_train = len(group)
    n_val = len(validation_group) if validation_group is not None else 0

    candidates = np.array([
        movie for movie in range(NUM_MOVIES)
        if movie not in known_positive[user_idx]
    ])

    # Sample without replacement to prevent overlap
    sampled = rng.choice(
        candidates,
        size=n_train + n_val,
        replace=False
    )

    train_sampled = sampled[:n_train]
    val_sampled = sampled[n_train:]

    training_negative.extend([
        (user_idx, movie, 0.0)
        for movie in train_sampled
    ])

    validation_negative.extend([
        (user_idx, movie, 0.0)
        for movie in val_sampled
    ])

training_negative = pd.DataFrame(
    training_negative,
    columns=["user_idx", "movie_idx", "label"]
)

validation_negative = pd.DataFrame(
    validation_negative,
    columns=["user_idx", "movie_idx", "label"]
)

training_data = pd.concat(
    [
        training_positive[["user_idx", "movie_idx", "label"]],
        training_negative
    ],
    ignore_index=True
)

validation_data = pd.concat(
    [
        validation_positive[["user_idx", "movie_idx", "label"]],
        validation_negative
    ],
    ignore_index=True
)

train_dataset = InteractionDataset(training_data)
validation_dataset = InteractionDataset(validation_data)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

validation_loader = DataLoader(
    validation_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

print("\n=== VALIDATION DATA ===")
print("Training samples:", len(training_data))
print("Validation samples:", len(validation_data))
print("Training positive:", int((training_data["label"] == 1).sum()))
print("Training negative:", int((training_data["label"] == 0).sum()))
print("Validation positive:", int((validation_data["label"] == 1).sum()))
print("Validation negative:", int((validation_data["label"] == 0).sum()))

# =========================
# INITIALIZE MODEL
# =========================

model = NCF(
    num_users=NUM_USERS,
    num_movies=NUM_MOVIES,
    embedding_dim=EMBEDDING_DIM
).to(DEVICE)

criterion = nn.BCEWithLogitsLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# =========================
# TRAINING
# =========================

best_val_loss = float("inf")
best_model_state = None

print("\nStarting NCF training...")

for epoch in range(EPOCHS):

    model.train()
    train_losses = []

    for users, movies, labels in train_loader:

        users = users.to(DEVICE)
        movies = movies.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(users, movies)

        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        train_losses.append(loss.item())

    # Validation
    model.eval()
    val_losses = []

    with torch.no_grad():
        for users, movies, labels in validation_loader:

            users = users.to(DEVICE)
            movies = movies.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(users, movies)

            loss = criterion(outputs, labels)

            val_losses.append(loss.item())

    mean_train_loss = float(np.mean(train_losses))
    mean_val_loss = float(np.mean(val_losses))

    print(
        f"Epoch {epoch + 1}/{EPOCHS} | "
        f"Train Loss: {mean_train_loss:.4f} | "
        f"Validation Loss: {mean_val_loss:.4f}"
    )

    if mean_val_loss < best_val_loss:
        best_val_loss = mean_val_loss
        best_model_state = copy.deepcopy(model.state_dict())


# =========================
# SAVE BEST MODEL
# =========================

model.load_state_dict(best_model_state)

model_path = MODEL_DIR / "ncf_best.pth"

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "num_users": NUM_USERS,
        "num_movies": NUM_MOVIES,
        "embedding_dim": EMBEDDING_DIM,
        "best_validation_loss": best_val_loss
    },
    model_path
)

print("\nTraining completed!")
print("Best validation loss:", round(best_val_loss, 4))
print("Model saved to:", model_path)
