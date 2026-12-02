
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
MODEL_DIR = BASE_DIR / "models"

MOVIES_FILE = DATA_DIR / "movies_clean.csv"
TRAIN_FILE = DATA_DIR / "ncf_train_sampled.csv"
TEST_FILE = DATA_DIR / "ncf_test.csv"
INTERACTIONS_FILE = DATA_DIR / "ncf_interactions.csv"
EMBEDDINGS_FILE = DATA_DIR / "movie_embeddings.npz"
MODEL_FILE = MODEL_DIR / "ncf_best.pth"

NUM_USERS = 10000
NUM_MOVIES = 1000
EMBEDDING_DIM = 32
TOP_K = 10
TAU = 10

# Hybrid weight configurations
CONTENT_CONFIGURATIONS = {
    "Genre_Only": (1.00, 0.00),
    "Hybrid_90_10": (0.90, 0.10),
    "Hybrid_75_25": (0.75, 0.25),
    "Hybrid_60_40": (0.60, 0.40),
    "Year_Only": (0.00, 1.00)
}


# =========================
# DEVICE
# =========================

if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")

print("Using device:", DEVICE)


# =========================
# LOAD DATA
# =========================

print("\nLoading datasets...")

movies = pd.read_csv(MOVIES_FILE)
train_df = pd.read_csv(TRAIN_FILE)
test_df = pd.read_csv(TEST_FILE)
all_interactions = pd.read_csv(INTERACTIONS_FILE)

embeddings = np.load(
    EMBEDDINGS_FILE,
    allow_pickle=True
)

embedding_movie_ids = embeddings["movie_ids"]
genre_embeddings = embeddings["genre_embeddings"]
release_years = embeddings["release_years"]

print("Movies:", len(movies))
print("Training rows:", len(train_df))
print("Test interactions:", len(test_df))
print("Genre embeddings:", genre_embeddings.shape)

# Verify movie ordering
if not np.array_equal(
    movies["movie_id"].to_numpy(),
    embedding_movie_ids
):
    raise ValueError(
        "Movie ID order does not match embedding order."
    )

print("Movie embedding alignment: verified")


# =========================
# BUILD USER CONTENT PROFILES
# =========================

print("\nBuilding user content profiles...")

# Use positive interactions from the original training split.
# Do not use validation or test interactions.
training_positive = train_df[
    train_df["label"] == 1
].copy()

# Reproduce the per-user validation split used in ncf_train.py.
validation_indices = []

for user_idx, group in training_positive.groupby("user_idx"):
    if len(group) >= 2:
        n_validation = max(1, round(len(group) * 0.1))
        n_validation = min(n_validation, len(group) - 1)

        sampled = group.sample(
            n=n_validation,
            random_state=42
        )

        validation_indices.extend(sampled.index.tolist())

model_training_positive = training_positive.drop(
    validation_indices
).copy()

# Map movie IDs to positional indices.
movie_id_to_idx = {
    movie_id: idx
    for idx, movie_id in enumerate(movies["movie_id"])
}

# Build genre sets.
genre_sets = []

for _, row in movies.iterrows():
    genres = {str(row["genre_primary"])}

    if pd.notna(row["genre_secondary"]):
        genres.add(str(row["genre_secondary"]))

    genre_sets.append(genres)

# Build user profiles from training positives.
user_profiles = {}

for user_idx, group in model_training_positive.groupby("user_idx"):

    watched_indices = group["movie_idx"].astype(int).to_numpy()

    genre_preferences = set()

    for movie_idx in watched_indices:
        genre_preferences.update(genre_sets[movie_idx])

    average_year = float(
        np.mean(release_years[watched_indices])
    )

    user_profiles[int(user_idx)] = {
        "genre_preferences": genre_preferences,
        "average_year": average_year,
        "watched_indices": set(watched_indices)
    }

print("Users with profiles:", len(user_profiles))
print("Training positive interactions:", len(model_training_positive))
print("User profiles created successfully.")



# =========================
# VERIFY MOVIE INDEX ALIGNMENT
# =========================

movie_mapping = (
    all_interactions[["movie_id", "movie_idx"]]
    .drop_duplicates()
)

check_mapping = (
    movies[["movie_id"]]
    .merge(movie_mapping, on="movie_id")
    .sort_values("movie_idx")
    .reset_index(drop=True)
)

is_aligned = np.array_equal(
    check_mapping["movie_idx"].to_numpy(),
    np.arange(len(movies))
)

print("\nMovie index alignment:", is_aligned)


# =========================
# CONTENT-BASED SCORING
# =========================


def calculate_content_scores(user_idx, candidate_indices):

    profile = user_profiles.get(user_idx)

    if profile is None:
        return np.zeros(len(candidate_indices))

    preferred_genres = profile["genre_preferences"]
    average_year = profile["average_year"]

    genre_scores = []
    year_scores = []
    final_scores = []

    for movie_idx in candidate_indices:

        candidate_genres = genre_sets[movie_idx]
        candidate_year = release_years[movie_idx]

        intersection = len(
            preferred_genres.intersection(candidate_genres)
        )

        union = len(
            preferred_genres.union(candidate_genres)
        )

        genre_score = (
            intersection / union if union > 0 else 0
        )

        year_score = np.exp(
            -abs(candidate_year - average_year) / TAU
        )

        final_score = (
            0.75 * genre_score
            + 0.25 * year_score
        )

        genre_scores.append(genre_score)
        year_scores.append(year_score)
        final_scores.append(final_score)

    if user_idx == 0:
        print("\n=== COMPONENT SCORE DISTRIBUTION ===")
        print("Genre mean:", round(float(np.mean(genre_scores)), 4))
        print("Genre std:", round(float(np.std(genre_scores)), 4))
        print("Year mean:", round(float(np.mean(year_scores)), 4))
        print("Year std:", round(float(np.std(year_scores)), 4))
        print("Final mean:", round(float(np.mean(final_scores)), 4))
        print("Final std:", round(float(np.std(final_scores)), 4))

    return np.array(final_scores, dtype=float)


# =========================
# LOAD NCF MODEL
# =========================

print("\nLoading NCF model...")

checkpoint = torch.load(
    MODEL_FILE,
    map_location=DEVICE,
    weights_only=True
)

ncf_model = NCF(
    num_users=checkpoint["num_users"],
    num_movies=checkpoint["num_movies"],
    embedding_dim=checkpoint["embedding_dim"]
).to(DEVICE)

ncf_model.load_state_dict(
    checkpoint["model_state_dict"]
)

ncf_model.eval()

print("NCF model loaded successfully.")


# =========================
# NCF SCORING
# =========================

def calculate_ncf_scores(user_idx, candidate_indices):

    user_tensor = torch.full(
        (len(candidate_indices),),
        int(user_idx),
        dtype=torch.long,
        device=DEVICE
    )

    movie_tensor = torch.tensor(
        candidate_indices,
        dtype=torch.long,
        device=DEVICE
    )

    with torch.no_grad():
        scores = ncf_model(
            user_tensor,
            movie_tensor
        )

    return scores.cpu().numpy()


print("NCF scoring function created.")



# =========================
# SCORE NORMALIZATION
# =========================

def normalize_scores(scores):

    scores = np.asarray(scores, dtype=float)

    if len(scores) == 0:
        return scores

    ranks = pd.Series(scores).rank(
        method="average",
        pct=True
    )

    return ranks.to_numpy()


print("Score normalization function created.")


# =========================
# PREPARE EVALUATION DATA
# =========================

print("\nPreparing evaluation data...")

# All known positive interactions
known_positive = (
    all_interactions
    .groupby("user_idx")["movie_idx"]
    .apply(set)
    .to_dict()
)

# Test positives per user
test_by_user = (
    test_df
    .groupby("user_idx")["movie_idx"]
    .apply(set)
    .to_dict()
)

print("Users with test targets:", len(test_by_user))
print("Evaluation data prepared.")


# =========================
# RANKING EVALUATION METRICS
# =========================

def calculate_metrics(ranked_items, relevant_items):

    top_items = ranked_items[:TOP_K]

    hits = [
        1 if item in relevant_items else 0
        for item in top_items
    ]

    precision = sum(hits) / TOP_K

    recall = (
        sum(hits) / len(relevant_items)
        if len(relevant_items) > 0
        else 0
    )

    dcg = sum(
        hit / np.log2(position + 2)
        for position, hit in enumerate(hits)
    )

    ideal_hits = min(len(relevant_items), TOP_K)

    ideal_dcg = sum(
        1 / np.log2(position + 2)
        for position in range(ideal_hits)
    )

    ndcg = (
        dcg / ideal_dcg
        if ideal_dcg > 0
        else 0
    )

    return precision, recall, ndcg


print("Ranking evaluation metrics created.")


# =========================
# EVALUATION RESULT STORAGE
# =========================

results = {
    "NCF_Only": {
        "precision": [],
        "recall": [],
        "ndcg": []
    }
}

for config_name in CONTENT_CONFIGURATIONS:
    results[config_name] = {
        "precision": [],
        "recall": [],
        "ndcg": []
    }

print("\nEvaluation result storage initialized.")

# =========================
# USER GROUP EVALUATION
# =========================

user_interaction_counts = (
    model_training_positive
    .groupby("user_idx")
    .size()
    .to_dict()
)

group_results = {
    "Low": {"precision": [], "recall": [], "ndcg": []},
    "Medium": {"precision": [], "recall": [], "ndcg": []},
    "High": {"precision": [], "recall": [], "ndcg": []}
}

# =========================
# RUN HYBRID EVALUATION
# =========================

print("\nStarting hybrid evaluation...")


for count, (user_idx, relevant_items) in enumerate(
    test_by_user.items(), start=1
):

    # Exclude previously known positive interactions
    seen_items = known_positive.get(user_idx, set()) - relevant_items

    candidate_indices = np.array(
        [
            movie_idx
            for movie_idx in range(NUM_MOVIES)
            if movie_idx not in seen_items
        ],
        dtype=int
    )

    if len(candidate_indices) == 0:
        continue

    # Calculate component scores
    profile = user_profiles.get(user_idx)

    if profile is None:
        genre_scores = np.zeros(len(candidate_indices))
        year_scores = np.zeros(len(candidate_indices))
    else:
        preferred_genres = profile["genre_preferences"]
        average_year = profile["average_year"]

        genre_scores = []
        year_scores = []

        for movie_idx in candidate_indices:
            candidate_genres = genre_sets[movie_idx]
            candidate_year = release_years[movie_idx]

            intersection = len(
                preferred_genres.intersection(candidate_genres)
            )

            union = len(
                preferred_genres.union(candidate_genres)
            )

            genre_score = intersection / union if union > 0 else 0

            year_score = np.exp(
                -abs(candidate_year - average_year) / TAU
            )

            genre_scores.append(genre_score)
            year_scores.append(year_score)

        genre_scores = np.array(genre_scores, dtype=float)
        year_scores = np.array(year_scores, dtype=float)

    # NCF scores
    ncf_scores = calculate_ncf_scores(
        user_idx,
        candidate_indices
    )

    ncf_ranking = candidate_indices[
        np.argsort(ncf_scores)[::-1]
    ]

    ncf_metrics = calculate_metrics(
        ncf_ranking,
        relevant_items
    )

    for metric_name, metric_value in zip(
        ["precision", "recall", "ndcg"],
        ncf_metrics
    ):
        results["NCF_Only"][metric_name].append(metric_value)

    # Evaluate five Content-Based configurations
    for config_name, (genre_weight, year_weight) in CONTENT_CONFIGURATIONS.items():
        
        content_scores = (
            genre_weight * genre_scores
            + year_weight * year_scores
        )

        content_ranking = candidate_indices[
            np.argsort(content_scores)[::-1]
        ]

        content_metrics = calculate_metrics(
            content_ranking,
            relevant_items
        )

        for metric_name, metric_value in zip(
            ["precision", "recall", "ndcg"],
            content_metrics
        ):
            results[config_name][metric_name].append(
                metric_value
            )
        # Record Genre Only performance by user group
    interaction_count = user_interaction_counts.get(user_idx, 0)

    if interaction_count <= 3:
        group_name = "Low"
    elif interaction_count <= 7:
        group_name = "Medium"
    else:
        group_name = "High"

    genre_only_metrics = calculate_metrics(
        candidate_indices[
            np.argsort(genre_scores)[::-1]
        ],
        relevant_items
    )

    for metric_name, metric_value in zip(
        ["precision", "recall", "ndcg"],
        genre_only_metrics
    ):
        group_results[group_name][metric_name].append(
            metric_value
        )

    if count % 1000 == 0:
        print(f"Evaluated users: {count}")


print("\nContent-Based weight evaluation completed.")

# =========================
# FINAL COMPARISON TABLE
# =========================

summary = []

for model_name, metrics in results.items():

    summary.append({
        "Model": model_name,

        "Mean Precision@10": np.mean(
            metrics["precision"]
        ),

        "Std Precision@10": np.std(
            metrics["precision"]
        ),

        "Mean Recall@10": np.mean(
            metrics["recall"]
        ),

        "Std Recall@10": np.std(
            metrics["recall"]
        ),

        "Mean NDCG@10": np.mean(
            metrics["ndcg"]
        ),

        "Std NDCG@10": np.std(
            metrics["ndcg"]
        ),

        "Evaluated Users": len(
            metrics["precision"]
        )
    })


summary_df = pd.DataFrame(summary)

print("\n=== CONTENT-BASED vs NCF vs HYBRID ===")
print(
    summary_df.round(4).to_string(index=False)
)

# Save evaluation results
OUTPUT_FILE = DATA_DIR / "content_weight_experiment_results.csv"
summary_df.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\nResults saved to:", OUTPUT_FILE)

# =========================
# USER GROUP EVALUATION SUMMARY
# =========================

group_summary = []

for group_name, metrics in group_results.items():
    group_summary.append({
        "User Group": group_name,
        "Users": len(metrics["precision"]),
        "Mean Precision@10": np.mean(metrics["precision"]),
        "Mean Recall@10": np.mean(metrics["recall"]),
        "Mean NDCG@10": np.mean(metrics["ndcg"])
    })

group_summary_df = pd.DataFrame(group_summary)

print("\n=== GENRE ONLY: USER GROUP EVALUATION ===")
print(group_summary_df.round(4).to_string(index=False))

group_output = DATA_DIR / "genre_only_group_evaluation.csv"
group_summary_df.to_csv(group_output, index=False)

print("\nGroup results saved to:", group_output)


# =========================
# AUDIT TRAINING SPLIT
# =========================

print("\n=== TRAINING SPLIT AUDIT ===")

print(
    "Original training positives:",
    len(training_positive)
)

print(
    "Hybrid model training positives:",
    len(model_training_positive)
)

print(
    "Training split identical:",
    training_positive.drop(
        validation_indices
    ).equals(model_training_positive)
)

print(
    "Users in training split:",
    model_training_positive["user_idx"].nunique()
)

print(
    "Unique training user-movie pairs:",
    model_training_positive[
        ["user_idx", "movie_idx"]
    ].drop_duplicates().shape[0]
)


# =========================
# AUDIT TRAIN-TEST LEAKAGE
# =========================

print("\n=== TRAIN-TEST LEAKAGE AUDIT ===")

training_by_user = (
    model_training_positive
    .groupby("user_idx")["movie_idx"]
    .apply(set)
    .to_dict()
)

overlap_count = 0
missing_test_targets = 0

for user_idx, relevant_items in test_by_user.items():

    training_items = training_by_user.get(
        user_idx, set()
    )

    # Test targets must not appear in training profiles
    overlap_count += len(
        training_items.intersection(relevant_items)
    )

    # Every test target must remain in candidate set
    seen_items = (
        known_positive.get(user_idx, set())
        - relevant_items
    )

    candidate_items = (
        set(range(NUM_MOVIES)) - seen_items
    )

    missing_test_targets += len(
        relevant_items - candidate_items
    )

print("Training-test overlap:", overlap_count)
print("Test targets missing from candidates:", missing_test_targets)


# =========================
# CANDIDATE SET AUDIT
# =========================

print("\n=== CANDIDATE SET AUDIT ===")

candidate_mismatch = 0
total_candidates = 0

for user_idx, relevant_items in test_by_user.items():

    hybrid_seen = (
        known_positive.get(user_idx, set())
        - relevant_items
    )

    hybrid_candidates = (
        set(range(NUM_MOVIES)) - hybrid_seen
    )

    ncf_seen = (
        known_positive[user_idx] - relevant_items
    )

    ncf_candidates = (
        set(range(NUM_MOVIES)) - ncf_seen
    )

    if hybrid_candidates != ncf_candidates:
        candidate_mismatch += 1

    total_candidates += len(hybrid_candidates)

print("Candidate set mismatches:", candidate_mismatch)
print("Total candidate entries:", total_candidates)
print("Average candidates per user:", round(
    total_candidates / len(test_by_user), 2
))


# =========================
# CONTENT SCORE DISTRIBUTION AUDIT
# =========================

print("\n=== CONTENT SCORE DISTRIBUTION ===")

sample_user = 0

sample_candidates = np.arange(NUM_MOVIES)

sample_cb_scores = calculate_content_scores(
    sample_user,
    sample_candidates
)

print("Minimum:", round(float(sample_cb_scores.min()), 4))
print("Maximum:", round(float(sample_cb_scores.max()), 4))
print("Mean:", round(float(sample_cb_scores.mean()), 4))
print("Std:", round(float(sample_cb_scores.std()), 4))
print("Unique scores:", len(np.unique(sample_cb_scores)))
