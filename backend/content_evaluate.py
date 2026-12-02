from pathlib import Path
import numpy as np
import pandas as pd

# =========================
# CONFIGURATION
# =========================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent / "data" / "processed"

MOVIES_FILE = DATA_DIR / "movies_clean.csv"
EMBEDDINGS_FILE = DATA_DIR / "movie_embeddings.npz"

TAU = 10
K = 10
SAMPLE_SIZE = 100
RANDOM_SEED = 42

# =========================
# LOAD DATA
# =========================

print("Loading movie dataset...")

movies = pd.read_csv(MOVIES_FILE)

embeddings = np.load(EMBEDDINGS_FILE, allow_pickle=True)

movie_ids = embeddings["movie_ids"]
genre_embeddings = embeddings["genre_embeddings"]
release_years = embeddings["release_years"]

print("Movies loaded:", len(movies))
print("Genre embeddings:", genre_embeddings.shape)

# =========================
# GENRE SETS
# =========================

def get_genres(row):
    genres = {str(row["genre_primary"])}

    if pd.notna(row["genre_secondary"]):
        genres.add(str(row["genre_secondary"]))

    return genres

genre_sets = movies.apply(get_genres, axis=1).tolist()

# =========================
# SIMILARITY FUNCTIONS
# =========================

def jaccard_similarity(a, b):
    intersection = len(a & b)
    union = len(a | b)

    return intersection / union if union else 0.0


def year_similarity(year_a, year_b):
    return np.exp(-abs(year_a - year_b) / TAU)


def minmax_normalize(scores):
    min_value = scores.min()
    max_value = scores.max()

    if max_value == min_value:
        return np.zeros_like(scores)

    return (scores - min_value) / (max_value - min_value)


# =========================
# BUILD SIMILARITY MATRICES
# =========================

print("\nCalculating similarity matrices...")

n = len(movies)

genre_sim = np.zeros((n, n))
year_sim = np.zeros((n, n))

for i in range(n):
    for j in range(n):

        genre_sim[i, j] = jaccard_similarity(
            genre_sets[i],
            genre_sets[j]
        )

        year_sim[i, j] = year_similarity(
            release_years[i],
            release_years[j]
        )

print("Similarity matrices completed.")

# =========================
# CONTENT SCORE SCENARIOS
# =========================

scenario_weights = {
    "A_75_25": (0.75, 0.25),
    "B_60_40": (0.60, 0.40),
}

content_scores = {}

for scenario, (genre_weight, year_weight) in scenario_weights.items():

    content_scores[scenario] = (
        genre_weight * genre_sim
        + year_weight * year_sim
    )

# =========================
# EVALUATION SAMPLE
# =========================

rng = np.random.default_rng(RANDOM_SEED)

sample_indices = np.linspace(
    0,
    n - 1,
    SAMPLE_SIZE,
    dtype=int
)

# =========================
# RANKING METRICS
# =========================

def dcg_at_k(relevance, k):
    relevance = np.asarray(relevance[:k])

    discounts = np.log2(
        np.arange(2, len(relevance) + 2)
    )

    return np.sum(relevance / discounts)


def ndcg_at_k(relevance, k):
    actual_dcg = dcg_at_k(relevance, k)

    ideal_relevance = np.sort(relevance)[::-1][:k]

    ideal_dcg = dcg_at_k(ideal_relevance, k)

    return actual_dcg / ideal_dcg if ideal_dcg > 0 else 0.0


# =========================
# EVALUATION
# =========================

results = []

print("\n=== CONTENT-BASED EVALUATION ===")

for scenario, score_matrix in content_scores.items():

    jaccard_values = []
    ndcg_values = []
    year_differences = []

    for idx in sample_indices:

        candidate_indices = np.array([
            j for j in range(n) if j != idx
        ])

        scores = score_matrix[idx, candidate_indices]

        top_indices = candidate_indices[
            np.argsort(scores)[::-1][:K]
        ]

        # Genre relevance as proxy ground truth
        relevance = np.array([
            jaccard_similarity(
                genre_sets[idx],
                genre_sets[j]
            )
            for j in top_indices
        ])

        jaccard_values.append(relevance.mean())

        all_relevance = np.array([
            jaccard_similarity(
                genre_sets[idx],
                genre_sets[j]
            )
            for j in candidate_indices
        ])

        ranked_relevance = np.array([
             jaccard_similarity(
                 genre_sets[idx],
                genre_sets[j]
            )
             for j in top_indices
        ])

        ndcg_values.append(
            ndcg_at_k(ranked_relevance, K)
        )

        year_differences.append(
            np.mean(
                np.abs(
                    release_years[idx]
                    - release_years[top_indices]
                )
            )
        )

    results.append({
        "Scenario": scenario,
        "Mean Jaccard@10": np.mean(jaccard_values),
        "Std Jaccard@10": np.std(jaccard_values),
        "Mean NDCG@10": np.mean(ndcg_values),
        "Std NDCG@10": np.std(ndcg_values),
        "Mean Year Difference": np.mean(year_differences)
    })

# =========================
# JACCARD-ONLY BASELINE
# =========================

jaccard_results = []

for idx in sample_indices:

    candidates = np.array([
        j for j in range(n) if j != idx
    ])

    scores = genre_sim[idx, candidates]

    top_indices = candidates[
        np.argsort(scores)[::-1][:K]
    ]

    relevance = np.array([
        jaccard_similarity(
            genre_sets[idx],
            genre_sets[j]
        )
        for j in top_indices
    ])

    ranked_relevance = np.array([
    jaccard_similarity(
        genre_sets[idx],
        genre_sets[j]
    )
    for j in top_indices
])

jaccard_results.append({
    "Mean Jaccard@10": relevance.mean(),
    "NDCG@10": ndcg_at_k(ranked_relevance, K)
})

baseline = {
    "Scenario": "Jaccard_Only",
    "Mean Jaccard@10": np.mean([
        x["Mean Jaccard@10"]
        for x in jaccard_results
    ]),
    "Std Jaccard@10": np.std([
        x["Mean Jaccard@10"]
        for x in jaccard_results
    ]),
    "Mean NDCG@10": np.mean([
        x["NDCG@10"]
        for x in jaccard_results
    ]),
    "Std NDCG@10": np.std([
        x["NDCG@10"]
        for x in jaccard_results
    ]),
    "Mean Year Difference": np.nan
}

results.append(baseline)

# =========================
# OUTPUT
# =========================

results_df = pd.DataFrame(results)

print("\n=== FINAL COMPARISON TABLE ===")
print(results_df.round(4).to_string(index=False))

OUTPUT_FILE = DATA_DIR / "content_evaluation_results.csv"

results_df.to_csv(OUTPUT_FILE, index=False)

print("\nEvaluation saved to:")
print(OUTPUT_FILE)