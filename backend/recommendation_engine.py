
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ncf_model import NCF


# ==========================================
# PATHS AND CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"

MOVIES_FILE = DATA_DIR / "movies_clean.csv"
INTERACTIONS_FILE = DATA_DIR / "ncf_train_sampled.csv"
EMBEDDINGS_FILE = DATA_DIR / "movie_embeddings.npz"
CHECKPOINT_FILE = MODEL_DIR / "ncf_best.pth"

TOP_K = 10

DEVICE = torch.device("cpu")


# ==========================================
# RECOMMENDATION ENGINE
# ==========================================

class RecommendationEngine:

    def __init__(self):

        print("Loading recommendation engine...")

        # Load movie metadata
        self.movies = pd.read_csv(MOVIES_FILE)

        # Load SBERT embeddings
        embedding_data = np.load(
            EMBEDDINGS_FILE,
            allow_pickle=True
        )

        self.movie_ids = embedding_data["movie_ids"]
        self.genre_embeddings = embedding_data["genre_embeddings"]

        # Verify movie ordering
        if not np.array_equal(
            self.movies["movie_id"].astype(str).values,
            self.movie_ids.astype(str)
        ):
            raise ValueError(
                "Movie ordering mismatch between dataset and SBERT embeddings."
            )

        # Load training interactions
        self.train = pd.read_csv(INTERACTIONS_FILE)

        self.train_positive = self.train[
            self.train["label"] == 1
        ].copy()

        # User ID mapping
        self.user_mapping = (
            self.train_positive
            .drop_duplicates("user_idx")
            .set_index("user_idx")
            .index
        )

        self.user_ids = pd.read_csv(
            DATA_DIR / "ncf_interactions.csv",
            usecols=["user_id", "user_idx"]
        ).drop_duplicates()

        self.user_mapping = dict(
            zip(
                self.user_ids["user_id"],
                self.user_ids["user_idx"]
            )
        )

        # User interaction history
        self.user_history = (
            self.train_positive
            .groupby("user_idx")["movie_idx"]
            .apply(set)
            .to_dict()
        )

        # Load trained NCF checkpoint
        checkpoint = torch.load(
            CHECKPOINT_FILE,
            map_location=DEVICE,
            weights_only=False
        )

        self.model = NCF(
            num_users=checkpoint["num_users"],
            num_movies=checkpoint["num_movies"],
            embedding_dim=checkpoint["embedding_dim"]
        )

        self.model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        self.model.to(DEVICE)
        self.model.eval()

        print("Recommendation engine loaded.")
        print("Movies:", len(self.movies))
        print("Users:", len(self.user_mapping))

    # ======================================
    # SCORE NORMALIZATION
    # ======================================

    @staticmethod
    def percentile_normalize(scores):

        scores = np.asarray(scores, dtype=float)

        if len(scores) <= 1:
            return np.zeros(len(scores))

        order = np.argsort(np.argsort(scores))

        return order / (len(scores) - 1)

    # ======================================
    # USER HISTORY
    # ======================================

    def get_user_history(self, user_idx):

        indices = self.user_history.get(user_idx, set())

        return sorted(indices)

    # ======================================
    # SBERT CONTENT SCORES
    # ======================================

    def calculate_sbert_scores(
        self,
        user_idx,
        candidates,
        preferred_genres=None
    ):
        profiles = []

        # Build profile from user interaction history
        history = self.get_user_history(user_idx)

        if history:
            history_profile = self.genre_embeddings[history].mean(axis=0)
            profiles.append(history_profile)

        # Build profile from respondent's selected genres
        preferred_genres = {
            str(g).casefold()
            for g in (preferred_genres or [])
        }

        if preferred_genres:
            primary = (
                self.movies["genre_primary"]
                .fillna("")
                .str.casefold()
            )

            secondary = (
                self.movies["genre_secondary"]
                .fillna("")
                .str.casefold()
            )

            mask = (
                primary.isin(preferred_genres)
                | secondary.isin(preferred_genres)
            )

            preference_indices = np.flatnonzero(mask.to_numpy())

            if len(preference_indices) > 0:
                preference_profile = self.genre_embeddings[
                    preference_indices
                ].mean(axis=0)

                profiles.append(preference_profile)

        if not profiles:
            return np.zeros(len(candidates))

        user_profile = np.mean(profiles, axis=0)
        norm = np.linalg.norm(user_profile)

        if norm == 0:
            return np.zeros(len(candidates))

        user_profile = user_profile / norm
        candidate_embeddings = self.genre_embeddings[candidates]

        return candidate_embeddings @ user_profile

    # ======================================
    # NCF SCORES
    # ======================================

    def calculate_ncf_scores(self, user_idx, candidates):

        user_tensor = torch.full(
            (len(candidates),),
            user_idx,
            dtype=torch.long,
            device=DEVICE
        )

        movie_tensor = torch.tensor(
            candidates,
            dtype=torch.long,
            device=DEVICE
        )

        with torch.no_grad():

            scores = self.model(
                user_tensor,
                movie_tensor
            )

        return scores.cpu().numpy()

    # ======================================
    # RECOMMENDATIONS
    # ======================================

    def recommend(
        self,
        user_id="user_00001",
        top_k=TOP_K,
        sbert_weight=0.5,
        ncf_weight=0.5,
        excluded_genres=None,
        preferred_genres=None
    ):

        if user_id not in self.user_mapping:
            raise ValueError(
                f"Unknown user_id: {user_id}"
            )

        user_idx = int(self.user_mapping[user_id])

        history = self.get_user_history(user_idx)

        excluded = {str(g).casefold() for g in (excluded_genres or [])}

        candidates = np.array([
            idx
            for idx in range(len(self.movies))
            if idx not in history
            and str(self.movies.iloc[idx]["genre_primary"]).casefold() not in excluded
            and (
                pd.isna(self.movies.iloc[idx]["genre_secondary"])
                or str(self.movies.iloc[idx]["genre_secondary"]).casefold() not in excluded
            )
        ])

        if len(candidates) == 0:
            return []

        # Calculate model scores
        sbert_scores = self.calculate_sbert_scores(
            user_idx,
            candidates,
            preferred_genres=preferred_genres
        )

        ncf_scores = self.calculate_ncf_scores(
            user_idx,
            candidates
        )

        # Normalize scores to comparable percentile ranks
        sbert_normalized = self.percentile_normalize(
            sbert_scores
        )

        ncf_normalized = self.percentile_normalize(
            ncf_scores
        )

        # Combined ranking score
        final_scores = (
            sbert_weight * sbert_normalized
            + ncf_weight * ncf_normalized
        )

        # Select Top K
        top_positions = np.argsort(
            final_scores
        )[::-1][:top_k]

        results = []

        for position in top_positions:

            movie_idx = int(candidates[position])

            movie = self.movies.iloc[movie_idx]

            results.append({
                "movie_id": str(movie["movie_id"]),
                "title": str(movie["title"]),
                "genre": str(movie["genre_primary"]),
                "release_year": int(movie["release_year"]),
                "sbert_score": float(sbert_scores[position]),
                "ncf_score": float(ncf_scores[position]),
                "final_score": float(final_scores[position])
            })

        return results

