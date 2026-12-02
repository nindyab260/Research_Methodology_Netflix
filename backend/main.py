
from pathlib import Path
from datetime import datetime, timezone
import json
import sqlite3
import uuid

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from recommendation_engine import RecommendationEngine


# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent / "data" / "processed"
LOG_FILE = BASE_DIR / "experiment_logs.jsonl"
DB_FILE = BASE_DIR / "experiment_data.db"

app = FastAPI(
    title="Netflix-Style Movie Recommendation API",
    description=(
        "Research prototype for recommendation, "
        "interactive explainability, and user contestability"
    ),
    version="2.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load the recommendation engine once
engine = RecommendationEngine()


# Persistent preferences isolated by session, user, and condition
def init_database():
    with sqlite3.connect(DB_FILE) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS session_preferences (
                session_id TEXT NOT NULL,
                user_id TEXT NOT NULL,
                condition TEXT NOT NULL,
                excluded_genres TEXT NOT NULL DEFAULT '[]',
                PRIMARY KEY (session_id, user_id, condition)
            )
        """)

def get_preferences(session_id, user_id, condition):
    with sqlite3.connect(DB_FILE) as conn:
        row = conn.execute(
            "SELECT excluded_genres FROM session_preferences "
            "WHERE session_id=? AND user_id=? AND condition=?",
            (session_id, user_id, condition)
        ).fetchone()
    return {"excluded_genres": json.loads(row[0]) if row else []}

def save_preferences(session_id, user_id, condition, preferences):
    with sqlite3.connect(DB_FILE) as conn:
        conn.execute(
            "INSERT INTO session_preferences VALUES (?, ?, ?, ?) "
            "ON CONFLICT(session_id, user_id, condition) DO UPDATE SET "
            "excluded_genres=excluded.excluded_genres",
            (session_id, user_id, condition,
             json.dumps(preferences["excluded_genres"]))
        )

init_database()


# ==========================================
# REQUEST MODELS
# ==========================================

class CorrectionRequest(BaseModel):
    user_id: str
    session_id: str = "default"
    condition: str = "C"
    remove_genre: str


class FeedbackRequest(BaseModel):
    user_id: str
    session_id: str = "default"
    condition: str
    movie_id: str
    feedback: str


# ==========================================
# HELPER FUNCTIONS
# ==========================================

def log_event(event):

    event["timestamp"] = datetime.now(
        timezone.utc
    ).isoformat()

    with open(LOG_FILE, "a", encoding="utf-8") as file:
        file.write(
            json.dumps(event, ensure_ascii=False) + "\n"
        )


def validate_condition(condition):

    condition = condition.upper()

    if condition not in ["A", "B", "C"]:
        raise HTTPException(
            status_code=400,
            detail="Condition must be A, B, or C"
        )

    return condition


def get_user_genres(user_id):

    if user_id not in engine.user_mapping:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown user_id: {user_id}"
        )

    user_idx = int(engine.user_mapping[user_id])
    history = engine.get_user_history(user_idx)

    user_genres = set()

    for movie_idx in history:

        movie = engine.movies.iloc[movie_idx]

        if pd.notna(movie["genre_primary"]):
            user_genres.add(str(movie["genre_primary"]))

        if pd.notna(movie["genre_secondary"]):
            user_genres.add(str(movie["genre_secondary"]))

    return sorted(user_genres)


def build_explanation(movie, user_genres):

    movie_genres = {
        str(movie["genre_primary"])
    }

    if pd.notna(movie["genre_secondary"]):
        movie_genres.add(str(movie["genre_secondary"]))

    matching_genres = sorted(
        movie_genres.intersection(user_genres)
    )

    if matching_genres:
        return (
            "This movie is recommended based on genre "
            "similarities with your interaction history: "
            + ", ".join(matching_genres) + "."
        )

    return (
        "This movie is recommended based on the combined "
        "content similarity and collaborative filtering scores."
    )


# ==========================================
# BASIC ENDPOINTS
# ==========================================

@app.get("/")
def home():

    return {
        "message": "Movie Recommendation Research Prototype",
        "status": "running",
        "version": "2.0.0"
    }


@app.post("/api/session")
def create_session():
    return {"session_id": str(uuid.uuid4())}


@app.get("/health")
def health():

    return {
        "status": "healthy",
        "engine_loaded": engine is not None
    }


@app.get("/api/movies")
def get_movies():

    movies = engine.movies.fillna("").to_dict(
        orient="records"
    )

    return {
        "total": len(movies),
        "movies": movies
    }


@app.get("/api/genres")
def get_genres():

    genres = set()

    for column in ["genre_primary", "genre_secondary"]:
        genres.update(
            engine.movies[column]
            .dropna()
            .astype(str)
            .tolist()
        )

    return {
        "genres": sorted(genres)
    }


# ==========================================
# RECOMMENDATION ENDPOINT
# ==========================================

@app.get("/api/recommendations")
def recommend(
    condition: str = "A",
    user_id: str = "user_00001",
    top_k: int = 10,
    session_id: str = "default"
):

    condition = validate_condition(condition)

    if user_id not in engine.user_mapping:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown user_id: {user_id}"
        )

    if top_k < 1 or top_k > 50:
        raise HTTPException(
            status_code=400,
            detail="top_k must be between 1 and 50"
        )

    preferences = get_preferences(session_id, user_id, condition)

    excluded_genres = preferences["excluded_genres"]

    # Same ranking engine for conditions A, B, and C
    recommendations = engine.recommend(
        user_id=user_id,
        top_k=top_k,
        excluded_genres=excluded_genres
    )

    user_genres = get_user_genres(user_id)

    results = []

    for recommendation in recommendations:

        item = dict(recommendation)

        movie = engine.movies[
            engine.movies["movie_id"].astype(str)
            == item["movie_id"]
        ].iloc[0]

        if condition in ["B", "C"]:
            item["explanation"] = build_explanation(
                movie,
                user_genres
            )

        results.append(item)

    log_event({
        "event": "recommendation_view",
        "user_id": user_id,
        "session_id": session_id,
        "condition": condition,
        "excluded_genres": excluded_genres,
        "recommended_movie_ids": [
            item["movie_id"] for item in results
        ]
    })

    return {
        "condition": condition,
        "user_id": user_id,
        "session_id": session_id,
        "total": len(results),
        "recommendations": results,
        "available_features": {
            "recommendations": True,
            "explanations": condition in ["B", "C"],
            "preference_correction": condition == "C"
        }
    }


# ==========================================
# PREFERENCE CORRECTION
# ==========================================

@app.post("/api/correction")
def correct_preference(request: CorrectionRequest):

    condition = validate_condition(request.condition)

    if condition != "C":
        raise HTTPException(
            status_code=403,
            detail="Preference correction is only available in Condition C"
        )

    if request.user_id not in engine.user_mapping:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown user_id: {request.user_id}"
        )

    available_genres = get_user_genres(request.user_id)

    remove_genre = request.remove_genre.strip()

    if remove_genre not in available_genres:
        raise HTTPException(
            status_code=400,
            detail="Genre is not present in the user's interaction profile"
        )

    preferences = get_preferences(
        request.session_id, request.user_id, "C"
    )

    if remove_genre not in preferences["excluded_genres"]:
        preferences["excluded_genres"].append(remove_genre)
        save_preferences(
            request.session_id, request.user_id, "C", preferences
        )

    log_event({
        "event": "preference_correction",
        "user_id": request.user_id,
        "session_id": request.session_id,
        "condition": "C",
        "removed_genre": remove_genre,
        "excluded_genres": preferences["excluded_genres"]
    })

    return {
        "message": "Preference correction applied",
        "user_id": request.user_id,
        "session_id": request.session_id,
        "removed_genre": remove_genre,
        "excluded_genres": preferences["excluded_genres"]
    }


# ==========================================
# USER FEEDBACK
# ==========================================

@app.post("/api/feedback")
def feedback(request: FeedbackRequest):

    condition = validate_condition(request.condition)

    if request.user_id not in engine.user_mapping:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown user_id: {request.user_id}"
        )

    if request.feedback not in ["accept", "reject"]:
        raise HTTPException(
            status_code=400,
            detail="Feedback must be 'accept' or 'reject'"
        )

    log_event({
        "event": "user_feedback",
        "user_id": request.user_id,
        "session_id": request.session_id,
        "condition": condition,
        "movie_id": request.movie_id,
        "feedback": request.feedback
    })

    return {
        "status": "logged",
        "user_id": request.user_id,
        "session_id": request.session_id,
        "movie_id": request.movie_id,
        "feedback": request.feedback
    }

