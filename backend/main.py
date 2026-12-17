
from pathlib import Path
from datetime import datetime, timezone
import json
import sqlite3
from contextlib import contextmanager, closing
import uuid
import random
import os
import secrets

import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from fastapi.responses import PlainTextResponse

from recommendation_engine import RecommendationEngine


# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent / "data" / "processed"

# Local development reads backend/.env. On a host such as Render,
# set the same variables in the dashboard instead.
load_dotenv(BASE_DIR / ".env")

PG_KEYS = ("PGHOST", "PGPORT", "PGDATABASE", "PGUSER", "PGPASSWORD")
POSTGRES = bool(os.getenv("RENDER") or any(os.getenv(k) for k in PG_KEYS) or os.getenv("DATABASE_URL"))
if POSTGRES:
    missing = [key for key in PG_KEYS if not os.getenv(key)]
    if missing:
        raise RuntimeError("Missing PostgreSQL settings: " + ", ".join(missing))
    import psycopg

# Local SQLite fallback
STORAGE_DIR = Path(os.getenv("STORAGE_DIR") or BASE_DIR)
STORAGE_DIR.mkdir(parents=True, exist_ok=True)

LOG_FILE = STORAGE_DIR / "experiment_logs.jsonl"
DB_FILE = STORAGE_DIR / "experiment_data_live.db"

# Empty ADMIN_TOKEN means the log endpoint is disabled.
ADMIN_TOKEN = os.getenv("ADMIN_TOKEN", "").strip()

ALLOWED_ORIGINS = [
    origin.strip().rstrip("/")
    for origin in os.getenv("ALLOWED_ORIGINS", "").split(",")
    if origin.strip()
] or ["*"]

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
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load the recommendation engine once
engine = RecommendationEngine()


# Persistent preferences isolated by session, user, and condition
@contextmanager
def database():
    if POSTGRES:
        # libpq reads the five PG variables directly, including the raw password.
        with psycopg.connect(sslmode="require", connect_timeout=10,
                             prepare_threshold=None) as conn:
            conn.execute("SET LOCAL search_path TO research")
            yield conn
    else:
        with closing(sqlite3.connect(DB_FILE, timeout=30)) as conn, conn:
            yield conn


def query(conn, sql, params):
    # All parameterized statements below use ? exclusively as bind markers.
    return conn.execute(sql.replace("?", "%s") if POSTGRES else sql, params)


def init_database():
    with database() as conn:
        if POSTGRES:
            conn.execute("CREATE SCHEMA IF NOT EXISTS research")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS experiment_logs (
                    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                    event JSONB NOT NULL
                )
            """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS session_preferences (
                session_id TEXT NOT NULL,
                user_id TEXT NOT NULL,
                condition TEXT NOT NULL,
                excluded_genres TEXT NOT NULL DEFAULT '[]',
                PRIMARY KEY (session_id, user_id, condition)
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS participants (
                participant_key TEXT PRIMARY KEY,
                session_id TEXT NOT NULL UNIQUE,
                user_id TEXT NOT NULL UNIQUE,
                condition TEXT NOT NULL,
                created_at TEXT NOT NULL,
                preferred_genres TEXT NOT NULL DEFAULT '[]'
            )
        """)

        if POSTGRES:
            return
        # Migrate existing databases if the column is missing
        columns = {
            row[1] for row in conn.execute("PRAGMA table_info(participants)")
        }
        if "preferred_genres" not in columns:
            conn.execute(
                "ALTER TABLE participants "
                "ADD COLUMN preferred_genres TEXT NOT NULL DEFAULT '[]'"
            )

def get_preferences(session_id, user_id, condition):
    with database() as conn:
        row = query(conn,
            "SELECT excluded_genres FROM session_preferences "
            "WHERE session_id=? AND user_id=? AND condition=?",
            (session_id, user_id, condition)
        ).fetchone()
    return {"excluded_genres": json.loads(row[0]) if row else []}

def save_preferences(session_id, user_id, condition, preferences):
    with database() as conn:
        query(conn,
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

class SessionRequest(BaseModel):
    participant_key: str


class PreferencesRequest(BaseModel):
    participant_key: str
    session_id: str
    user_id: str
    preferred_genres: list[str]


class CorrectionRequest(BaseModel):
    session_id: str
    remove_genre: str


class FeedbackRequest(BaseModel):
    session_id: str
    movie_id: str
    feedback: str


# ==========================================
# HELPER FUNCTIONS
# ==========================================

def log_event(event, conn=None):

    event["timestamp"] = datetime.now(
        timezone.utc
    ).isoformat()

    if POSTGRES:
        from psycopg.types.json import Jsonb
        sql = "INSERT INTO experiment_logs (event) VALUES (%s)"
        if conn is not None:
            conn.execute(sql, (Jsonb(event),))
        else:
            with database() as db:
                db.execute(sql, (Jsonb(event),))
        return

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
def create_session(request: SessionRequest):

    participant_key = request.participant_key.strip()

    if len(participant_key) < 8 or len(participant_key) > 128:
        raise HTTPException(status_code=400, detail="Invalid participant key")

    with database() as conn:
        conn.execute("LOCK TABLE participants IN SHARE ROW EXCLUSIVE MODE"
                     if POSTGRES else "BEGIN IMMEDIATE")

        existing = query(conn,
            "SELECT session_id, user_id, condition FROM participants "
            "WHERE participant_key=?",
            (participant_key,)
        ).fetchone()

        if existing:
            return {
                "session_id": existing[0],
                "user_id": existing[1],
                "condition": existing[2],
                "existing_participant": True
            }

        counts = {
            c: query(conn,
                "SELECT COUNT(*) FROM participants WHERE condition=?", (c,)
            ).fetchone()[0]
            for c in ["A", "B", "C"]
        }

        eligible = [c for c in ["A", "B", "C"] if counts[c] < 53]

        if not eligible:
            raise HTTPException(
                status_code=409,
                detail="The study has reached its target of 159 participants"
            )

        minimum = min(counts[c] for c in eligible)
        condition = random.choice([c for c in eligible if counts[c] == minimum])

        used_users = {
            row[0] for row in conn.execute(
                "SELECT user_id FROM participants"
            ).fetchall()
        }
        available_users = sorted(
            uid for uid in engine.user_mapping if uid not in used_users
        )

        if not available_users:
            raise HTTPException(
                status_code=409,
                detail="No unused recommendation profiles are available"
            )

        user_id = available_users[0]
        session_id = str(uuid.uuid4())
        created_at = datetime.now(timezone.utc).isoformat()

        query(conn,
            "INSERT INTO participants "
            "(participant_key, session_id, user_id, condition, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (participant_key, session_id, user_id, condition, created_at)
        )

        log_event({
            "event": "participant_assigned",
            "participant_key": participant_key,
            "session_id": session_id,
            "user_id": user_id,
            "condition": condition
        }, conn)

    return {
        "session_id": session_id,
        "user_id": user_id,
        "condition": condition,
        "existing_participant": False
    }


@app.post("/api/preferences")
def save_initial_preferences(request: PreferencesRequest):

    participant_key = request.participant_key.strip()

    with database() as conn:
        participant = query(conn,
            "SELECT session_id, user_id, condition FROM participants "
            "WHERE participant_key=?",
            (participant_key,)
        ).fetchone()

        if not participant:
            raise HTTPException(status_code=404, detail="Participant not found")

        if participant[0] != request.session_id or participant[1] != request.user_id:
            raise HTTPException(status_code=403, detail="Participant session mismatch")

        available_genres = {
            str(value).strip().casefold(): str(value).strip()
            for column in ["genre_primary", "genre_secondary"]
            for value in engine.movies[column].dropna().unique()
        }

        selected = []
        for genre in request.preferred_genres:
            canonical = available_genres.get(str(genre).strip().casefold())
            if canonical is None:
                raise HTTPException(
                    status_code=400,
                    detail=f"Unknown genre: {genre}"
                )
            if canonical not in selected:
                selected.append(canonical)

        if len(selected) < 2:
            raise HTTPException(
                status_code=400,
                detail="Select at least two genres"
            )

        query(conn,
            "UPDATE participants SET preferred_genres=? "
            "WHERE participant_key=?",
            (json.dumps(selected), participant_key)
        )

        log_event({
            "event": "initial_preferences_saved",
            "user_id": request.user_id,
            "session_id": request.session_id,
            "condition": participant[2],
            "preferred_genres": selected
        }, conn)

    return {
        "message": "Initial preferences saved",
        "preferred_genres": selected
    }


@app.get("/health")
def health():
    with database() as conn:
        conn.execute("SELECT 1 FROM participants LIMIT 1")

    return {
        "status": "healthy",
        "database": "postgresql" if POSTGRES else "sqlite",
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

@app.get(
    "/debug-logs",
    response_class=PlainTextResponse,
    include_in_schema=False
)
def read_jsonl_logs(x_admin_token: str = Header(default="")):

    # Answer 404 so outsiders cannot tell the endpoint exists
    if not ADMIN_TOKEN or not secrets.compare_digest(
        x_admin_token.encode(), ADMIN_TOKEN.encode()
    ):
        raise HTTPException(status_code=404, detail="Not Found")

    if POSTGRES:
        with database() as conn:
            rows = conn.execute("SELECT event::text FROM experiment_logs ORDER BY id")
            return "".join(row[0] + "\n" for row in rows)

    if not LOG_FILE.exists():
        raise HTTPException(status_code=404, detail="Log file not found")

    return LOG_FILE.read_text(encoding="utf-8")


@app.get("/api/recommendations")
def recommend(
    session_id: str,
    top_k: int = 10
):

    with database() as conn:
        participant = query(conn,
            "SELECT user_id, condition, preferred_genres "
            "FROM participants WHERE session_id=?",
            (session_id,)
        ).fetchone()

    if not participant:
        raise HTTPException(
            status_code=404,
            detail="Participant session not found"
        )

    user_id, condition, saved_genres = participant
    condition = validate_condition(condition)
    preferred_genres = json.loads(saved_genres or "[]")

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
        excluded_genres=excluded_genres,
        preferred_genres=preferred_genres
    )

    user_genres = set(get_user_genres(user_id)) | set(preferred_genres)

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
        "preferred_genres": preferred_genres,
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

    # Retrieve participant identity and condition from the database.
    with database() as conn:
        participant = query(conn,
            """
            SELECT user_id, condition, preferred_genres
            FROM participants
            WHERE session_id = ?
            """,
            (request.session_id,)
        ).fetchone()

    if participant is None:
        raise HTTPException(
            status_code=404,
            detail="Participant session not found"
        )

    user_id, condition, stored_genres = participant

    # Only Condition C can correct preferences.
    if condition != "C":
        raise HTTPException(
            status_code=403,
            detail="Preference correction is only available in Condition C"
        )

    if user_id not in engine.user_mapping:
        raise HTTPException(
            status_code=404,
            detail="Participant user profile not found"
        )

    selected_genres = json.loads(stored_genres or "[]")

    available_genres = {
        str(value).strip().casefold(): str(value).strip()
        for column in ["genre_primary", "genre_secondary"]
        for value in engine.movies[column].dropna().unique()
    }

    remove_key = request.remove_genre.strip().casefold()
    remove_genre = available_genres.get(remove_key)

    if not remove_genre or remove_genre not in selected_genres:
        raise HTTPException(
            status_code=400,
            detail="Genre must be one of the participant's selected preferences"
        )

    preferences = get_preferences(
        request.session_id, user_id, condition
    )

    if remove_genre not in preferences["excluded_genres"]:
        preferences["excluded_genres"].append(remove_genre)
        save_preferences(
            request.session_id, user_id, condition, preferences
        )

    log_event({
        "event": "preference_correction",
        "user_id": user_id,
        "session_id": request.session_id,
        "condition": condition,
        "preferred_genres": selected_genres,
        "removed_genre": remove_genre,
        "excluded_genres": preferences["excluded_genres"]
    })

    return {
        "message": "Preference correction applied",
        "user_id": user_id,
        "session_id": request.session_id,
        "removed_genre": remove_genre,
        "excluded_genres": preferences["excluded_genres"]
    }


# ==========================================
# USER FEEDBACK
# ==========================================

@app.post("/api/feedback")
def feedback(request: FeedbackRequest):

    with database() as conn:
        participant = query(conn,
            """
            SELECT user_id, condition
            FROM participants
            WHERE session_id = ?
            """,
            (request.session_id,)
        ).fetchone()

    if participant is None:
        raise HTTPException(
            status_code=404,
            detail="Participant session not found"
        )

    user_id, condition = participant

    if user_id not in engine.user_mapping:
        raise HTTPException(
            status_code=404,
            detail="Participant user profile not found"
        )

    if request.feedback not in ["accept", "reject"]:
        raise HTTPException(
            status_code=400,
            detail="Feedback must be 'accept' or 'reject'"
        )

    log_event({
        "event": "user_feedback",
        "user_id": user_id,
        "session_id": request.session_id,
        "condition": condition,
        "movie_id": request.movie_id,
        "feedback": request.feedback
    })

    return {
        "status": "logged",
        "user_id": user_id,
        "session_id": request.session_id,
        "movie_id": request.movie_id,
        "feedback": request.feedback
    }

