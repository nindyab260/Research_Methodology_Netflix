import sqlite3
import json
import uuid
from datetime import datetime
from fastapi.testclient import TestClient
import os
import tempfile

# Keep the SQLite fixture isolated from deployed data and backend/.env.
_fixture_dir = tempfile.TemporaryDirectory()
os.environ["STORAGE_DIR"] = _fixture_dir.name
for key in ("RENDER", "DATABASE_URL", "PGHOST", "PGPORT", "PGDATABASE", "PGUSER", "PGPASSWORD"):
    os.environ[key] = ""

from main import app, DB_FILE, engine, POSTGRES
if POSTGRES:
    raise RuntimeError("This fixture requires local SQLite")

client = TestClient(app)
test_id = uuid.uuid4().hex[:10]

with sqlite3.connect(DB_FILE) as conn:
    used_users = {
        row[0] for row in conn.execute(
            "SELECT user_id FROM participants"
        ).fetchall()
    }

available_users = [
    user for user in engine.user_mapping
    if user not in used_users
][:3]

assert len(available_users) == 3

genre = next(
    str(value).strip()
    for value in engine.movies["genre_primary"].dropna().unique()
    if str(value).strip()
)

sessions = []

try:
    with sqlite3.connect(DB_FILE) as conn:
        for condition, user_id in zip(["A", "B", "C"], available_users):
            session_id = f"test-session-{test_id}-{condition}"
            sessions.append(session_id)

            conn.execute(
                """
                INSERT INTO participants
                (participant_key, session_id, user_id, condition,
                 created_at, preferred_genres)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    f"test-key-{test_id}-{condition}",
                    session_id,
                    user_id,
                    condition,
                    datetime.now().isoformat(),
                    json.dumps([genre])
                )
            )

    for condition, session_id in zip(["A", "B", "C"], sessions):
        response = client.post(
            "/api/feedback",
            json={
                "session_id": session_id,
                "movie_id": "test_movie",
                "feedback": "accept"
            }
        )
        assert response.status_code == 200, response.text
        print(f"PASS: Feedback condition {condition}")

    for condition, session_id in zip(["A", "B"], sessions[:2]):
        response = client.post(
            "/api/correction",
            json={
                "session_id": session_id,
                "remove_genre": genre
            }
        )
        assert response.status_code == 403, response.text
        print(f"PASS: Correction blocked for condition {condition}")

    response = client.post(
        "/api/correction",
        json={
            "session_id": sessions[2],
            "remove_genre": genre
        }
    )
    assert response.status_code == 200, response.text
    print("PASS: Correction allowed for condition C")

    response = client.post(
        "/api/feedback",
        json={
            "session_id": "unknown-test-session",
            "movie_id": "test_movie",
            "feedback": "accept"
        }
    )
    assert response.status_code == 404
    print("PASS: Unknown session rejected")

    print("\nALL INTEGRATION TESTS PASSED")

finally:
    with sqlite3.connect(DB_FILE) as conn:
        for session_id in sessions:
            conn.execute(
                "DELETE FROM session_preferences WHERE session_id = ?",
                (session_id,)
            )
            conn.execute(
                "DELETE FROM participants WHERE session_id = ?",
                (session_id,)
            )
