# Netflix-Style Movie Recommendation System

A research prototype developed to study the effects of interactive explainability and user contestability on trust calibration in a movie recommendation system.

## Research Conditions

The prototype consists of three experimental conditions:

- **Condition A:** Movie recommendations only.
- **Condition B:** Movie recommendations with explanations.
- **Condition C:** Movie recommendations with explanations and user preference correction.

## Tech Stack

- Python 3.11
- FastAPI
- Aspect Aware Sentence-BERT (SBERT)
- Neural Collaborative Filtering (NCF)
- PyTorch
- Pandas
- PostgreSQL (Supabase on Render) or SQLite (local development)

## Project Structure

```text
Research_Methodology_Netflix/
├── backend/
│   ├── main.py
│   ├── recommendation_engine.py
│   ├── sbert_model.py
│   ├── ncf_model.py
│   ├── models/
│   │   └── ncf_best.pth
│   └── requirements.txt
├── data/
│   └── processed/
│       ├── movies_clean.csv
│       ├── movie_embeddings.npz
│       ├── ncf_interactions.csv
│       └── ...
├── .gitignore
└── README.md
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/nindyab260/Research_Methodology_Netflix.git
cd Research_Methodology_Netflix
```

### 2. Create a virtual environment

```bash
python3 -m venv backend/.venv
```

### 3. Activate the virtual environment

For macOS/Linux:

```bash
source backend/.venv/bin/activate
```

### 4. Install dependencies

```bash
pip install --upgrade pip
pip install -r backend/requirements.txt
```

## Environment Variables

Copy `backend/.env.example` to `backend/.env` and fill it in. Never commit `.env`.
On a hosting service, set the same variables in its dashboard.

To download the experiment logs, send `ADMIN_TOKEN` in the `X-Admin-Token` header to `/debug-logs`.

## Run the Backend

Navigate to the backend directory:

```bash
cd backend
```

Start the FastAPI development server:

```bash
uvicorn main:app --reload
```

The API will be available at:

- API: http://127.0.0.1:8000
- Interactive API documentation: http://127.0.0.1:8000/docs
- Health check: http://127.0.0.1:8000/health

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API information |
| GET | `/health` | Backend health check |
| GET | `/api/movies` | Retrieve movie data |
| GET | `/api/genres` | Retrieve available genres |
| POST | `/api/session` | Create a new experiment session |
| GET | `/api/recommendations` | Retrieve movie recommendations |
| POST | `/api/correction` | Submit preference corrections (Condition C) |
| POST | `/api/feedback` | Submit recommendation feedback |

## Experiment Session

Each experiment session receives a unique session ID.

The session ID is used to maintain user preference corrections and associate experiment events with the correct session.

Preference corrections are stored in the configured database.

### Render and Supabase

Export any existing SQLite data and JSONL logs before restarting or deploying.
Existing records are not imported automatically.

1. In Supabase, open Connect and select Session pooler. Copy all fields from
   the same connection, including the full username (usually postgres.PROJECT_REF).
2. Set PGHOST, PGPORT, PGDATABASE, PGUSER and PGPASSWORD on the Render backend
   Web Service only. Use the raw database password, not an API key. No URL encoding
   or DATABASE_URL is required. Set ALLOWED_ORIGINS to the frontend origin.
3. Deploy the updated backend. The role must be able to create the research
   schema and its tables. Keep this schema outside the exposed Data API schemas.
4. Check GET /health for "database": "postgresql". In Supabase SQL Editor run
   `SELECT count(*) FROM research.participants;` and
   `SELECT count(*) FROM research.experiment_logs;` to verify writes.
   Corrections are stored in research.session_preferences.

Render requires PostgreSQL. Locally, leave all database variables unset or
empty for SQLite and JSONL. GET /debug-logs requires X-Admin-Token matching
ADMIN_TOKEN and returns JSONL in either mode.

## Notes

- Run the backend from the `backend` directory.
- Keep the `data/` directory and trained model file available because the recommendation engine depends on them.
- The virtual environment, local database, and experiment logs are excluded from Git tracking.
- This project is a research prototype and is intended for experimental evaluation.
