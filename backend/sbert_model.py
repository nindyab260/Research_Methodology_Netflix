
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer


# ==========================================
# 1. PATH CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent / "data" / "processed"

INPUT_FILE = DATA_DIR / "movies_clean.csv"
OUTPUT_FILE = DATA_DIR / "movie_embeddings.npz"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


# ==========================================
# 2. LOAD DATASET
# ==========================================

print("Loading movie dataset...")

df = pd.read_csv(INPUT_FILE)

print(f"Total movies: {len(df)}")


# ==========================================
# 3. PREPARE ASPECT TEXTS
# ==========================================

def create_genre_text(row):
    genres = [str(row["genre_primary"])]

    secondary = row["genre_secondary"]

    if pd.notna(secondary):
        secondary = str(secondary)

        if secondary not in genres:
            genres.append(secondary)

    return f"Movie genres: {', '.join(genres)}"


genre_texts = df.apply(create_genre_text, axis=1).tolist()

content_type_texts = [
    f"Content type: {value}"
    for value in df["content_type"].tolist()
]


# ==========================================
# 4. SELECT COMPUTATION DEVICE
# ==========================================

if torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"

print(f"Using device: {device}")


# ==========================================
# 5. LOAD SBERT MODEL
# ==========================================

print("Loading Sentence Transformer model...")

model = SentenceTransformer(
    MODEL_NAME,
    device=device
)


# ==========================================
# 6. GENERATE ASPECT EMBEDDINGS
# ==========================================

print("Generating genre embeddings...")

genre_embeddings = model.encode(
    genre_texts,
    batch_size=32,
    show_progress_bar=True,
    normalize_embeddings=True,
    convert_to_numpy=True
)

print("Generating content type embeddings...")

content_type_embeddings = model.encode(
    content_type_texts,
    batch_size=32,
    show_progress_bar=True,
    normalize_embeddings=True,
    convert_to_numpy=True
)


# ==========================================
# 7. SAVE EMBEDDINGS
# ==========================================

np.savez_compressed(
    OUTPUT_FILE,
    movie_ids=df["movie_id"].to_numpy(),
    titles=df["title"].to_numpy(),
    genre_embeddings=genre_embeddings,
    content_type_embeddings=content_type_embeddings,
    release_years=df["release_year"].to_numpy()
)

print("\nEmbedding generation completed!")
print(f"Genre embeddings shape: {genre_embeddings.shape}")
print(f"Content type embeddings shape: {content_type_embeddings.shape}")
print(f"Output saved to: {OUTPUT_FILE}")
