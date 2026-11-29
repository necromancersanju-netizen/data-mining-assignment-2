"""
Book-Crossing Recommender System built on a Bronze-Silver-Gold Medallion Data Lake.

Executes all six stages end-to-end:
1. Bronze ingestion (raw CSVs -> untouched Parquet with ingestion_timestamp)
2. Bronze EDA metrics collection & chart generation
3. Silver cleaning, normalization, referential filtering, and k-core pruning
4. Gold model-ready sparse matrix, lookups, and user/book aggregates
5. Item-Based Collaborative Filtering with cosine NearestNeighbors
6. Demo verification outputs and visualization artifacts
"""

from __future__ import annotations

import html
import json
import re
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.neighbors import NearestNeighbors

DATASET_URL = "https://cdn.freecodecamp.org/project-data/books/book-crossings.zip"
MIN_RATINGS_THRESHOLD = 10
HIGH_RATING_CUTOFF = 7


def ensure_directories(base_dir: Path) -> dict[str, Path]:
    """Create Medallion lake folders and output directories if absent."""
    dirs = {
        "raw": base_dir / "raw",
        "bronze": base_dir / "bronze",
        "silver": base_dir / "silver",
        "gold": base_dir / "gold",
        "assets": base_dir / "assets",
        "outputs": base_dir / "outputs",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs


def download_and_extract_dataset(raw_dir: Path) -> dict[str, Path]:
    """Download the Book-Crossing zip archive and extract the three CSVs if needed."""
    expected_files = {
        "users": raw_dir / "BX-Users.csv",
        "books": raw_dir / "BX-Books.csv",
        "ratings": raw_dir / "BX-Book-Ratings.csv",
    }
    if all(p.exists() for p in expected_files.values()):
        return expected_files

    zip_path = raw_dir / "book-crossings.zip"
    if not zip_path.exists():
        print(f"Downloading Book-Crossing dataset from {DATASET_URL} ...")
        urllib.request.urlretrieve(DATASET_URL, zip_path)

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(raw_dir)
    return expected_files


def clean_title_text(series: pd.Series) -> pd.Series:
    """Unescape HTML entities, collapse whitespace, and standardize title casing."""
    def _norm(val: Any) -> Any:
        if pd.isna(val):
            return pd.NA
        unescaped = html.unescape(str(val))
        collapsed = re.sub(r"\s+", " ", unescaped).strip()
        if not collapsed:
            return pd.NA
        return re.sub(
            r"(^|[\s(\[\"/])([a-z])",
            lambda m: m.group(1) + m.group(2).upper(),
            collapsed.lower(),
        )

    return series.map(_norm)


def clean_lower_text(series: pd.Series) -> pd.Series:
    """Strip extra spaces and standardize text to lowercase."""
    def _norm(val: Any) -> Any:
        if pd.isna(val):
            return pd.NA
        collapsed = re.sub(r"\s+", " ", str(val)).strip().lower()
        return collapsed if collapsed else pd.NA

    return series.map(_norm)


def split_location(series: pd.Series) -> pd.DataFrame:
    """Split comma-delimited Location strings into city, state, and country columns."""
    cities: list[Any] = []
    states: list[Any] = []
    countries: list[Any] = []

    for val in series.fillna(""):
        parts = [re.sub(r"\s+", " ", p).strip().lower() for p in str(val).split(",")]
        parts = [p for p in parts if p != "" or len(parts) <= 3]
        if len(parts) >= 3:
            city = parts[0] or pd.NA
            country = parts[-1] or pd.NA
            state = ", ".join(p for p in parts[1:-1] if p) or pd.NA
        elif len(parts) == 2:
            city = parts[0] or pd.NA
            state = pd.NA
            country = parts[1] or pd.NA
        elif len(parts) == 1 and parts[0]:
            city = parts[0]
            state = pd.NA
            country = pd.NA
        else:
            city, state, country = pd.NA, pd.NA, pd.NA

        cities.append(city)
        states.append(state)
        countries.append(country)

    return pd.DataFrame({"city": cities, "state": states, "country": countries})


def build_bronze_layer(raw_files: dict[str, Path], bronze_dir: Path) -> dict[str, pd.DataFrame]:
    """Ingest raw CSVs untouched with semicolon separators, latin-1 encoding, and timestamps."""
    ingested_at = pd.Timestamp.now(tz="UTC")

    read_specs = {
        "users": {"path": raw_files["users"], "kwargs": {}},
        "books": {"path": raw_files["books"], "kwargs": {"escapechar": "\\"}},
        "ratings": {"path": raw_files["ratings"], "kwargs": {}},
    }

    tables: dict[str, pd.DataFrame] = {}
    for name, spec in read_specs.items():
        df = pd.read_csv(
            spec["path"],
            sep=";",
            encoding="latin-1",
            low_memory=False,
            **spec["kwargs"],
        )
        df["ingestion_timestamp"] = ingested_at
        df.to_parquet(bronze_dir / f"{name}.parquet", index=False)
        tables[name] = df

    return tables


def explore_bronze_layer(bronze_dir: Path) -> dict[str, Any]:
    """Read Bronze Parquet tables and compute EDA statistics."""
    users = pd.read_parquet(bronze_dir / "users.parquet")
    books = pd.read_parquet(bronze_dir / "books.parquet")
    ratings = pd.read_parquet(bronze_dir / "ratings.parquet")

    table_profiles = {}
    for name, df in [("users", users), ("books", books), ("ratings", ratings)]:
        table_profiles[name] = {
            "shape": list(df.shape),
            "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
            "missing": {col: int(cnt) for col, cnt in df.isna().sum().items()},
            "duplicates": int(df.duplicated().sum()),
        }

    rating_dist = {int(k): int(v) for k, v in ratings["Book-Rating"].value_counts().sort_index().items()}
    zero_ratings = rating_dist.get(0, 0)
    total_ratings = len(ratings)

    ages = users["Age"]
    years = pd.to_numeric(books["Year-Of-Publication"], errors="coerce")
    current_year = pd.Timestamp.now().year

    user_counts = ratings.groupby("User-ID")["Book-Rating"].count()
    book_counts = ratings.groupby("ISBN")["Book-Rating"].count()

    n_users_r = ratings["User-ID"].nunique()
    n_books_r = ratings["ISBN"].nunique()
    density_pct = (total_ratings / (n_users_r * n_books_r)) * 100.0
    sparsity_pct = 100.0 - density_pct

    eda_summary = {
        "tables": table_profiles,
        "ratings_distribution": rating_dist,
        "zero_ratings_count": int(zero_ratings),
        "zero_ratings_pct": round(zero_ratings / total_ratings * 100.0, 2),
        "explicit_ratings_count": int(total_ratings - zero_ratings),
        "age_stats": {
            "non_null": int(ages.notna().sum()),
            "null": int(ages.isna().sum()),
            "min": float(ages.min()),
            "median": float(ages.median()),
            "max": float(ages.max()),
            "below_5": int((ages < 5).sum()),
            "above_100": int((ages > 100).sum()),
        },
        "year_stats": {
            "min": int(years.min()),
            "median": int(years.median()),
            "max": int(years.max()),
            "zero_count": int((years == 0).sum()),
            "future_count": int((years > current_year).sum()),
        },
        "ratings_per_user": {
            "unique_users": int(len(user_counts)),
            "min": int(user_counts.min()),
            "median": float(user_counts.median()),
            "mean": round(float(user_counts.mean()), 2),
            "max": int(user_counts.max()),
            "lt_10_pct": round(float((user_counts < 10).mean() * 100.0), 2),
        },
        "ratings_per_book": {
            "unique_books": int(len(book_counts)),
            "min": int(book_counts.min()),
            "median": float(book_counts.median()),
            "mean": round(float(book_counts.mean()), 2),
            "max": int(book_counts.max()),
            "lt_10_pct": round(float((book_counts < 10).mean() * 100.0), 2),
        },
        "matrix_sparsity": {
            "unique_users_in_ratings": int(n_users_r),
            "unique_books_in_ratings": int(n_books_r),
            "observed_pairs": int(total_ratings),
            "possible_pairs": int(n_users_r * n_books_r),
            "density_pct": round(density_pct, 6),
            "sparsity_pct": round(sparsity_pct, 6),
        },
    }
    return eda_summary


def build_silver_layer(
    bronze_dir: Path,
    silver_dir: Path,
    min_ratings: int = MIN_RATINGS_THRESHOLD,
) -> tuple[dict[str, pd.DataFrame], dict[str, int]]:
    """Clean Bronze tables, enforce referential integrity, apply k-core filtering, and save to Silver."""
    users = pd.read_parquet(bronze_dir / "users.parquet").drop(columns=["ingestion_timestamp"])
    books = pd.read_parquet(bronze_dir / "books.parquet").drop(columns=["ingestion_timestamp"])
    ratings = pd.read_parquet(bronze_dir / "ratings.parquet").drop(columns=["ingestion_timestamp"])

    funnel: dict[str, int] = {"bronze_ratings": len(ratings)}

    # 1. Clean Users
    users = users.drop_duplicates(subset=["User-ID"]).copy()
    valid_ages = users["Age"].where((users["Age"] >= 5) & (users["Age"] <= 100))
    median_age = float(valid_ages.median())
    users["Age"] = valid_ages.fillna(median_age).round(1)

    loc_cols = split_location(users["Location"])
    users = pd.concat([users.drop(columns=["Location"]).reset_index(drop=True), loc_cols], axis=1)

    # 2. Clean Books
    books = books.drop(columns=["Image-URL-S", "Image-URL-M", "Image-URL-L"], errors="ignore").copy()
    books["ISBN"] = books["ISBN"].astype(str).str.strip().str.upper()
    books["Book-Title"] = clean_title_text(books["Book-Title"])
    books["Book-Author"] = clean_title_text(books["Book-Author"])
    books["Publisher"] = clean_title_text(books["Publisher"])

    current_year = pd.Timestamp.now().year
    years = pd.to_numeric(books["Year-Of-Publication"], errors="coerce")
    years = years.where((years != 0) & (years <= current_year))
    books["Year-Of-Publication"] = years.astype("Int64")
    books = books.drop_duplicates().drop_duplicates(subset=["ISBN"]).reset_index(drop=True)

    # 3. Clean Ratings
    ratings["ISBN"] = ratings["ISBN"].astype(str).str.strip().str.upper()
    ratings = ratings.drop_duplicates().drop_duplicates(subset=["User-ID", "ISBN"]).copy()
    ratings = ratings[(ratings["Book-Rating"] >= 1) & (ratings["Book-Rating"] <= 10)].copy()
    funnel["explicit_ratings"] = len(ratings)

    # Referential integrity
    ratings = ratings[
        ratings["ISBN"].isin(books["ISBN"]) & ratings["User-ID"].isin(users["User-ID"])
    ].copy()
    funnel["referential_matched"] = len(ratings)

    # Iterative k-core threshold filtering so every retained user and book has >= min_ratings
    while True:
        user_counts = ratings["User-ID"].value_counts()
        book_counts = ratings["ISBN"].value_counts()
        keep_users = user_counts[user_counts >= min_ratings].index
        keep_books = book_counts[book_counts >= min_ratings].index
        filtered = ratings[
            ratings["User-ID"].isin(keep_users) & ratings["ISBN"].isin(keep_books)
        ]
        if len(filtered) == len(ratings):
            break
        ratings = filtered

    ratings = ratings.reset_index(drop=True)
    funnel["silver_k_core_ratings"] = len(ratings)
    funnel["silver_users"] = int(ratings["User-ID"].nunique())
    funnel["silver_books"] = int(ratings["ISBN"].nunique())

    users_silver = users[users["User-ID"].isin(ratings["User-ID"])].reset_index(drop=True)
    books_silver = books[books["ISBN"].isin(ratings["ISBN"])].reset_index(drop=True)

    users_silver.to_parquet(silver_dir / "users.parquet", index=False)
    books_silver.to_parquet(silver_dir / "books.parquet", index=False)
    ratings.to_parquet(silver_dir / "ratings.parquet", index=False)

    return {"users": users_silver, "books": books_silver, "ratings": ratings}, funnel


def build_gold_layer(silver_dir: Path, gold_dir: Path) -> dict[str, Any]:
    """Create model-ready sparse rating matrix, book lookup, and user/book aggregates."""
    books = pd.read_parquet(silver_dir / "books.parquet")
    ratings = pd.read_parquet(silver_dir / "ratings.parquet")

    unique_users = np.sort(ratings["User-ID"].unique())
    unique_isbns = np.sort(ratings["ISBN"].unique())

    user_index = pd.DataFrame({"user_idx": np.arange(len(unique_users)), "User-ID": unique_users})
    book_index = pd.DataFrame({"book_idx": np.arange(len(unique_isbns)), "ISBN": unique_isbns})

    user_to_idx = dict(zip(user_index["User-ID"], user_index["user_idx"]))
    book_to_idx = dict(zip(book_index["ISBN"], book_index["book_idx"]))

    row_idx = ratings["User-ID"].map(user_to_idx).to_numpy()
    col_idx = ratings["ISBN"].map(book_to_idx).to_numpy()
    values = ratings["Book-Rating"].to_numpy(dtype=np.float32)

    user_book_matrix = sparse.csr_matrix(
        (values, (row_idx, col_idx)),
        shape=(len(unique_users), len(unique_isbns)),
        dtype=np.float32,
    )
    sparse.save_npz(gold_dir / "user_book_matrix.npz", user_book_matrix)

    user_index.to_parquet(gold_dir / "user_index.parquet", index=False)
    book_index.to_parquet(gold_dir / "book_index.parquet", index=False)

    book_lookup = book_index.merge(
        books[["ISBN", "Book-Title", "Book-Author", "Year-Of-Publication", "Publisher"]],
        on="ISBN",
        how="left",
    )
    book_lookup.to_parquet(gold_dir / "book_lookup.parquet", index=False)

    user_aggregates = (
        ratings.groupby("User-ID")["Book-Rating"]
        .agg(rating_count="count", avg_rating="mean", min_rating="min", max_rating="max")
        .reset_index()
    )
    user_aggregates["avg_rating"] = user_aggregates["avg_rating"].round(3)
    user_aggregates.to_parquet(gold_dir / "user_aggregates.parquet", index=False)

    book_aggregates = (
        ratings.groupby("ISBN")["Book-Rating"]
        .agg(rating_count="count", avg_rating="mean")
        .reset_index()
        .merge(books[["ISBN", "Book-Title", "Book-Author"]], on="ISBN", how="left")
    )
    book_aggregates["avg_rating"] = book_aggregates["avg_rating"].round(3)
    book_aggregates = book_aggregates[
        ["ISBN", "Book-Title", "Book-Author", "rating_count", "avg_rating"]
    ]
    book_aggregates.to_parquet(gold_dir / "book_aggregates.parquet", index=False)

    return {
        "matrix_shape": list(user_book_matrix.shape),
        "nnz": int(user_book_matrix.nnz),
        "density_pct": round(user_book_matrix.nnz / (user_book_matrix.shape[0] * user_book_matrix.shape[1]) * 100.0, 4),
    }


class ItemBasedBookRecommender:
    """Item-Based Collaborative Filtering recommender powered by Gold sparse matrices."""

    def __init__(self, gold_dir: Path) -> None:
        self.user_book_matrix = sparse.load_npz(gold_dir / "user_book_matrix.npz").tocsr()
        self.book_user_matrix = self.user_book_matrix.T.tocsr()

        self.user_index = pd.read_parquet(gold_dir / "user_index.parquet")
        self.book_index = pd.read_parquet(gold_dir / "book_index.parquet")
        self.book_lookup = pd.read_parquet(gold_dir / "book_lookup.parquet")
        self.book_aggregates = pd.read_parquet(gold_dir / "book_aggregates.parquet")

        self.book_meta = self.book_lookup.merge(
            self.book_aggregates[["ISBN", "rating_count", "avg_rating"]],
            on="ISBN",
            how="left",
        ).sort_values("book_idx").reset_index(drop=True)

        self.user_to_idx = dict(zip(self.user_index["User-ID"], self.user_index["user_idx"]))
        self.model = NearestNeighbors(metric="cosine", algorithm="brute")
        self.model.fit(self.book_user_matrix)

    @staticmethod
    def _norm_title(title: str) -> str:
        return re.sub(r"\s+", " ", str(title)).strip().lower()

    def _resolve_book_idx(self, book_title: str) -> int:
        query = self._norm_title(book_title)
        titles_lower = self.book_meta["Book-Title"].fillna("").str.lower()

        exact = self.book_meta[titles_lower == query]
        matches = exact if not exact.empty else self.book_meta[titles_lower.str.contains(re.escape(query), regex=True)]
        if matches.empty:
            raise ValueError(f"No book matching '{book_title}' found in Gold catalog.")

        best = matches.sort_values("rating_count", ascending=False).iloc[0]
        return int(best["book_idx"])

    def similar_books(self, book_title: str, n: int = 10) -> pd.DataFrame:
        """Return the top-n most similar books to a given book title using cosine similarity."""
        target_idx = self._resolve_book_idx(book_title)
        target_row = self.book_meta.iloc[target_idx]
        target_norm = self._norm_title(target_row["Book-Title"])

        n_fetch = min(self.book_user_matrix.shape[0], max(n * 4, 40))
        distances, indices = self.model.kneighbors(
            self.book_user_matrix[target_idx], n_neighbors=n_fetch
        )

        seen_titles = {target_norm}
        rows: list[dict[str, Any]] = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx == target_idx:
                continue
            meta = self.book_meta.iloc[int(idx)]
            norm_t = self._norm_title(meta["Book-Title"])
            if norm_t in seen_titles:
                continue
            seen_titles.add(norm_t)
            rows.append(
                {
                    "ISBN": meta["ISBN"],
                    "Book-Title": meta["Book-Title"],
                    "Book-Author": meta["Book-Author"],
                    "cosine_similarity": round(float(1.0 - dist), 4),
                    "rating_count": int(meta["rating_count"]),
                    "avg_rating": float(meta["avg_rating"]),
                }
            )
            if len(rows) >= n:
                break

        return pd.DataFrame(rows)

    def get_user_history(self, user_id: int) -> pd.DataFrame:
        """Return all books rated by user_id sorted by rating descending."""
        if user_id not in self.user_to_idx:
            raise ValueError(f"User-ID {user_id} not found in Gold index.")
        uidx = self.user_to_idx[user_id]
        row = self.user_book_matrix[uidx]
        rows = []
        for bidx, rating in zip(row.indices, row.data):
            meta = self.book_meta.iloc[int(bidx)]
            rows.append(
                {
                    "book_idx": int(bidx),
                    "ISBN": meta["ISBN"],
                    "Book-Title": meta["Book-Title"],
                    "Book-Author": meta["Book-Author"],
                    "user_rating": float(rating),
                }
            )
        return pd.DataFrame(rows).sort_values(["user_rating", "Book-Title"], ascending=[False, True]).reset_index(drop=True)

    def recommend(self, user_id: int, n: int = 10, high_rating_cutoff: float = HIGH_RATING_CUTOFF) -> pd.DataFrame:
        """Recommend top-n unread books weighted by cosine similarity and user's high ratings."""
        history = self.get_user_history(user_id)
        liked = history[history["user_rating"] >= high_rating_cutoff]
        if liked.empty:
            liked = history[history["user_rating"] >= history["user_rating"].median()]

        read_isbns = set(history["ISBN"])
        read_titles = {self._norm_title(t) for t in history["Book-Title"]}

        candidate_scores: dict[int, float] = {}
        n_neighbors = min(self.book_user_matrix.shape[0], 30)

        for _, item in liked.iterrows():
            bidx = int(item["book_idx"])
            user_rating = float(item["user_rating"])
            distances, indices = self.model.kneighbors(
                self.book_user_matrix[bidx], n_neighbors=n_neighbors
            )
            for dist, nbr_idx in zip(distances[0], indices[0]):
                nbr_idx = int(nbr_idx)
                if nbr_idx == bidx:
                    continue
                sim = 1.0 - float(dist)
                if sim <= 0:
                    continue
                candidate_scores[nbr_idx] = candidate_scores.get(nbr_idx, 0.0) + sim * user_rating

        ranked = sorted(candidate_scores.items(), key=lambda x: x[1], reverse=True)
        seen_titles = set(read_titles)
        recs: list[dict[str, Any]] = []
        for bidx, score in ranked:
            meta = self.book_meta.iloc[bidx]
            norm_t = self._norm_title(meta["Book-Title"])
            if meta["ISBN"] in read_isbns or norm_t in seen_titles:
                continue
            seen_titles.add(norm_t)
            recs.append(
                {
                    "ISBN": meta["ISBN"],
                    "Book-Title": meta["Book-Title"],
                    "Book-Author": meta["Book-Author"],
                    "weighted_score": round(score, 4),
                    "avg_rating": float(meta["avg_rating"]),
                    "rating_count": int(meta["rating_count"]),
                }
            )
            if len(recs) >= n:
                break

        return pd.DataFrame(recs)


def select_demo_users(recommender: ItemBasedBookRecommender, gold_dir: Path) -> list[int]:
    """Select three distinct users with varied reading volume and recognizable titles."""
    user_aggs = pd.read_parquet(gold_dir / "user_aggregates.parquet")
    # Pick users across low/medium/high Silver activity bands with high ratings
    candidates = []
    for lo, hi in [(12, 20), (25, 45), (60, 120)]:
        band = user_aggs[(user_aggs["rating_count"] >= lo) & (user_aggs["rating_count"] <= hi)]
        band = band[band["avg_rating"] >= 7.5].sort_values("rating_count", ascending=False)
        if not band.empty:
            candidates.append(int(band.iloc[len(band) // 3]["User-ID"]))
    return candidates


def generate_visualizations(
    bronze_dir: Path,
    silver_dir: Path,
    eda: dict[str, Any],
    funnel: dict[str, int],
    demo_results: list[dict[str, Any]],
    assets_dir: Path,
) -> None:
    """Create crisp EDA, filtering-funnel, and recommendation demo plots for README and notebook."""
    plt.rcParams.update({"figure.dpi": 140, "axes.edgecolor": "#CBD5E1", "axes.linewidth": 0.8})

    bronze_users = pd.read_parquet(bronze_dir / "users.parquet")
    bronze_books = pd.read_parquet(bronze_dir / "books.parquet")
    bronze_ratings = pd.read_parquet(bronze_dir / "ratings.parquet")
    silver_users = pd.read_parquet(silver_dir / "users.parquet")

    # 1. EDA Overview (2x2 grid)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle("Book-Crossing Bronze Layer — Exploratory Data Analysis", fontsize=14, fontweight="bold", y=0.98)

    # Panel A: Ratings 0 vs 1..10
    rc = bronze_ratings["Book-Rating"].value_counts().sort_index()
    colors = ["#94A3B8" if idx == 0 else "#2563EB" for idx in rc.index]
    axes[0, 0].bar(rc.index.astype(str), rc.values, color=colors)
    axes[0, 0].set_title("Rating Distribution (0 = Implicit vs 1–10 Explicit)")
    axes[0, 0].set_xlabel("Book Rating")
    axes[0, 0].set_ylabel("Count")
    axes[0, 0].grid(axis="y", alpha=0.25)

    # Panel B: User Ages (Bronze vs Silver normalized density)
    bronze_valid_age = bronze_users["Age"].dropna()
    bronze_valid_age = bronze_valid_age[(bronze_valid_age >= 0) & (bronze_valid_age <= 120)]
    axes[0, 1].hist(bronze_valid_age, bins=30, density=True, alpha=0.55, label="Bronze (0–120 clipped)", color="#F97316")
    axes[0, 1].hist(silver_users["Age"], bins=30, density=True, alpha=0.65, label="Silver (5–100 + median)", color="#0EA5E9")
    axes[0, 1].set_title("User Age Density (Raw Outliers vs Cleaned)")
    axes[0, 1].set_xlabel("Age")
    axes[0, 1].set_ylabel("Density")
    axes[0, 1].legend()
    axes[0, 1].grid(axis="y", alpha=0.25)

    # Panel C: Publication Year (1950..2026)
    years = pd.to_numeric(bronze_books["Year-Of-Publication"], errors="coerce")
    valid_years = years[(years >= 1950) & (years <= 2026)]
    axes[1, 0].hist(valid_years, bins=35, color="#10B981", edgecolor="white")
    axes[1, 0].set_title(f"Publication Year (1950–2026) | 0-yr={eda['year_stats']['zero_count']:,}, >2026={eda['year_stats']['future_count']}")
    axes[1, 0].set_xlabel("Year of Publication")
    axes[1, 0].set_ylabel("Books")
    axes[1, 0].grid(axis="y", alpha=0.25)

    # Panel D: Long-tail ratings per book & per user (log-log rank/hist)
    u_cnt = bronze_ratings.groupby("User-ID")["Book-Rating"].count()
    b_cnt = bronze_ratings.groupby("ISBN")["Book-Rating"].count()
    axes[1, 1].hist(np.log10(u_cnt), bins=25, alpha=0.6, label="log10(Ratings / User)", color="#6366F1")
    axes[1, 1].hist(np.log10(b_cnt), bins=25, alpha=0.6, label="log10(Ratings / Book)", color="#EC4899")
    axes[1, 1].axvline(np.log10(MIN_RATINGS_THRESHOLD), color="#111827", linestyle="--", linewidth=1.2, label=f"Threshold k={MIN_RATINGS_THRESHOLD}")
    axes[1, 1].set_title("Long-Tail Activity Distribution (Log10 Scale)")
    axes[1, 1].set_xlabel("log10(Number of Ratings)")
    axes[1, 1].set_ylabel("Count")
    axes[1, 1].legend()
    axes[1, 1].grid(axis="y", alpha=0.25)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(assets_dir / "eda_overview.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Filtering Impact & Density Gain
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))
    stages = ["Bronze Raw", "Explicit (1–10)", "Matched IDs", f"Silver (k>={MIN_RATINGS_THRESHOLD})"]
    counts = [
        funnel["bronze_ratings"],
        funnel["explicit_ratings"],
        funnel["referential_matched"],
        funnel["silver_k_core_ratings"],
    ]
    bar_colors = ["#94A3B8", "#38BDF8", "#6366F1", "#10B981"]
    bars = ax1.bar(stages, counts, color=bar_colors)
    ax1.set_title("Medallion Rating Retention Funnel")
    ax1.set_ylabel("Number of Ratings")
    ax1.tick_params(axis="x", rotation=15)
    ax1.grid(axis="y", alpha=0.25)
    for bar, val in zip(bars, counts):
        ax1.text(bar.get_x() + bar.get_width() / 2, val, f"{val:,}", ha="center", va="bottom", fontsize=9)

    bronze_density = eda["matrix_sparsity"]["density_pct"]
    silver_density = (
        funnel["silver_k_core_ratings"] / (funnel["silver_users"] * funnel["silver_books"]) * 100.0
    )
    d_bars = ax2.bar(["Bronze Matrix", f"Gold Matrix (k>={MIN_RATINGS_THRESHOLD})"], [bronze_density, silver_density], color=["#F97316", "#10B981"])
    ax2.set_title("User-Book Matrix Density Gain (%)")
    ax2.set_ylabel("Density (%)")
    ax2.grid(axis="y", alpha=0.25)
    for bar, val in zip(d_bars, [bronze_density, silver_density]):
        ax2.text(bar.get_x() + bar.get_width() / 2, val, f"{val:.4f}%", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    plt.savefig(assets_dir / "filtering_impact.png", bbox_inches="tight")
    plt.close(fig)

    # 3. Demo Recommendations Plot
    fig, axes = plt.subplots(1, len(demo_results), figsize=(15, 5.2))
    if len(demo_results) == 1:
        axes = [axes]
    fig.suptitle("Top Recommended Books per Demo User (Weighted Cosine Similarity)", fontsize=13, fontweight="bold")
    for ax, entry in zip(axes, demo_results):
        recs = entry["recommendations"][:7][::-1]
        titles = [r["Book-Title"][:30] + ("..." if len(r["Book-Title"]) > 30 else "") for r in recs]
        scores = [r["weighted_score"] for r in recs]
        ax.barh(titles, scores, color="#2563EB")
        ax.set_title(f"User {entry['user_id']} ({entry['total_rated']} rated)")
        ax.set_xlabel("Weighted Similarity Score")
        ax.grid(axis="x", alpha=0.25)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(assets_dir / "recommendation_demo.png", bbox_inches="tight")
    plt.close(fig)


def run_all(base_dir: Path) -> None:
    """Execute the full Medallion Data Lake and Book Recommender pipeline."""
    dirs = ensure_directories(base_dir)
    raw_files = download_and_extract_dataset(dirs["raw"])

    print("[1/6] Building Bronze layer...")
    build_bronze_layer(raw_files, dirs["bronze"])

    print("[2/6] Running Bronze EDA...")
    eda = explore_bronze_layer(dirs["bronze"])

    print(f"[3/6] Building Silver layer (min_ratings={MIN_RATINGS_THRESHOLD})...")
    _, funnel = build_silver_layer(dirs["bronze"], dirs["silver"], min_ratings=MIN_RATINGS_THRESHOLD)

    print("[4/6] Building Gold layer...")
    gold_stats = build_gold_layer(dirs["silver"], dirs["gold"])

    print("[5/6] Initializing Item-Based Collaborative Filtering recommender...")
    rec = ItemBasedBookRecommender(dirs["gold"])

    seed_queries = ["The Da Vinci Code", "Harry Potter and the Sorcerer's Stone"]
    similar_examples = {
        title: rec.similar_books(title, n=10).to_dict(orient="records")
        for title in seed_queries
    }

    print("[6/6] Running sanity checks for 3 diverse users...")
    demo_users = select_demo_users(rec, dirs["gold"])
    demo_results = []
    for uid in demo_users:
        history = rec.get_user_history(uid)
        liked = history[history["user_rating"] >= HIGH_RATING_CUTOFF].head(8)
        recs = rec.recommend(uid, n=10)
        demo_results.append(
            {
                "user_id": uid,
                "total_rated": int(len(history)),
                "top_rated_books": liked[["ISBN", "Book-Title", "Book-Author", "user_rating"]].to_dict(orient="records"),
                "recommendations": recs.to_dict(orient="records"),
            }
        )

    generate_visualizations(
        dirs["bronze"], dirs["silver"], eda, funnel, demo_results, dirs["assets"]
    )

    payload = {
        "bronze_eda": eda,
        "silver_funnel": funnel,
        "gold_stats": gold_stats,
        "similar_book_checks": similar_examples,
        "user_recommendations": demo_results,
    }
    (dirs["outputs"] / "demo_recommendations.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    summary_lines = [
        "BOOK-CROSSING MEDALLION RECOMMENDER — PIPELINE SUMMARY",
        "=" * 58,
        f"Bronze Users:   {eda['tables']['users']['shape']}",
        f"Bronze Books:   {eda['tables']['books']['shape']}",
        f"Bronze Ratings: {eda['tables']['ratings']['shape']} (0-ratings: {eda['zero_ratings_count']:,} / {eda['zero_ratings_pct']}%)",
        f"Bronze Sparsity:{eda['matrix_sparsity']['sparsity_pct']}% (density {eda['matrix_sparsity']['density_pct']}%)",
        "-" * 58,
        f"Silver Threshold (k-core): >= {MIN_RATINGS_THRESHOLD} ratings per user & per book",
        f"Silver Users:   {funnel['silver_users']:,}",
        f"Silver Books:   {funnel['silver_books']:,}",
        f"Silver Ratings: {funnel['silver_k_core_ratings']:,}",
        f"Gold Matrix:    {gold_stats['matrix_shape']} | nnz={gold_stats['nnz']:,} | density={gold_stats['density_pct']}%",
        "=" * 58,
    ]
    for entry in demo_results:
        summary_lines.append(f"\nUser {entry['user_id']} (Total rated: {entry['total_rated']})")
        summary_lines.append("  Highly Rated History:")
        for b in entry["top_rated_books"][:5]:
            summary_lines.append(f"    - [{int(b['user_rating'])}/10] {b['Book-Title']} ({b['Book-Author']})")
        summary_lines.append("  Top-5 Recommendations:")
        for i, r in enumerate(entry["recommendations"][:5], start=1):
            summary_lines.append(f"    {i}. {r['Book-Title']} ({r['Book-Author']}) [score={r['weighted_score']}]")

    (dirs["outputs"] / "pipeline_summary.txt").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    print("\n".join(summary_lines))


if __name__ == "__main__":
    run_all(Path(__file__).resolve().parent)
