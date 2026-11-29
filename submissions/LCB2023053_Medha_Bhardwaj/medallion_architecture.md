# Medallion Data Lake & Collaborative Filtering Architecture

This document outlines the data engineering and modeling architecture used in the Book-Crossing Recommender System, transitioning raw noisy CSV extracts through **Bronze**, **Silver**, and **Gold** layers into a sparse **Item-Based Collaborative Filtering** engine.

---

## 1. Medallion Layer Progression

Rather than training a recommender directly on raw dumps—where 62.28% of interactions are implicit `0`s and 99.997% of the matrix is empty—each Medallion tier enforces a stricter contract:

| Layer | Purpose | Transformations Applied | Output Format |
| :--- | :--- | :--- | :--- |
| **Bronze** | Immutable raw audit copy | Semicolon-delimited `latin-1` ingestion (`escapechar="\\"` for Books), adds UTC `ingestion_timestamp` | `bronze/*.parquet` |
| **Silver** | Conformed & pruned analytical tables | Deduplication, explicit `1–10` ratings only, age bounds (`5–100` + median fill), `Location` split (`city`, `state`, `country`), invalid year nulling, HTML/whitespace/case cleanup, referential integrity, iterative `k >= 10` pruning | `silver/*.parquet` |
| **Gold** | Model-ready features & aggregates | Sparse `CSR` user-book rating matrix (`1,820 × 2,030`), contiguous integer index tables, readable `book_lookup`, user & book summary statistics | `gold/*.npz`, `gold/*.parquet` |

---

## 2. End-to-End Data Flow

```
[ Raw Book-Crossing CSVs ]  (BX-Users, BX-Books, BX-Book-Ratings)
      │  (semicolon separator, latin-1, escapechar='\\')
      ▼
[ BRONZE LAYER ]  (Untouched + ingestion_timestamp)
  ├── bronze/users.parquet    (278,858 rows)
  ├── bronze/books.parquet    (271,379 rows)
  └── bronze/ratings.parquet  (1,149,780 rows; 62.28% rating=0)
      │
      ▼  (Deduplicate, 1–10 explicit filter, age/year/text/location cleanup,
      │   referential join, iterative k-core pruning >= 10 ratings)
[ SILVER LAYER ]  (Conformed Core)
  ├── silver/users.parquet    (1,820 active users)
  ├── silver/books.parquet    (2,030 well-rated books)
  └── silver/ratings.parquet  (41,469 explicit ratings)
      │
      ▼  (CSR sparse encoding + index lookups + aggregates)
[ GOLD LAYER ]  (Model-Ready Store)
  ├── gold/user_book_matrix.npz
  ├── gold/book_lookup.parquet
  ├── gold/user_aggregates.parquet
  └── gold/book_aggregates.parquet
      │
      ▼  (Transpose to Book × User matrix -> Cosine NearestNeighbors)
[ RECOMMENDER ENGINE ]
  ├── similar_books(title, n=10)
  └── recommend(user_id, n=10)
```

---

## 3. Why Iterative K-Core Pruning (`k = 10`) Matters

In the Bronze `ratings` table, **87.56%** of users and **94.62%** of books have fewer than 10 total ratings (median = 1 rating for both). Keeping single-rating items or users creates two failure modes for neighborhood models:

1. **Spurious Cosine Collisions**: Two books rated by only one shared user achieve a mathematical cosine similarity of `1.0` with zero statistical support.
2. **Extreme Matrix Sparsity**: Raw observed density is **0.0032%** (`99.9968%` empty).

Applying iterative **10-core pruning**—repeatedly keeping users with $\ge 10$ explicit ratings and books with $\ge 10$ explicit ratings until convergence—retains **41,469 explicit ratings** across **1,820 users** and **2,030 books**. Matrix density rises to **1.1224%** (a **~350x** density improvement), while preserving recognizable mainstream and genre titles.

---

## 4. Item-Based Collaborative Filtering Mechanics

Let $R \in \mathbb{R}^{|U| \times |B|}$ be the Gold sparse rating matrix (`CSR`), and $M = R^T \in \mathbb{R}^{|B| \times |U|}$ its item-by-user transpose. Each book $i$ is represented as a sparse vector $\mathbf{m}_i \in \mathbb{R}^{|U|}$ of explicit ratings.

### Pairwise Item Cosine Similarity
Using `NearestNeighbors(metric="cosine", algorithm="brute")` on $M$:

$$\text{sim}(i, j) = 1 - d_{\text{cosine}}(\mathbf{m}_i, \mathbf{m}_j) = \frac{\mathbf{m}_i \cdot \mathbf{m}_j}{\|\mathbf{m}_i\|_2 \, \|\mathbf{m}_j\|_2}$$

### Weighted User Recommendation Scoring
For a target user $u$, let $L_u = \{ i \in B \mid R_{u,i} \ge 7 \}$ be the set of books user $u$ rated highly (falling back to $\ge \text{median}(R_{u,*})$ if needed). Every candidate unread book $j \notin \text{Read}(u)$ receives an aggregated score:

$$\text{Score}(u, j) = \sum_{i \in L_u \cap \mathcal{N}_k(j)} \text{sim}(i, j) \cdot R_{u,i}$$

Summing across $L_u$ rewards candidates that are strongly similar to **multiple** books the user loved, weighted proportionally by how highly the user rated each seed book. Title-level deduplication ensures multiple ISBN editions of an already-read book are never recommended again.
