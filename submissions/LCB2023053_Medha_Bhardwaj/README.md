# Book-Crossing Recommender System (Medallion Data Lake)

This submission implements a **Bronze -> Silver -> Gold** Medallion Data Lake pipeline on the Book-Crossing dataset and trains an **Item-Based Collaborative Filtering** book recommender using sparse cosine similarity (`scikit-learn` `NearestNeighbors`).

![Bronze Layer Exploratory Data Analysis](./assets/eda_overview.png)

---

## Prerequisites

- **Google Colab** (zero local setup—open [`Book_Recommender_Medallion.ipynb`](./Book_Recommender_Medallion.ipynb) and run all cells), **or**
- **Python 3.10+** with `pandas`, `pyarrow`, `numpy`, `scipy`, `scikit-learn`, `matplotlib`.

*Note: Both the notebook and `run_pipeline.py` automatically download and extract the Book-Crossing archive (`book-crossings.zip`) if the raw CSV files are not already present.*

---

## Automated Pipeline Stages

The pipeline handles the complete lifecycle from raw ingestion to verified user recommendations:

1. **Bronze Layer (`bronze/`)**: Reads the semicolon-delimited, `latin-1` raw CSVs (`BX-Users.csv`, `BX-Books.csv` with `escapechar="\\"`, `BX-Book-Ratings.csv`), attaches a UTC `ingestion_timestamp`, and persists untouched Parquet tables.
2. **Bronze EDA**: Profiles table schemas, missing values, the `62.28%` implicit `0`-rating skew, impossible user ages (`0`–`244`) and publication years (`0`–`2050`), long-tail rating counts, and raw matrix sparsity (`99.9968%`).
3. **Silver Layer (`silver/`)**: Deduplicates records, drops implicit `0` ratings (retaining `1–10`), bounds ages to `[5, 100]` with median imputation (`32.0`), splits `Location` into `city`, `state`, and `country`, nulls invalid publication years (`0` or future), unescapes HTML entities and standardizes text casing, drops image URL columns, enforces referential integrity, and applies **iterative `k >= 10` pruning** on both users and books.
4. **Gold Layer (`gold/`)**: Produces a `1,820 × 2,030` sparse `CSR` rating matrix (`user_book_matrix.npz`), index maps (`user_index.parquet`, `book_index.parquet`), a readable catalog (`book_lookup.parquet`), and user/book summary aggregates.
5. **Item-Based Collaborative Filtering**: Transposes the matrix to `book × user`, fits cosine `NearestNeighbors`, and exposes `similar_books(title, n=10)` and `recommend(user_id, n=10)` weighted by each user's high ratings (`>= 7`).
6. **Sanity Checks & Verification**: Evaluates `similar_books()` on well-known titles and runs `recommend()` side-by-side against reading history for three diverse users.

![Medallion Rating Retention Funnel and Matrix Density Gain](./assets/filtering_impact.png)

### How to Run Locally

```bash
python run_pipeline.py
```

Or open [`Book_Recommender_Medallion.ipynb`](./Book_Recommender_Medallion.ipynb) directly in Google Colab and click **Run All**.

---

## Expected Automated Outputs

Running `run_pipeline.py` builds the Medallion directories (`bronze/`, `silver/`, `gold/`) and saves two lightweight verification artifacts under [`outputs/`](./outputs):

1. **[`outputs/pipeline_summary.txt`](./outputs/pipeline_summary.txt)**
   - Summarizes Bronze -> Silver -> Gold row counts, density gains (`0.0032%` -> `1.1224%`), and side-by-side user histories vs. top-5 recommendations.
2. **[`outputs/demo_recommendations.json`](./outputs/demo_recommendations.json)**
   - Full JSON dump containing Bronze EDA metrics, the Silver retention funnel, Gold matrix stats, `similar_books()` checks (`The Da Vinci Code`, `Harry Potter and the Sorcerer's Stone`), and top-10 recommendations for all three demo users.

![Top Recommended Books per Demo User](./assets/recommendation_demo.png)

---

## Sample Sanity Check Highlights

- **`similar_books("Harry Potter and the Sorcerer's Stone")`** surfaces *Chamber of Secrets (Book 2)* (`sim = 0.4110`), *Prisoner of Azkaban (Book 3)* (`sim = 0.3156`), and *Goblet of Fire (Book 4)* (`sim = 0.2541`) as its top 3 matches.
- **User `124487`** (35 rated books, including *Genuine Lies* by Nora Roberts and *Dragonfly in Amber*) receives Nora Roberts series titles (*Considering Kate*, *Macgregor Brides*, *Stanislaski Brothers*) as top recommendations.
- **User `234828`** (80 rated books, including *Dreamcatcher*, *Dracula*, and *Dune*) receives Stephen King classics (*The Bachman Books*, *Misery*, *Gerald's Game*, *The Tommyknockers*).

---

## Architecture & Mathematical Notes

For a detailed breakdown of the Bronze/Silver/Gold contracts, the EDA justification behind iterative `k = 10` pruning, and the cosine similarity scoring equations, see:

👉 [Read the Medallion Architecture Document](./medallion_architecture.md)
