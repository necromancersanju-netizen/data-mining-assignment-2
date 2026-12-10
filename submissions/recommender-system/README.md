# Book Recommender System using a Medallion Data Lake

## Project overview
This project implements the Data Mining Lab assignment using the Book-Crossing dataset. It builds a Bronze-Silver-Gold data pipeline and an Item-Based Collaborative Filtering book recommender.

## Files
- `Recommender_System.ipynb` — complete Google Colab/Jupyter notebook containing all six assignment steps.
- `requirements.txt` — Python dependencies.

## How to run
1. Open `Recommender_System.ipynb` in Google Colab.
2. Select **Runtime → Run all**.
3. Wait for the dataset to download and all pipeline/model cells to finish.
4. Check that the notebook displays the EDA, cleaned data dimensions, Gold matrix information, and recommendations for three users.
5. Save the executed notebook using **File → Download → Download .ipynb** (or save a copy to Drive) and upload that executed notebook to this GitHub folder.

The notebook downloads the Book-Crossing ZIP directly from the dataset URL specified in the assignment. It creates `bronze/`, `silver/`, and `gold/` directories during execution. These generated data files are not required in GitHub; the notebook recreates them.

## Pipeline
1. **Bronze:** reads the three original semicolon-separated Latin-1 CSV files and stores them as Parquet with an ingestion timestamp.
2. **EDA:** checks shapes, types, missing values, rating/age/year distributions, rating counts and matrix sparsity.
3. **Silver:** removes duplicates and invalid ratings, handles age and publication-year values, splits location, cleans text, and filters low-activity users/books.
4. **Gold:** creates a sparse book-by-user rating matrix, lookup tables and rating aggregates.
5. **Model:** uses cosine similarity with Scikit-learn `NearestNeighbors`.
6. **Demo:** tests recommendations for three users.

## Cleaning threshold
The notebook uses a minimum of 10 ratings per user and 10 ratings per book. The filtering is repeated until the active user/book sets stop changing.
