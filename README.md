# Movie Recommendation System

A simple content-based movie recommender built with Python, Pandas, scikit-learn and Streamlit. Select a movie from the dropdown and the app shows the most similar movies.

## Dataset

MovieLens 25M, collected by GroupLens: https://grouplens.org/datasets/movielens/25m/

Kaggle link: add the link of the Kaggle page the dataset was downloaded from.

The dataset only has the movie title and genres as text, so those are used as the features. The ratings file was used only to count ratings per movie, and the 5,000 most-rated movies are kept (stored in `movies_processed.csv`).

## How it works

1. The title (without the year) and the genres are combined, lowercased, cleaned of punctuation and special characters, and stripped of stopwords (`clean_text` column).
2. The text is converted into TF-IDF vectors (`max_features=3000`, `ngram_range=(1, 2)`).
3. Cosine similarity between the selected movie and all other movies gives the recommendations. Movies with equal scores are ordered by how many ratings they have.

## Project files

- `app.py`: Streamlit app
- `movies_processed.csv`: cleaned movie data used by the app
- `requirements.txt`: Python packages
- `README.md`: project description

## Run locally

```
pip install -r requirements.txt
streamlit run app.py
```

## Deployment (Render)

- Build command: `pip install -r requirements.txt`
- Start command: `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`

Live app: add the Render URL here after deployment.
