from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="Movie Recommender", layout="centered")


@st.cache_resource
def load_data_and_model():
    data_path = Path(__file__).parent / "movies_processed.csv"
    movies = pd.read_csv(data_path)
    movies["clean_text"] = movies["clean_text"].fillna("")

    vectorizer = TfidfVectorizer(max_features=3000, ngram_range=(1, 2))
    tfidf_matrix = vectorizer.fit_transform(movies["clean_text"])
    return movies, tfidf_matrix


def recommend(title, movies, tfidf_matrix, top_n=5):
    index = movies.index[movies["title"] == title][0]
    scores = cosine_similarity(tfidf_matrix[index], tfidf_matrix).ravel().round(4)

    order = np.lexsort((-movies["rating_count"].values, -scores))
    order = [i for i in order if i != index][:top_n]

    result = movies.iloc[order][["title", "genres"]].copy()
    result["match"] = (scores[order] * 100).round(1)
    return result.reset_index(drop=True)


movies, tfidf_matrix = load_data_and_model()
titles = sorted(movies["title"].tolist())
default_index = titles.index(movies.loc[0, "title"])

st.title("Movie Recommendation System")
st.write("Pick a movie and get similar movies based on its title words and genres.")

selected_movie = st.selectbox("Select a movie", titles, index=default_index)
top_n = st.slider("Number of recommendations", 3, 10, 5)

if st.button("Recommend"):
    results = recommend(selected_movie, movies, tfidf_matrix, top_n)

    st.subheader(f"Movies similar to {selected_movie}")
    for position, row in results.iterrows():
        genres = row["genres"].replace("|", " | ")
        st.markdown(f"**{position + 1}. {row['title']}**  \n{genres}  \nMatch: {row['match']}%")
