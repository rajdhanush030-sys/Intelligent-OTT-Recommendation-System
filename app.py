import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="Intelligent OTT Recommender", page_icon="🎬")
st.title("🎬 Intelligent OTT Platform")
st.caption("A simple content-based movie recommendation demo using TF-IDF and cosine similarity.")

@st.cache_data
def load_data():
    return pd.read_csv("movies.csv")

movies = load_data()
movies["content"] = (
    movies["genre"].fillna("") + " " +
    movies["description"].fillna("") + " " +
    movies["cast"].fillna("")
)

vectorizer = TfidfVectorizer(stop_words="english")
matrix = vectorizer.fit_transform(movies["content"])
similarity = cosine_similarity(matrix)

def recommend(title, count=5):
    matches = movies.index[movies["title"].str.casefold() == title.casefold()].tolist()
    if not matches:
        return pd.DataFrame()
    idx = matches[0]
    scores = list(enumerate(similarity[idx]))
    scores = sorted(scores, key=lambda item: item[1], reverse=True)
    picks = [i for i, score in scores if i != idx][:count]
    result = movies.iloc[picks][["title", "genre", "year", "description"]].copy()
    result["similarity_score"] = [round(similarity[idx][i], 3) for i in picks]
    return result

try:
    data = load_data()
    selected = st.selectbox("Choose a movie you like", data["title"].tolist())
    number = st.slider("Number of recommendations", 1, 10, 5)
    if st.button("Recommend movies"):
        results = recommend(selected, number)
        if results.empty:
            st.warning("No matching title found.")
        else:
            st.subheader("Recommended for you")
            for _, row in results.iterrows():
                st.markdown(f"### {row['title']} ({row['year']})")
                st.write(f"**Genre:** {row['genre']}")
                st.write(row["description"])
                st.caption(f"Similarity score: {row['similarity_score']}")
except Exception as exc:
    st.error(f"Unable to load recommendations: {exc}")
