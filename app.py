import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Movie dataset with posters
movies_dict = {
    'title': [
        'Avatar',
        'Titanic',
        'Interstellar',
        'The Dark Knight',
        'Inception',
        'Avengers',
        'Guardians of the Galaxy',
        'The Prestige',
        'John Carter',
        'Star Trek'
    ],

    'tags': [
        'space alien future sci-fi action',
        'romance ship ocean love drama',
        'space science future blackhole sci-fi',
        'batman joker crime action hero',
        'dream mind thriller sci-fi action',
        'superhero marvel action team',
        'space marvel comedy sci-fi action',
        'magic mystery thriller science',
        'space mars alien future',
        'space future sci-fi adventure'
    ],

    'poster': [
        'https://m.media-amazon.com/images/I/61OUGpUfAyL._AC_SY679_.jpg',
        'https://m.media-amazon.com/images/I/71yM5V8W1qL._AC_SY679_.jpg',
        'https://m.media-amazon.com/images/I/81kz06u1XjL._AC_SY679_.jpg',
        'https://m.media-amazon.com/images/I/51EbJjlYF-L.jpg',
        'https://m.media-amazon.com/images/I/81p+xe8cbnL._AC_SY679_.jpg',
        'https://m.media-amazon.com/images/I/71niXI3lxlL._AC_SY679_.jpg',
        'https://m.media-amazon.com/images/I/81QJHh6mKEL._AC_SY679_.jpg',
        'https://m.media-amazon.com/images/I/81HF3k9m7KL._AC_SY679_.jpg',
        'https://m.media-amazon.com/images/I/91n8x7mK7rL._AC_SY679_.jpg',
        'https://m.media-amazon.com/images/I/71SxBU9FwaL._AC_SY679_.jpg'
    ]
}

# Create dataframe
movies = pd.DataFrame(movies_dict)

# Vectorization
cv = CountVectorizer(max_features=5000, stop_words='english')
vectors = cv.fit_transform(movies['tags']).toarray()

# Similarity matrix
similarity = cosine_similarity(vectors)

# Recommendation function
def recommend(movie):
    movie_index = movies[movies['title'] == movie].index[0]
    distances = similarity[movie_index]

    movies_list = sorted(
        list(enumerate(distances)),
        reverse=True,
        key=lambda x: x[1]
    )[1:6]

    recommended_movies = []
    recommended_posters = []

    for i in movies_list:
        recommended_movies.append(movies.iloc[i[0]].title)
        recommended_posters.append(movies.iloc[i[0]].poster)

    return recommended_movies, recommended_posters

# Streamlit UI
st.title("🎬 Movie Recommendation System")

selected_movie = st.selectbox(
    "Select a movie",
    movies['title'].values
)

if st.button("Recommend"):

    movie_names, movie_posters = recommend(selected_movie)

    cols = st.columns(5)

    for idx, col in enumerate(cols):
        with col:
            st.image(movie_posters[idx])
            st.write(movie_names[idx])