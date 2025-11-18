import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# --------------------------
# 1. SAMPLE MOVIE DATASET
# --------------------------
data = {
    'title': [
        'Avatar',
        'Titanic',
        'The Avengers',
        'Iron Man',
        'Interstellar',
        'The Dark Knight'
    ],
    'description': [
        'A marine on an alien planet fights for survival',
        'A romance set on the Titanic ship',
        'Superheroes team up to save the world',
        'A billionaire builds a robotic suit to fight evil',
        'Astronauts travel through a wormhole to save humanity',
        'Batman fights the Joker in Gotham city'
    ]
}

df = pd.DataFrame(data)

# ---------------------------------------
# 2. CREATE TF-IDF MATRIX FROM DESCRIPTIONS
# ---------------------------------------
tfidf = TfidfVectorizer(stop_words='english')
tfidf_matrix = tfidf.fit_transform(df['description'])

# ---------------------------------------
# 3. COMPUTE COSINE SIMILARITY
# ---------------------------------------
cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

# ---------------------------------------
# 4. RECOMMENDER FUNCTION
# ---------------------------------------
def recommend_movie(title, df, cosine_sim):
    if title not in df['title'].values:
        return "Movie not found in database."

    idx = df.index[df['title'] == title][0]
    scores = list(enumerate(cosine_sim[idx]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)
    scores = scores[1:4]  # Top 3 recommendations

    recommended = [df.iloc[i[0]]['title'] for i in scores]
    return recommended

# ---------------------------------------
# 5. TEST THE SYSTEM
# ---------------------------------------
print("Recommendations for 'Iron Man':")
print(recommend_movie("Iron Man", df, cosine_sim))
