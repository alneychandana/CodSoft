import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

# Sample dataset
data = {
    'Movie': ['Avatar', 'Titanic', 'Avengers', 'Iron Man', 'Inception'],
    'Action': [1, 0, 1, 1, 1],
    'Romance': [0, 1, 0, 0, 0],
    'SciFi': [1, 0, 1, 1, 1]
}

df = pd.DataFrame(data)

# Feature matrix
features = df.iloc[:, 1:]

# Cosine similarity
similarity_matrix = cosine_similarity(features)

def recommend(movie_name):
    idx = df[df['Movie'] == movie_name].index[0]
    scores = list(enumerate(similarity_matrix[idx]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)
    
    print("Recommended movies:")
    for i in scores[1:4]:
        print(df.iloc[i[0]]['Movie'])

# Example
recommend("Avatar")
