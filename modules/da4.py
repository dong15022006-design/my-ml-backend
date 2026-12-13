import pandas as pd
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MOVIES_PATH = os.path.join(BASE_DIR, "models_da4", "movies_ready.csv")

def predict(movie_id, top_n=5):
    movies_df = pd.read_csv(MOVIES_PATH)
    
    movie = movies_df[movies_df['movie_id'] == movie_id]
    if movie.empty:
        return None
    
    movie_title = movie.iloc[0]['title']
    
    recommendations = movies_df[movies_df['movie_id'] != movie_id].nlargest(top_n, 'average_rating')[['movie_id', 'title', 'average_rating']]
    
    return {
        "movie_title": movie_title,
        "recommendations": recommendations.to_dict(orient='records')
    }