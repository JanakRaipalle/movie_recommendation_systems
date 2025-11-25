from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import sqlite3
import pandas as pd
from surprise import Dataset, Reader, SVD
from surprise.model_selection import train_test_split
from surprise import accuracy

# Initialize FastAPI app
app = FastAPI()

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Function to connect to the database
def get_db_connection():
    conn = sqlite3.connect("movies.db")
    conn.row_factory = sqlite3.Row
    return conn

# Load sample ratings dataset
ratings_data = [
    (1, "Sholay", 5), (1, "3 Idiots", 4), (1, "Queen", 3),
    (2, "Zindagi Na Milegi Dobara", 5), (2, "Gully Boy", 4),
    (3, "Kabir Singh", 5), (3, "Dilwale Dulhania Le Jayenge", 4),
]
ratings_df = pd.DataFrame(ratings_data, columns=["user_id", "movie", "rating"])

# Convert dataset into Surprise format
reader = Reader(rating_scale=(1, 5))
data = Dataset.load_from_df(ratings_df[['user_id', 'movie', 'rating']], reader)

# Train SVD model
trainset, testset = train_test_split(data, test_size=0.2)
model = SVD()
model.fit(trainset)

# API Endpoint: Get all movies
@app.get("/movies")
def get_movies():
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM movies")
    movies = cursor.fetchall()
    conn.close()

    if not movies:
        raise HTTPException(status_code=404, detail="No movies found")

    return [{"id": row["id"], "title": row["title"], "year": row["year"], "genre": row["genre"]} for row in movies]

# API Endpoint: Get recommendations for a user
@app.get("/recommend/{user_id}")
def get_recommendations(user_id: int):
    print(f"Received request for user {user_id}") 
    all_movies = list(set(ratings_df["movie"]))  
    user_movies = ratings_df[ratings_df["user_id"] == user_id]["movie"].tolist()  

    predictions = []
    for movie in all_movies:
        if movie not in user_movies:  
            pred = model.predict(uid=user_id, iid=movie)
            predictions.append((movie, pred.est))

    recommendations = sorted(predictions, key=lambda x: x[1], reverse=True)[:5]

    if not recommendations:
        raise HTTPException(status_code=404, detail="No recommendations found")

    return [{"title": movie, "predicted_rating": rating} for movie, rating in recommendations]

