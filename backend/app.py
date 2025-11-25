from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import sqlite3
import pandas as pd
import numpy as np
from surprise import Dataset, Reader, SVD
from surprise.model_selection import train_test_split
from surprise import accuracy

# The FastAPI framework is used to build the API.

app = FastAPI()

# Enable CORS for frontend communication
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Change this to your frontend URL if needed
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Connect to SQLite database  
#The function get_db_connection() connects to the SQLite database (movies.db) and returns the connection object.
#conn.row_factory = sqlite3.Row ensures that the rows returned from the database are in dictionary-like format.
def get_db_connection():
    conn = sqlite3.connect("movies.db")
    conn.row_factory = sqlite3.Row
    return conn

# Create movies table if not exists
#The function create_movies_table() creates the movies table if it doesn’t already exist. This table will store movie details such as title, year, and genre.

def create_movies_table():
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS movies (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        title TEXT NOT NULL,
        year INTEGER NOT NULL,
        genre TEXT NOT NULL
    )
    """)
    conn.commit()
    conn.close()

# Sample Bollywood movie dataset (20 Movies) .This function inserts a list of sample Bollywood movies into the movies table.
def insert_sample_movies():
    movies_data = [
        ("Sholay", 1975, "Action"),
        ("Zindagi Na Milegi Dobara", 2011, "Drama"),
        ("Dilwale Dulhania Le Jayenge", 1995, "Romance"),
        ("3 Idiots", 2009, "Comedy"),
        ("Kabir Singh", 2019, "Romance"),
        ("Gully Boy", 2019, "Drama"),
        ("Tumbbad", 2018, "Horror"),
        ("Raazi", 2018, "Thriller"),
        ("Queen", 2013, "Comedy"),
        ("Andhadhun", 2018, "Thriller"),
        ("Lagaan", 2001, "Sports"),
        ("Swades", 2004, "Drama"),
        ("PK", 2014, "Comedy"),
        ("Dangal", 2016, "Sports"),
        ("Barfi!", 2012, "Romance"),
        ("Gangs of Wasseypur", 2012, "Crime"),
        ("Drishyam", 2015, "Thriller"),
        ("Bajrangi Bhaijaan", 2015, "Drama"),
        ("Article 15", 2019, "Crime"),
        ("Chak De! India", 2007, "Sports")
    ]
    
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.executemany("INSERT INTO movies (title, year, genre) VALUES (?, ?, ?)", movies_data)
    conn.commit()
    conn.close()

# Initialize database
create_movies_table()
insert_sample_movies()

# Sample user-movie ratings dataset (User ID, Movie, Rating) with 20 Movies
ratings_data = [
    (1, "Sholay", 5), (1, "3 Idiots", 4), (1, "Queen", 3), (1, "PK", 4), (1, "Barfi!", 5),
    (2, "Zindagi Na Milegi Dobara", 5), (2, "Gully Boy", 4), (2, "Raazi", 3), (2, "Lagaan", 5), (2, "Drishyam", 4),
    (3, "Kabir Singh", 5), (3, "Dilwale Dulhania Le Jayenge", 4), (3, "Andhadhun", 3), (3, "Bajrangi Bhaijaan", 5), (3, "Swades", 4),
    (4, "Sholay", 4), (4, "3 Idiots", 5), (4, "Queen", 4), (4, "Dangal", 5), (4, "Gangs of Wasseypur", 3),
    (5, "Gully Boy", 5), (5, "Raazi", 4), (5, "Andhadhun", 5), (5, "Article 15", 4), (5, "Chak De! India", 5)
]

#A sample user-movie ratings dataset is defined and converted into a DataFrame for processing with Surprise.
ratings_df = pd.DataFrame(ratings_data, columns=["user_id", "movie", "rating"])

# Convert dataset into Surprise format . 
#The dataset is converted into a Surprise Dataset object using the Reader class,which expects the rating scale (1-5 in this case).
reader = Reader(rating_scale=(1, 5))
data = Dataset.load_from_df(ratings_df[['user_id', 'movie', 'rating']], reader)

# Train Surprise model (SVD - Singular Value Decomposition)
#The dataset is split into a training set (80%) and a test set (20%).
#The SVD model is trained on the training set.
trainset, testset = train_test_split(data, test_size=0.2)
model = SVD()
model.fit(trainset)

# Evaluate the model
#The model is tested using the test set, and the Root Mean Squared Error (RMSE) is calculated to evaluate the model's performance.
predictions = model.test(testset)
rmse = accuracy.rmse(predictions)
print(f"Model RMSE: {rmse}")

#The FastAPI app is configured with two endpoints: /movies and /recommend/{user_id}.

# Route: Get all movies
#This endpoint fetches all movies from the movies table and returns them as a JSON response.
#If no movies are found, it raises a 404 HTTPException.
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

# Route: Get recommendations for a user
#This endpoint provides movie recommendations for a specific user (user_id).
#It filters out movies the user has already watched and recommends movies based on the predicted ratings generated by the SVD model.
#It returns the top 5 recommended movies sorted by the predicted rating.
@app.get("/recommend/{user_id}")
def get_recommendations(user_id: int):
    print(f"Received request for user {user_id}") 
    all_movies = list(set(ratings_df["movie"]))  # Get unique movies
    user_movies = ratings_df[ratings_df["user_id"] == user_id]["movie"].tolist()  # Get watched movies

    predictions = []
    for movie in all_movies:
        if movie not in user_movies:  # Recommend only unseen movies
            pred = model.predict(uid=user_id, iid=movie)
            predictions.append((movie, pred.est))

    # Sort by predicted rating
    recommendations = sorted(predictions, key=lambda x: x[1], reverse=True)[:5]

    if not recommendations:
        raise HTTPException(status_code=404, detail="No recommendations found")

    return [{"title": movie, "predicted_rating": rating} for movie, rating in recommendations]
