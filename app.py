import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from tabulate import tabulate
import tkinter as tk
from tkinter import ttk, messagebox

# ------------------------------------
# LOAD DATA
# ------------------------------------
ratings = pd.read_csv("ratings.csv")
movies = pd.read_csv("movies.csv")

# USER-ITEM MATRIX
user_item_matrix = ratings.pivot_table(
    index='userId',
    columns='movieId',
    values='rating'
).fillna(0)

# USER SIMILARITY
user_similarity = cosine_similarity(user_item_matrix)
user_similarity_df = pd.DataFrame(
    user_similarity,
    index=user_item_matrix.index,
    columns=user_item_matrix.index
)

# ------------------------------------
# RECOMMENDATION FUNCTION
# ------------------------------------
def recommend_movies(user_id, top_n=5):
    if user_id not in user_similarity_df.index:
        return None

    similar_users = user_similarity_df[user_id].sort_values(ascending=False)
    similar_users = similar_users.drop(user_id)
    top_users = similar_users.head(5).index

    similar_users_ratings = ratings[ratings['userId'].isin(top_users)]
    watched_movies = ratings[ratings['userId'] == user_id]['movieId']
    new_movies = similar_users_ratings[~similar_users_ratings['movieId'].isin(watched_movies)]

    if new_movies.empty:
        return None

    recommended = new_movies.groupby('movieId')['rating'].mean().sort_values(ascending=False).head(top_n)
    recommended_movies = movies[movies['movieId'].isin(recommended.index)]

    recommended_movies = recommended_movies.merge(
        recommended.reset_index(),
        on='movieId'
    )
    recommended_movies.rename(columns={'rating': 'Predicted Rating'}, inplace=True)

    return recommended_movies[['movieId', 'title', 'genres', 'Predicted Rating']]


# ------------------------------------
# GUI WINDOW
# ------------------------------------
def show_recommendations():
    try:
        user_id = int(entry.get())
    except:
        messagebox.showerror("Invalid Input", "Please enter a valid User ID (number).")
        return

    results = recommend_movies(user_id)

    if results is None or len(results) == 0:
        messagebox.showinfo("No Results", "No new recommendations for this user.")
        return

    # CLEAR OLD TABLE
    for row in tree.get_children():
        tree.delete(row)

    # INSERT NEW DATA
    for _, row in results.iterrows():
        tree.insert("", tk.END, values=list(row))


# Main Tkinter Window
root = tk.Tk()
root.title("🎬 Movie Recommendation System")
root.geometry("800x500")
root.configure(bg="#1e1e1e")

title = tk.Label(
    root,
    text="Movie Recommendation System",
    font=("Arial", 18, "bold"),
    fg="white",
    bg="#1e1e1e"
)
title.pack(pady=20)

# INPUT FRAME
frame = tk.Frame(root, bg="#1e1e1e")
frame.pack(pady=10)

label = tk.Label(frame, text="Enter User ID (1-610):", font=("Arial", 12), fg="white", bg="#1e1e1e")
label.grid(row=0, column=0, padx=5)

entry = tk.Entry(frame, font=("Arial", 12), width=10)
entry.grid(row=0, column=1, padx=5)

btn = tk.Button(
    frame,
    text="Recommend",
    font=("Arial", 12, "bold"),
    bg="#4CAF50",
    fg="white",
    padx=10,
    pady=5,
    command=show_recommendations
)
btn.grid(row=0, column=2, padx=10)

# TABLE
columns = ("MovieID", "Title", "Genres", "Predicted Rating")
tree = ttk.Treeview(root, columns=columns, show="headings", height=12)

for col in columns:
    tree.heading(col, text=col)
    tree.column(col, width=200)

tree.pack(pady=20)

# Scrollbar
scrollbar = ttk.Scrollbar(root, orient="vertical", command=tree.yview)
tree.configure(yscroll=scrollbar.set)
scrollbar.pack(side="right", fill="y")

root.mainloop()
