"""
dataset.py  –  Synthetic MovieLens-style dataset generator
Produces 500 users × 80 movies with realistic preference archetypes.
"""
import numpy as np
import pandas as pd
import os

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")

# ── Movie catalogue ───────────────────────────────────────────────────────────
MOVIES = [
    (1,  "The Shawshank Redemption",  ["Drama"],                  1994, 4.8, "🎬"),
    (2,  "The Godfather",             ["Crime","Drama"],           1972, 4.7, "🎭"),
    (3,  "The Dark Knight",           ["Action","Thriller"],       2008, 4.9, "🦇"),
    (4,  "Pulp Fiction",              ["Crime","Drama"],           1994, 4.5, "🩸"),
    (5,  "Forrest Gump",              ["Drama","Romance"],         1994, 4.6, "🍫"),
    (6,  "Inception",                 ["Sci-Fi","Thriller"],       2010, 4.7, "🌀"),
    (7,  "The Matrix",                ["Sci-Fi","Action"],         1999, 4.6, "💊"),
    (8,  "Goodfellas",                ["Crime","Drama"],           1990, 4.6, "💼"),
    (9,  "The Silence of the Lambs",  ["Thriller","Horror"],       1991, 4.5, "🦋"),
    (10, "Schindler's List",          ["Drama","History"],         1993, 4.8, "📜"),
    (11, "Interstellar",              ["Sci-Fi","Adventure"],      2014, 4.6, "🚀"),
    (12, "Fight Club",                ["Drama","Thriller"],        1999, 4.5, "👊"),
    (13, "The Lord of the Rings",     ["Fantasy","Adventure"],     2001, 4.8, "💍"),
    (14, "Star Wars",                 ["Sci-Fi","Adventure"],      1977, 4.7, "⚔️"),
    (15, "Toy Story",                 ["Animation","Comedy"],      1995, 4.5, "🤠"),
    (16, "Jurassic Park",             ["Sci-Fi","Adventure"],      1993, 4.4, "🦕"),
    (17, "The Lion King",             ["Animation","Drama"],       1994, 4.6, "🦁"),
    (18, "Back to the Future",        ["Sci-Fi","Comedy"],         1985, 4.7, "⏰"),
    (19, "Avengers: Endgame",         ["Action","Sci-Fi"],         2019, 4.6, "🛡️"),
    (20, "Titanic",                   ["Drama","Romance"],         1997, 4.4, "🚢"),
    (21, "The Departed",              ["Crime","Thriller"],        2006, 4.5, "🔫"),
    (22, "Spirited Away",             ["Animation","Fantasy"],     2001, 4.7, "🐉"),
    (23, "Parasite",                  ["Thriller","Drama"],        2019, 4.6, "🏠"),
    (24, "Whiplash",                  ["Drama","Music"],           2014, 4.5, "🥁"),
    (25, "La La Land",                ["Romance","Music"],         2016, 4.4, "🎷"),
    (26, "Knives Out",                ["Mystery","Comedy"],        2019, 4.4, "🔪"),
    (27, "Get Out",                   ["Horror","Thriller"],       2017, 4.3, "😱"),
    (28, "The Grand Budapest Hotel",  ["Comedy","Drama"],          2014, 4.4, "🏨"),
    (29, "Mad Max: Fury Road",        ["Action","Sci-Fi"],         2015, 4.5, "🔥"),
    (30, "Black Swan",                ["Drama","Thriller"],        2010, 4.3, "🦢"),
    (31, "Her",                       ["Sci-Fi","Romance"],        2013, 4.4, "❤️"),
    (32, "Blade Runner 2049",         ["Sci-Fi","Thriller"],       2017, 4.4, "🤖"),
    (33, "1917",                      ["War","Drama"],             2019, 4.5, "⚔️"),
    (34, "Dunkirk",                   ["War","Action"],            2017, 4.4, "🪖"),
    (35, "The Revenant",              ["Adventure","Drama"],       2015, 4.3, "🐻"),
    (36, "Oppenheimer",               ["Drama","History"],         2023, 4.7, "☢️"),
    (37, "Dune",                      ["Sci-Fi","Adventure"],      2021, 4.5, "🏜️"),
    (38, "Everything Everywhere",     ["Sci-Fi","Comedy"],         2022, 4.6, "🌀"),
    (39, "Top Gun: Maverick",         ["Action","Drama"],          2022, 4.5, "✈️"),
    (40, "Barbie",                    ["Comedy","Fantasy"],        2023, 4.2, "💗"),
    (41, "The Batman",                ["Action","Thriller"],       2022, 4.4, "🦇"),
    (42, "No Country for Old Men",    ["Crime","Thriller"],        2007, 4.5, "🤠"),
    (43, "There Will Be Blood",       ["Drama"],                   2007, 4.4, "🛢️"),
    (44, "Children of Men",           ["Sci-Fi","Drama"],          2006, 4.5, "👶"),
    (45, "Pan's Labyrinth",           ["Fantasy","Drama"],         2006, 4.5, "🌿"),
    (46, "Eternal Sunshine",          ["Romance","Sci-Fi"],        2004, 4.5, "☀️"),
    (47, "Amélie",                    ["Romance","Comedy"],        2001, 4.5, "🎠"),
    (48, "City of God",               ["Crime","Drama"],           2002, 4.6, "🌆"),
    (49, "Oldboy",                    ["Thriller","Mystery"],      2003, 4.4, "🔒"),
    (50, "The Dark Knight Rises",     ["Action","Thriller"],       2012, 4.2, "🦇"),
    (51, "Ready Player One",          ["Sci-Fi","Adventure"],      2018, 4.1, "🎮"),
    (52, "The Truman Show",           ["Comedy","Drama"],          1998, 4.6, "📺"),
    (53, "Good Will Hunting",         ["Drama"],                   1997, 4.5, "📚"),
    (54, "Requiem for a Dream",       ["Drama","Thriller"],        2000, 4.3, "💊"),
    (55, "A Beautiful Mind",          ["Drama","Biography"],       2001, 4.4, "🧠"),
    (56, "The Social Network",        ["Drama","Biography"],       2010, 4.5, "💻"),
    (57, "Moneyball",                 ["Drama","Sport"],           2011, 4.3, "⚾"),
    (58, "The Big Short",             ["Drama","Comedy"],          2015, 4.4, "💰"),
    (59, "Wolf of Wall Street",       ["Comedy","Crime"],          2013, 4.4, "📈"),
    (60, "Casino Royale",             ["Action","Thriller"],       2006, 4.4, "🎰"),
    (61, "Gravity",                   ["Sci-Fi","Thriller"],       2013, 4.3, "🌍"),
    (62, "The Martian",               ["Sci-Fi","Drama"],          2015, 4.4, "🪐"),
    (63, "Hidden Figures",            ["Drama","Biography"],       2016, 4.5, "🚀"),
    (64, "Moonlight",                 ["Drama"],                   2016, 4.4, "🌙"),
    (65, "Hereditary",                ["Horror","Drama"],          2018, 4.2, "👁️"),
    (66, "Midsommar",                 ["Horror","Drama"],          2019, 4.0, "🌸"),
    (67, "A Quiet Place",             ["Horror","Sci-Fi"],         2018, 4.3, "🤫"),
    (68, "Annihilation",              ["Sci-Fi","Horror"],         2018, 4.2, "🌿"),
    (69, "Arrival",                   ["Sci-Fi","Drama"],          2016, 4.5, "🛸"),
    (70, "Ex Machina",                ["Sci-Fi","Thriller"],       2014, 4.4, "🤖"),
    (71, "The Prestige",              ["Drama","Mystery"],         2006, 4.5, "🎩"),
    (72, "Memento",                   ["Mystery","Thriller"],      2000, 4.5, "📸"),
    (73, "2001: A Space Odyssey",     ["Sci-Fi"],                  1968, 4.3, "🌌"),
    (74, "Alien",                     ["Sci-Fi","Horror"],         1979, 4.5, "👽"),
    (75, "Terminator 2",              ["Sci-Fi","Action"],         1991, 4.5, "🦾"),
    (76, "The Truman Show",           ["Comedy","Drama"],          1998, 4.6, "📺"),
    (77, "Spirited Away",             ["Animation","Fantasy"],     2001, 4.7, "🐉"),
    (78, "Parasite",                  ["Thriller","Drama"],        2019, 4.6, "🏠"),
    (79, "Oppenheimer",               ["Drama","History"],         2023, 4.7, "☢️"),
    (80, "Dune: Part Two",            ["Sci-Fi","Adventure"],      2024, 4.6, "🏜️"),
]

GENRES = ["Action","Adventure","Animation","Biography","Comedy","Crime",
          "Drama","Fantasy","History","Horror","Music","Mystery",
          "Romance","Sci-Fi","Sport","Thriller","War"]

ARCHETYPES = {
    "cinephile":   {"Drama":1.2,"Crime":1.1,"History":1.2,"Mystery":1.1},
    "blockbuster": {"Action":1.3,"Adventure":1.2,"Sci-Fi":1.1},
    "scifi_fan":   {"Sci-Fi":1.4,"Adventure":1.1,"Action":1.0},
    "horror_buff": {"Horror":1.4,"Thriller":1.2,"Mystery":1.1},
    "romantic":    {"Romance":1.3,"Comedy":1.2,"Drama":1.0},
    "crime_lover": {"Crime":1.3,"Thriller":1.2,"Drama":1.1},
    "animation":   {"Animation":1.4,"Fantasy":1.2,"Comedy":1.1},
    "casual":      {},
}


def _base_rating(archetype, genres, avg):
    weights = ARCHETYPES.get(archetype, {})
    boost   = max((weights.get(g, 1.0) for g in genres), default=1.0)
    base    = avg * boost + np.random.normal(0, 0.3)
    return float(np.clip(base, 1.0, 5.0))


def generate_dataset(n_users=500, seed=42):
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    # Items
    items = pd.DataFrame([{
        "item_id":    m[0], "title": m[1],
        "genres":     "|".join(m[2]), "year": m[3],
        "avg_rating": m[4], "emoji": m[5],
    } for m in MOVIES])

    # Users
    arch_keys = list(ARCHETYPES.keys())
    users = pd.DataFrame({
        "user_id":   range(1, n_users + 1),
        "archetype": rng.choice(arch_keys, size=n_users),
        "age_group": rng.choice(["18-24","25-34","35-44","45+"], size=n_users),
    })

    # Ratings: each user rates 15–60 movies
    rows = []
    for _, user in users.iterrows():
        uid  = user["user_id"]
        arch = user["archetype"]
        k    = rng.integers(15, 60)
        for idx in rng.choice(len(MOVIES), size=min(k, len(MOVIES)), replace=False):
            m = MOVIES[idx]
            rows.append({
                "user_id":  int(uid),
                "item_id":  int(m[0]),
                "rating":   round(_base_rating(arch, m[2], m[4]), 1),
                "timestamp": int(rng.integers(1_000_000_000, 1_700_000_000)),
            })
    ratings = pd.DataFrame(rows)
    return {"ratings": ratings, "items": items, "users": users}


def load_or_generate(n_users=500, force=False):
    os.makedirs(DATA_DIR, exist_ok=True)
    rp = os.path.join(DATA_DIR, "ratings.csv")
    ip = os.path.join(DATA_DIR, "items.csv")
    up = os.path.join(DATA_DIR, "users.csv")

    if not force and all(os.path.exists(p) for p in [rp, ip, up]):
        return {"ratings": pd.read_csv(rp), "items": pd.read_csv(ip), "users": pd.read_csv(up)}

    data = generate_dataset(n_users)
    data["ratings"].to_csv(rp, index=False)
    data["items"].to_csv(ip, index=False)
    data["users"].to_csv(up, index=False)
    print(f"[Data] {len(data['ratings'])} ratings · {len(data['items'])} movies · {len(data['users'])} users")
    return data
