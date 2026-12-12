"""
Data preparation for the website (run ONCE, with an internet connection):
    python app/prepare_app.py

1. Chooses a few demo profiles (readers with a rich history) -> app/demo_users.csv
2. Downloads the book covers of their recommendations, using the ISBNs of
   items.csv, from the Open Library covers API and, if not found there, from
   the Google Books API (both free, no key needed) -> app/covers/
   Covers already downloaded are skipped, so the script can be run again.
   For Google Books, a free API key is recommended (Windows: set GOOGLE_BOOKS_KEY=your_key
   before running the script; Mac/Linux: export GOOGLE_BOOKS_KEY=your_key).

After this, the website runs fully offline: it only reads these local files.
This is the only part of the project that uses an external service, and only
during data preparation (allowed by the competition rules).
"""

import os

import pandas as pd
import requests

APP_FOLDER = os.path.dirname(__file__)
DATA_FOLDER = os.path.join(APP_FOLDER, "..", "data")
COVERS_FOLDER = os.path.join(APP_FOLDER, "covers")
N_DEMO_USERS = 15

items = pd.read_csv(os.path.join(DATA_FOLDER, "items.csv"))
items["item_id"] = items["i"]
interactions = pd.read_csv(os.path.join(DATA_FOLDER, "interactions.csv"))
recommendations = pd.read_csv(os.path.join(APP_FOLDER, "recommendations.csv"))

# ---------------------------------------------------------------------------
# 1. Demo profiles, labelled with their most frequent subject:
#    - 8 readers with fewer than 10 different books (their hybrid top-10 has "Discover" books)
#    - 7 very active readers (15 to 60 borrows)
# ---------------------------------------------------------------------------
counts = interactions.groupby("u")["i"].count()
distinct = interactions.groupby("u")["i"].nunique()
few_books = counts[(counts >= 6) & (distinct < 10)].sample(8, random_state=42)
active = counts[(counts >= 15) & (counts <= 60)].sample(N_DEMO_USERS - 8, random_state=42)
candidates = pd.concat([few_books, active])

labels = []
for user_id in candidates.index:
    books = items[items["item_id"].isin(interactions[interactions["u"] == user_id]["i"])]
    subjects = []
    for value in books["Subjects"].dropna().values:
        subjects += [s.strip() for s in value.split(";")]
    main_subject = pd.Series(subjects).value_counts().index[0] if subjects else "various"
    labels.append(f"Reader {user_id} — {main_subject} ({candidates[user_id]} borrows)")

demo_users = pd.DataFrame({"user_id": candidates.index, "label": labels})
demo_users.to_csv(os.path.join(APP_FOLDER, "demo_users.csv"), index=False)
print(demo_users)

# ---------------------------------------------------------------------------
# 2. Covers of every book recommended to the demo users (all models) + their history
# ---------------------------------------------------------------------------
os.makedirs(COVERS_FOLDER, exist_ok=True)
needed = set(recommendations[recommendations["user_id"].isin(demo_users["user_id"])]["item_id"])
needed |= set(interactions[interactions["u"].isin(demo_users["user_id"])]["i"])
print(f"Downloading covers for {len(needed)} books...")

def download_image(url, path):
    """Downloads an image and saves it; returns True if it worked."""
    try:
        response = requests.get(url, timeout=10)
    except requests.RequestException:
        return False
    if response.status_code == 200 and len(response.content) > 1000:
        with open(path, "wb") as file:
            file.write(response.content)
        return True
    return False


def open_library_cover(isbn, path):
    """Source 1: Open Library covers API (good for English / popular books)."""
    # -L = large size (the -M medium size looks blurry on the website)
    return download_image(f"https://covers.openlibrary.org/b/isbn/{isbn}-L.jpg?default=false", path)


# Optional Google Books API key (free). Without a key, Google often answers
# "429 quota exceeded" because all users without a key share the same daily quota.
# The key is read from an environment variable so it is never written in the code / GitHub.
GOOGLE_BOOKS_KEY = os.environ.get("GOOGLE_BOOKS_KEY", "")
quota_warning_shown = False


def google_books_cover(isbn, path):
    """Source 2: Google Books API (better coverage of French-language books)."""
    url = f"https://www.googleapis.com/books/v1/volumes?q=isbn:{isbn}"
    if GOOGLE_BOOKS_KEY:
        url += f"&key={GOOGLE_BOOKS_KEY}"
    try:
        response = requests.get(url, timeout=10)
        if response.status_code == 429:
            global quota_warning_shown
            if not quota_warning_shown:
                print("  Google Books quota exceeded: set GOOGLE_BOOKS_KEY (see the top of this file)")
                quota_warning_shown = True
            return False
        books = response.json().get("items", [])
    except (requests.RequestException, ValueError):
        return False
    for book in books:
        image_links = book.get("volumeInfo", {}).get("imageLinks", {})
        url = image_links.get("thumbnail") or image_links.get("smallThumbnail")
        if url:
            url = url.replace("http://", "https://").replace("&edge=curl", "")
            # zoom=1 is a small thumbnail (~128 px): ask for a larger version first
            if download_image(url.replace("zoom=1", "zoom=2"), path):
                return True
            return download_image(url, path)
    return False


found = 0
for count, item_id in enumerate(needed, start=1):
    path = os.path.join(COVERS_FOLDER, f"{item_id}.jpg")
    if os.path.exists(path):  # already downloaded in a previous run
        found += 1
        continue
    isbns = items[items["item_id"] == item_id]["ISBN Valid"].values[0]
    if isinstance(isbns, str):
        isbn_list = [isbn.strip() for isbn in isbns.split(";")]
        for source in [open_library_cover, google_books_cover]:
            if any(source(isbn, path) for isbn in isbn_list):
                found += 1
                break
    if count % 25 == 0:
        print(f"  {count} / {len(needed)} books checked, {found} covers so far")

print(f"Covers found: {found} / {len(needed)}")
