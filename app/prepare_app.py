"""
Data preparation for the website (run ONCE, with an internet connection):
    python app/prepare_app.py

##. Downloads the book covers of their recommendations, using the ISBNs of
   items.csv, from the Open Library covers API and, if not found there, from
   the Google Books API (both free, no key needed) -> app/covers/
   Covers already downloaded are skipped, so the script can be run again.
   For Google Books, a free API key is recommended (Windows: set GOOGLE_BOOKS_KEY=your_key
   before running the script; Mac/Linux: export GOOGLE_BOOKS_KEY=your_key).

After this, the website runs fully offline: it only reads these local files.
This is the only part of the project that uses an external service, and only
during data preparation (allowed by the competition rules).
"""

"""
to rerun the prepare_app.py and  retrieve the book covers run  "python app/prepare_app.py"
"""

import os

import pandas as pd
import requests

from concurrent.futures import ThreadPoolExecutor, as_completed

APP_FOLDER = os.path.dirname(__file__)
DATA_FOLDER = os.path.join(APP_FOLDER, "..", "data")
COVERS_FOLDER = os.path.join(APP_FOLDER, "covers")

items = pd.read_csv(os.path.join(DATA_FOLDER, "items.csv"))
items["item_id"] = items["i"]
interactions = pd.read_csv(os.path.join(DATA_FOLDER, "interactions.csv"))
recommendations = pd.read_csv(os.path.join(APP_FOLDER, "recommendations.csv"))

# ---------------------------------------------------------------------------
# Covers of every book recommended books to the all users (all models) + their history
# ---------------------------------------------------------------------------

os.makedirs(COVERS_FOLDER, exist_ok=True)

# Select the 500 books appearing most frequently in recommendations
top_books = (
    recommendations["item_id"]
    .value_counts()
    .head(1000)
    .index
)

needed = set(top_books)

print(f"Downloading covers for {len(needed)} frequently recommended books...")

def download_image(url, path):
    """Downloads an image and saves it; returns True if it worked."""
    try:
        response = requests.get(url, timeout=4)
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
google_quota_exceeded = False


def google_books_cover(isbn, path):
    global quota_warning_shown, google_quota_exceeded

    if google_quota_exceeded:
        return False

    url = f"https://www.googleapis.com/books/v1/volumes?q=isbn:{isbn}"

    if GOOGLE_BOOKS_KEY:
        url += f"&key={GOOGLE_BOOKS_KEY}"

    try:
        response = requests.get(url, timeout=4)

        if response.status_code == 429:
            google_quota_exceeded = True

            if not quota_warning_shown:
                print("Google Books quota exceeded. Skipping further Google Books requests.")
                quota_warning_shown = True

            return False

        response.raise_for_status()
        books = response.json().get("items", [])

    except (requests.RequestException, ValueError):
        return False

    for book in books:
        image_links = book.get("volumeInfo", {}).get("imageLinks", {})

        image_url = (
            image_links.get("thumbnail")
            or image_links.get("smallThumbnail")
        )

        if image_url:
            image_url = image_url.replace("http://", "https://")
            image_url = image_url.replace("&edge=curl", "")

            if download_image(image_url.replace("zoom=1", "zoom=2"), path):
                return True

            return download_image(image_url, path)

    return False


###search for 4 in the same time
def process_book(item_id):
    path = os.path.join(COVERS_FOLDER, f"{item_id}.jpg")

    # Skip already downloaded covers
    if os.path.exists(path):
        return True

    book = items.loc[items["item_id"] == item_id, "ISBN Valid"]

    if book.empty:
        return False

    isbns = book.iloc[0]

    if not isinstance(isbns, str):
        return False

    isbn_list = [
        isbn.strip()
        for isbn in isbns.split(";")
        if isbn.strip()
    ]

    for source in [open_library_cover, google_books_cover]:
        for isbn in isbn_list:
            if source(isbn, path):
                return True

    return False


found = 0

with ThreadPoolExecutor(max_workers=4) as executor:
    futures = [
        executor.submit(process_book, item_id)
        for item_id in needed
    ]

    for count, future in enumerate(as_completed(futures), start=1):

        if future.result():
            found += 1

        if count % 25 == 0:
            print(
                f"{count} / {len(needed)} books checked, "
                f"{found} covers found"
            )

print(f"Covers found: {found} / {len(needed)}")
