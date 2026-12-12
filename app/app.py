"""
The Lazy Librarian — website.

Run from the project folder with:
    streamlit run app/app.py

The site works fully offline: it only reads local files
(data/items.csv, data/interactions.csv, app/recommendations.csv and the
covers in app/covers/). No model is trained and no external service is called.
"""

import os

import pandas as pd
import streamlit as st

APP_FOLDER = os.path.dirname(__file__)
DATA_FOLDER = os.path.join(APP_FOLDER, "..", "data")
FIGURES_FOLDER = os.path.join(APP_FOLDER, "..", "reports", "figures")
COVERS_FOLDER = os.path.join(APP_FOLDER, "covers")

st.set_page_config(page_title="The Lazy Librarian", page_icon="📚", layout="wide")


# ---------------------------------------------------------------------------
# Data loading (cached: the files are read only once)
# ---------------------------------------------------------------------------

@st.cache_data
def load_data():
    items = pd.read_csv(os.path.join(DATA_FOLDER, "items.csv"))
    items["item_id"] = items["i"]
    raw = pd.read_csv(os.path.join(DATA_FOLDER, "interactions.csv"))
    interactions = pd.DataFrame({"user_id": raw["u"], "item_id": raw["i"],
                                 "date": pd.to_datetime(raw["t"], unit="s")})
    recommendations = pd.read_csv(os.path.join(APP_FOLDER, "recommendations.csv"))
    return items, interactions, recommendations


items, interactions, recommendations = load_data()
titles = items.set_index("item_id")["Title"]
authors = items.set_index("item_id")["Author"]
MODELS = list(recommendations["model"].unique())


def clean_title(title):
    """Library titles end with ' /' (catalogue convention): remove it."""
    return str(title).rstrip(" /")


def cover_path(item_id):
    """Path of the cover image if it was downloaded during data preparation, else None."""
    path = os.path.join(COVERS_FOLDER, f"{item_id}.jpg")
    return path if os.path.exists(path) else None


def explanation(row, user_history):
    """Short text explaining why a book is recommended."""
    if row["reason"] == "history":
        n = (user_history["item_id"] == row["item_id"]).sum()
        return f"📚 You borrowed it before ({n}×)"
    if row["reason"] == "cf":
        return f"👥 Readers of *{clean_title(titles[row['reason_item_id']])}* also borrowed it"
    if row["reason"] == "content":
        return f"🔤 Similar to *{clean_title(titles[row['reason_item_id']])}* (title, subjects)"
    if row["reason"] == "popular":
        return "⭐ Popular in the library"
    return "📈 Baseline score"


def show_book_grid(rows, user_history, columns_per_row=5):
    """Shows books as cards (cover, title, author, explanation)."""
    for start in range(0, len(rows), columns_per_row):
        columns = st.columns(columns_per_row)
        for column, (_, row) in zip(columns, rows.iloc[start:start + columns_per_row].iterrows()):
            with column:
                path = cover_path(row["item_id"])
                if path:
                    st.image(path, width=150)  # fixed size: small covers are not stretched (blurry)
                else:
                    st.markdown("<div style='height:220px;width:150px;border-radius:8px;background:#eef2f7;"
                                "display:flex;align-items:center;justify-content:center;font-size:48px'>📖</div>",
                                unsafe_allow_html=True)
                st.markdown(f"**{row['rank']}. {clean_title(titles[row['item_id']])}**")
                author = authors[row["item_id"]]
                st.caption(author if isinstance(author, str) else "Unknown author")
                if user_history is not None:
                    st.caption(explanation(row, user_history))


# ---------------------------------------------------------------------------
# Sidebar: choose a user and a model
# ---------------------------------------------------------------------------

st.sidebar.title("📚 The Lazy Librarian")
st.sidebar.write("An AI librarian that predicts what each reader will borrow next.")

demo_file = os.path.join(APP_FOLDER, "demo_users.csv")
mode = st.sidebar.radio("Choose a reader", ["Demo profile", "Any user ID"])
if mode == "Demo profile" and os.path.exists(demo_file):
    demo_users = pd.read_csv(demo_file)
    label = st.sidebar.selectbox("Demo profile", demo_users["label"])
    user_id = int(demo_users[demo_users["label"] == label]["user_id"].values[0])
else:
    user_id = int(st.sidebar.number_input("User ID", min_value=0,
                                          max_value=int(interactions["user_id"].max()), value=42))

model = st.sidebar.selectbox("Recommender model", MODELS, index=len(MODELS) - 1)
st.sidebar.info("All recommendations are pre-computed and loaded from local files: the site runs fully offline.")

user_history = interactions[interactions["user_id"] == user_id].sort_values("date", ascending=False)
user_recommendations = recommendations[(recommendations["user_id"] == user_id) &
                                       (recommendations["model"] == model)].sort_values("rank")

# ---------------------------------------------------------------------------
# Main page
# ---------------------------------------------------------------------------

st.title(f"Reader #{user_id}")
col1, col2, col3 = st.columns(3)
col1.metric("Borrows", len(user_history))
col2.metric("Different books", user_history["item_id"].nunique())
col3.metric("Last visit", user_history["date"].max().strftime("%d.%m.%Y"))

tab_reco, tab_history, tab_compare, tab_about = st.tabs(
    ["✨ Recommendations", "🕘 Reading history", "⚖️ Compare models", "ℹ️ About the models"])

with tab_reco:
    st.subheader(f"Top-10 — {model}")
    if model.startswith("Hybrid"):
        again = user_recommendations[user_recommendations["reason"] == "history"]
        discover = user_recommendations[user_recommendations["reason"] != "history"]
        if len(again) > 0:
            st.markdown("#### 📚 Borrow again")
            show_book_grid(again, user_history)
        if len(discover) > 0:
            st.markdown("#### ✨ Discover")
            show_book_grid(discover, user_history)
        else:
            # Very active readers: books they will probably borrow again fill the whole top-10.
            # We still show the best NEW books from the two similarity models (outside the top-10).
            st.markdown("#### ✨ Discover — more new books for you")
            st.caption("This reader's top-10 is full of books they are likely to borrow again. "
                       "Here are the best new books from our two similarity models (not part of the top-10).")
            borrowed_ids = set(user_history["item_id"])
            new_books = recommendations[(recommendations["user_id"] == user_id) &
                                        (recommendations["model"].str.startswith(("Content", "Item-CF")))]
            new_books = new_books.sort_values("rank")
            new_books = new_books[~new_books["item_id"].isin(borrowed_ids)].drop_duplicates("item_id").head(5)
            show_book_grid(new_books, user_history)
    else:
        show_book_grid(user_recommendations, user_history)

with tab_history:
    st.subheader("Books borrowed by this reader (most recent first)")
    history_table = pd.merge(user_history, items[["item_id", "Title", "Author", "Subjects"]], on="item_id")
    history_table["Title"] = history_table["Title"].apply(clean_title)
    st.dataframe(history_table[["date", "Title", "Author", "Subjects"]], width="stretch", hide_index=True)

with tab_compare:
    st.subheader("The same reader, every model")
    st.write("✅ marks books this reader has already borrowed.")
    borrowed = set(user_history["item_id"])
    columns = st.columns(len(MODELS))
    for column, model_name in zip(columns, MODELS):
        with column:
            st.markdown(f"**{model_name}**")
            rows = recommendations[(recommendations["user_id"] == user_id) &
                                   (recommendations["model"] == model_name)].sort_values("rank")
            for _, row in rows.iterrows():
                mark = "✅ " if row["item_id"] in borrowed else ""
                st.write(f"{row['rank']}. {mark}{clean_title(titles[row['item_id']])}")

with tab_about:
    st.subheader("How the recommendations are made")
    st.markdown("""
| Model | Idea | Can suggest new books? |
|---|---|---|
| **Baseline (classical item-CF)** | Classical item-to-item collaborative filtering | ✅ |
| **History** | Your own past books, by number of borrows and recency (re-borrowing is very frequent in a library) | ❌ |
| **Item-CF** | "Readers who borrowed this book also borrowed…" (recent books count more) | ✅ |
| **Content** | Books whose title, author, subjects and publisher are similar (TF-IDF) | ✅ |
| **Hybrid** | History first, then the best new books from Item-CF and Content | ✅ |
""")
    for figure, caption in [("model_comparison.png", "MAP@10 of every model on our validation set"),
                            ("hybrid_weights.png", "Tuning of the hybrid weights")]:
        path = os.path.join(FIGURES_FOLDER, figure)
        if os.path.exists(path):
            st.image(path, caption=caption)
