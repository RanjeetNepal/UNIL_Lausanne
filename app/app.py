"""The Lazy Librarian — offline Streamlit application.
Start from the project root: python -m streamlit run app/app.py
Uses local data/items.csv, data/interactions_train.csv (or interactions.csv),
and app/recommendations.csv. No network requests or model training.
"""

## to rerun streamlit run the command below in terminaé
## python -m streamlit run app/app.py


import base64
from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st


APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
DATA_DIR = ROOT / "data"
COVER_DIR = APP_DIR / "covers"
FIGURE_DIR = ROOT / "reports" / "figures"

st.set_page_config(
    page_title="UNIL Lausanne Library | Discover Books",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>

    /* ============================================================
       1. COLOR PALETTE & GLOBAL STYLING
       ============================================================ */

    :root {
        --navy: #172943;
        --gold: #dca445;
        --ink: #17243a;
        --muted: #69788c;
        --canvas: #f7f8fb;
    }

    .stApp {
        background: var(--canvas);
        color: var(--ink);
    }

    .block-container {
        max-width: 1390px;
        padding-top: 3.2rem !important;
        padding-bottom: 3rem;
    }

    #MainMenu {
        visibility: hidden;
    }

    [data-testid="stMain"] {
        color: #17243a;
    }

    [data-testid="stMain"] [data-testid="stMarkdownContainer"] p {
        color: #354963;
    }

    [data-testid="stMain"] label p {
        color: #354963 !important;
    }

    h1, h2, h3 {
        color: #182c48 !important;
        letter-spacing: -.035em;
    }

    h1 {
        font-size: 2.45rem !important;
    }

    [data-testid="stVerticalBlock"] {
        gap: .75rem;
    }


    /* ============================================================
       2. SIDEBAR
       ============================================================ */

    [data-testid="stSidebar"] {
        background: #172943;
    }

    [data-testid="stSidebar"] * {
        color: #ecf1f8;
    }

    [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {
        color: #cdd9e9 !important;
    }

    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] a {
        color: #e9bd6f;
    }

    .sidebar-brand {
        font-size: 23px;
        font-weight: 850;
        letter-spacing: -.035em;
        color: #fff;
        margin: 12px 0 8px;
    }

    .sidebar-sub {
        font-size: 13px;
        line-height: 1.55;
        color: #c5d1e0;
        margin-bottom: 18px;
    }

    .sidebar-step {
        font-size: 10px;
        color: #e6b85f;
        letter-spacing: .13em;
        font-weight: 800;
        margin-top: 12px;
        margin-bottom: 6px;
    }

    .sidebar-foot {
        background: #243a58;
        border: 1px solid #385272;
        border-radius: 12px;
        padding: 14px;
        color: #cbd9eb;
        font-size: 12px;
        line-height: 1.6;
        margin-top: 18px;
    }

    .small-kpi {
        font-size: 11px;
        color: #c5d4e6;
        background: #294360;
        border: 1px solid #3c5675;
        border-radius: 30px;
        display: inline-block;
        padding: 6px 12px;
        margin-top: 14px;
    }


    /* ============================================================
       3. SIDEBAR DROPDOWNS (READER ID & MODEL)
       ============================================================ */

    /* Reader ID and model dropdown */
    [data-testid="stSidebar"] [data-baseweb="select"] > div {
        background-color: #0e1522 !important;
        border: 1px solid #526784 !important;
        border-radius: 10px !important;
    }

    /* Selected value and text being typed */
    [data-testid="stSidebar"] [data-baseweb="select"] input,
    [data-testid="stSidebar"] [data-baseweb="select"] input::placeholder,
    [data-testid="stSidebar"] [data-baseweb="select"] span {
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
    }

    /* Dropdown arrow */
    [data-testid="stSidebar"] [data-baseweb="select"] svg {
        color: #ffffff !important;
        fill: #ffffff !important;
    }

    /* Highlight selected dropdown */
    [data-testid="stSidebar"] [data-baseweb="select"]:focus-within > div {
        border-color: #e7ad49 !important;
    }


    /* ============================================================
       4. HERO BANNER
       ============================================================ */

    .hero {
        background: linear-gradient(
            110deg,
            #192d49 0%,
            #243f60 75%,
            #345676 100%
        );
        border-radius: 18px;
        padding: 23px 27px 20px;
        color: #fff;
        margin: 0 0 8px;
        position: relative;
        overflow: hidden;
    }

    /* Book icon on the right */
    .hero:after {
        content: "📚";
        font-size: 72px;
        opacity: 1;
        position: absolute;
        right: 35px;
        top: 25px;
        z-index: 10;
        pointer-events: none;
    }

    .hero .hero-eyebrow {
        display: block;
        color: #ffda79 !important;
        font-size: 14px !important;
        letter-spacing: .11em;
        font-weight: 900;
        line-height: 1.5;
        margin-bottom: 8px;
        text-shadow: 0 1px 3px #0004;
    }

    .hero h1 {
        color: #fff !important;
        font-size: 1.95rem !important;
        margin: 7px 0 6px !important;
        font-weight: 800;
        line-height: 1.13;
    }

    [data-testid="stMain"] [data-testid="stMarkdownContainer"] .hero p {
        color: #f5f7fc !important;
        font-size: 15px !important;
        font-weight: 500 !important;
        margin: 0 !important;
        max-width: 960px;
        line-height: 1.5 !important;
    }

    .hero p strong {
        color: #ffdb8d !important;
        font-weight: 800;
    }


    /* ============================================================
       5. METRICS & DATA DISPLAY
       ============================================================ */

    [data-testid="stMetric"] {
        background: white;
        border: 1px solid #e1e7ef;
        border-radius: 16px;
        padding: 15px 19px;
        box-shadow: 0 4px 20px #1f334a0a;
    }

    [data-testid="stMetricLabel"] {
        color: #66758b;
    }

    [data-testid="stMetricValue"] {
        color: #182d49;
        font-size: 1.6rem;
    }

    [data-testid="stDataFrame"] {
        border: 1px solid #e2e7ee;
        border-radius: 12px;
        overflow: hidden;
    }


    /* ============================================================
       6. NAVIGATION BUTTONS
       ============================================================ */

    /* Four equal-width navigation buttons */

    /* Inactive buttons */
    [data-testid="stMain"] div[data-testid="stButton"] button[kind="secondary"] {
        background-color: #DCEBFA !important;
        border: 2px solid #B8D0E8 !important;
        border-radius: 12px !important;
        min-height: 56px !important;
        color: #193450 !important;
        font-weight: 700 !important;
    }

    [data-testid="stMain"] div[data-testid="stButton"] button[kind="secondary"] p {
        color: #193450 !important;
        font-size: 16px !important;
        font-weight: 700 !important;
    }

    /* Active button */
    [data-testid="stMain"] div[data-testid="stButton"] button[kind="primary"] {
        background-color: #193450 !important;
        border: 2px solid #193450 !important;
        border-radius: 12px !important;
        min-height: 56px !important;
        color: #FFFFFF !important;
        font-weight: 700 !important;
    }

    [data-testid="stMain"] div[data-testid="stButton"] button[kind="primary"] p {
        color: #FFFFFF !important;
        font-size: 16px !important;
        font-weight: 700 !important;
    }

    /* Hover effect */
    [data-testid="stMain"] div[data-testid="stButton"] button[kind="secondary"]:hover {
        background-color: #C4DDF5 !important;
        border-color: #86B4DF !important;
    }


    /* ============================================================
       7. RADIO BUTTONS
       ============================================================ */

    [data-testid="stRadio"] [role="radiogroup"] {
        gap: .6rem;
    }

    [data-testid="stRadio"] label {
        background: #fff;
        border: 1px solid #dfe6ef;
        padding: 8px 14px;
        border-radius: 20px;
    }

    [data-testid="stRadio"] label:has(input:checked) {
        border-color: #dba348;
        background: #fff7e9;
    }


    /* ============================================================
       8. SECTION HEADINGS & INFORMATION BOXES
       ============================================================ */

    .section-title {
        font-size: 22px;
        color: #1a304b;
        font-weight: 800;
        letter-spacing: -.025em;
        margin: 15px 0 4px;
    }

    .section-note {
        font-size: 14px;
        color: #718095;
        margin: 0 0 14px;
    }

    .empty-state {
        background: #fff;
        border: 1px dashed #bdcbda;
        border-radius: 16px;
        padding: 34px;
        text-align: center;
        color: #62748d;
    }

    .callout {
        background: #fff9ef;
        border: 1px solid #f0d5a4;
        border-radius: 12px;
        padding: 13px 17px;
        color: #74541f;
        font-size: 13px;
        margin: 10px 0 20px;
    }

    .compare-panel {
        background: #fff;
        border: 1px solid #e2e7ef;
        border-radius: 14px;
        padding: 16px;
        margin: 9px 0 16px;
    }


    /* ============================================================
       9. BOOK CATALOG GRID
       ============================================================ */

    .catalog {
        display: grid;
        grid-template-columns: repeat(5, minmax(0, 1fr));
        gap: 15px;
        margin-top: 10px;
        margin-bottom: 25px;
    }


    /* ============================================================
       10. BOOK CARDS
       ============================================================ */

    .book-card {
        min-width: 0;
        background: white;
        border: 1px solid #e1e7ef;
        border-radius: 16px;
        overflow: hidden;
        box-shadow: 0 6px 24px #243d580a;
        transition: transform .18s ease, box-shadow .18s ease;
    }

    .book-card:hover {
        transform: translateY(-3px);
        box-shadow: 0 14px 30px #243d581c;
    }

    /* Book cover image container */
    .book-cover {
        height: 184px;
        margin: 11px 11px 0;
        border-radius: 10px;
        background: linear-gradient(145deg, #e1e9ef, #c5d3e0);
        display: flex;
        justify-content: center;
        align-items: center;
        overflow: hidden;
    }

    .book-cover img {
        width: 100%;
        height: 100%;
        object-fit: contain;
    }

    /* Placeholder when the cover is unavailable */
    .cover-art {
        height: 100%;
        width: 100%;
        background: linear-gradient(145deg, #1d3a58, #385875);
        color: #f5d495;
        display: flex;
        align-items: center;
        justify-content: center;
        flex-direction: column;
        gap: 10px;
    }

    .cover-art .glyph {
        font-size: 43px;
    }

    .cover-art .bookid {
        font-size: 11px;
        letter-spacing: .12em;
        opacity: .7;
    }


    /* ============================================================
       11. BOOK INFORMATION & RECOMMENDATION DETAILS
       ============================================================ */

    .book-info {
        padding: 12px 13px 14px;
    }

    .card-topline {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 5px;
        margin-bottom: 9px;
    }

    .card-rank {
        font-size: 11px;
        color: #b27625;
        letter-spacing: .1em;
        font-weight: 800;
    }

    .card-tag {
        font-size: 10px;
        color: #2f5c82;
        background: #e6f0f9;
        padding: 4px 8px;
        border-radius: 20px;
        font-weight: 750;
        white-space: nowrap;
    }

    .card-tag.repeat {
        background: #fdf0d8;
        color: #9a6319;
    }

    .card-title {
        font-size: 14px;
        line-height: 1.38;
        font-weight: 800;
        color: #1a304b;
        min-height: 57px;
        display: -webkit-box;
        -webkit-line-clamp: 3;
        -webkit-box-orient: vertical;
        overflow: hidden;
        overflow-wrap: anywhere;
    }

    .card-author {
        font-size: 12px;
        color: #69788c;
        min-height: 31px;
        margin-top: 7px;
        display: -webkit-box;
        -webkit-line-clamp: 2;
        -webkit-box-orient: vertical;
        overflow: hidden;
        overflow-wrap: anywhere;
    }

    .card-reason {
        border-top: 1px solid #edf0f4;
        margin-top: 10px;
        padding-top: 9px;
        font-size: 11px;
        color: #677993;
        line-height: 1.4;
        min-height: 37px;
    }


    /* ============================================================
       12. RESPONSIVE DESIGN
       ============================================================ */

    /* Medium screens */
    @media (max-width: 1350px) {
        .catalog {
            grid-template-columns: repeat(4, minmax(0, 1fr));
        }
    }

    /* Tablets */
    @media (max-width: 980px) {
        .catalog {
            grid-template-columns: repeat(3, minmax(0, 1fr));
        }

        .book-cover {
            height: 175px;
        }
    }

    /* Mobile screens */
    @media (max-width: 670px) {
        .catalog {
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 10px;
        }

        .hero {
            padding: 16px 18px;
        }

        .hero h1 {
            font-size: 1.55rem !important;
        }

        .book-cover {
            height: 145px;
        }

        .block-container {
            padding-left: .8rem;
            padding-right: .8rem;
        }

        [data-testid="stTabs"] button[data-baseweb="tab"] {
            padding: 10px 9px !important;
            min-height: 49px;
        }

        [data-testid="stTabs"] button[data-baseweb="tab"] p {
            font-size: .87rem !important;
        }
    }

</style>
""", unsafe_allow_html=True)


@st.cache_data(show_spinner="Loading the library…")
def load_data():
    books_file = DATA_DIR / "items.csv"
    interactions_file = DATA_DIR / "interactions_train.csv"
    if not interactions_file.exists():
        interactions_file = DATA_DIR / "interactions.csv"
    prediction_file = APP_DIR / "recommendations.csv"
    for file in (books_file, interactions_file, prediction_file):
        if not file.exists():
            raise FileNotFoundError(str(file))
    items = pd.read_csv(books_file).drop_duplicates("i").copy()
    items["item_id"] = items["i"].astype(int)
    raw = pd.read_csv(interactions_file)
    interactions = pd.DataFrame({
        "user_id": raw["u"].astype(int),
        "item_id": raw["i"].astype(int),
        "date": pd.to_datetime(raw["t"], unit="s", errors="coerce"),
    })
    recs = pd.read_csv(prediction_file)
    for col in ("user_id", "item_id", "rank"):
        recs[col] = pd.to_numeric(recs[col], errors="raise").astype(int)
    return items, interactions, recs


try:
    items, interactions, recommendations = load_data()
except (FileNotFoundError, KeyError, ValueError) as error:
    st.error(f"Unable to load the local library files: {error}")
    st.info("Required: data/items.csv, data/interactions_train.csv (or interactions.csv), and app/recommendations.csv")
    st.stop()

book_catalog = items.set_index("item_id")
models = recommendations["model"].dropna().drop_duplicates().tolist()
users = sorted(set(interactions["user_id"]) & set(recommendations["user_id"]))
if not users or not models:
    st.error("The recommendation file has no valid users or models.")
    st.stop()


def title_of(book_id):
    if book_id not in book_catalog.index:
        return "Unknown book"
    val = book_catalog.at[book_id, "Title"]
    return str(val).rstrip(" /") if pd.notna(val) else "Unknown book"


def author_of(book_id):
    if book_id not in book_catalog.index:
        return "Author not available"
    val = book_catalog.at[book_id, "Author"]
    return str(val) if pd.notna(val) and str(val).strip() else "Author not available"


def explanation(row, history):
    reason = str(row.get("reason", ""))
    book_id = int(row["item_id"])
    if reason == "history":
        n = int((history["item_id"] == book_id).sum())
        return f"Borrowed previously · {n} time{'s' if n != 1 else ''}"
    ref = row.get("reason_item_id")
    if reason in ("cf", "content") and pd.notna(ref):
        try:
            linked_title = title_of(int(ref))
        except (TypeError, ValueError):
            linked_title = "a borrowed book"
        if reason == "cf":
            return f"Readers of “{linked_title}” also borrowed this"
        return f"Similar topics to “{linked_title}”"
    if reason == "popular":
        return "Popular in the library"
    return "Recommended from borrowing patterns"


@st.cache_data(show_spinner=False, max_entries=400)
def cover_data_uri(book_id):
    path = COVER_DIR / f"{book_id}.jpg"
    if not path.is_file():
        return None
    try:
        if path.stat().st_size > 1_500_000:
            return None
        mime = "image/jpeg"
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        return f"data:{mime};base64,{encoded}"
    except OSError:
        return None


def card_html(row, history, borrowed_set):
    book_id = int(row["item_id"])
    is_repeat = book_id in borrowed_set
    cover = cover_data_uri(book_id)
    if cover:
        visual = f'<img src="{cover}" alt="Cover of {escape(title_of(book_id), quote=True)}">'
    else:
        visual = f'<div class="cover-art"><span class="glyph">📖</span><span class="bookid">BOOK {book_id}</span></div>'
    label = "BORROW AGAIN" if is_repeat else "DISCOVER"
    tag_cls = "repeat" if is_repeat else ""
    return f'''<article class="book-card" aria-label="Rank {int(row['rank'])}: {escape(title_of(book_id), quote=True)}">
        <div class="book-cover">{visual}</div>
        <div class="book-info">
          <div class="card-topline"><span class="card-rank">#{int(row['rank']):02d} PICK</span><span class="card-tag {tag_cls}">{label}</span></div>
          <div class="card-title" title="{escape(title_of(book_id), quote=True)}">{escape(title_of(book_id))}</div>
          <div class="card-author" title="{escape(author_of(book_id), quote=True)}">{escape(author_of(book_id))}</div>
          <div class="card-reason">{escape(explanation(row, history))}</div>
        </div>
      </article>'''


def book_grid(rows, history, borrowed_set):
    if rows.empty:
        st.markdown('<div class="empty-state">No books match these filters. Try another view or search term.</div>', unsafe_allow_html=True)
        return
    cards = "".join(card_html(row, history, borrowed_set) for _, row in rows.iterrows())
    st.markdown(f'<div class="catalog">{cards}</div>', unsafe_allow_html=True)


# Controls
st.sidebar.markdown('<div class="sidebar-brand">📚 UNIL Lausanne</div>', unsafe_allow_html=True)
st.sidebar.markdown('<div class="sidebar-sub">We provide the top selection of 10 books for you.</div>', unsafe_allow_html=True)
st.sidebar.divider()
st.sidebar.markdown('<div class="sidebar-step">01 · CHOOSE A READER</div>', unsafe_allow_html=True)
user_id = int(st.sidebar.selectbox("Reader ID", options=users, index=0, key="reader_choice", help="Type an ID to search among available readers."))
st.sidebar.markdown('<div class="sidebar-step">02 · CHOOSE A MODEL</div>', unsafe_allow_html=True)
hybrid_index = next((i for i, m in enumerate(models) if "hybrid" in m.lower()), len(models) - 1)
model = st.sidebar.selectbox("Recommendation method", options=models, index=hybrid_index, key="model_choice")
st.sidebar.markdown('<div class="sidebar-foot"><strong>How to use</strong><br>1. Select a reader and model.<br>2. Browse the ten recommendations.<br>3. Filter by books to reborrow or new discoveries.<br>4. Open Reading history or Compare models for details.</div>', unsafe_allow_html=True)
st.sidebar.markdown('<div class="small-kpi">● Fully offline · Saved recommendations</div>', unsafe_allow_html=True)

history = interactions[interactions["user_id"] == user_id].sort_values("date", ascending=False)
borrowed = set(history["item_id"])
selected = recommendations[(recommendations["user_id"] == user_id) & (recommendations["model"] == model)].sort_values("rank").head(10)
repeats = int(selected["item_id"].isin(borrowed).sum())
last_date = history["date"].max()

st.markdown(f'''<section class="hero">
<div class="hero-eyebrow">PERSONALIZED BOOK DISCOVERY · READER {user_id}</div>
<h1>Find your next great read.</h1>
<p>10 personalized book recommendations from <strong>{escape(str(model))}</strong>. Revisit favorites or discover new titles.</p>
</section>''', unsafe_allow_html=True)

m1, m2, m3, m4 = st.columns(4, gap="medium")
m1.metric("Past borrowings", f"{len(history):,}")
m2.metric("Different books read", f"{len(borrowed):,}")
m3.metric("Books to borrow again", f"{repeats} / {len(selected)}")
m4.metric("Last library visit", last_date.strftime("%d %b %Y") if pd.notna(last_date) else "Unknown")

# Navigation
if "current_page" not in st.session_state:
    st.session_state.current_page = "📚 For you"

navigation_pages = [
    "📚 For you",
    "🕘 Reading history",
    "⚖️ Compare models",
    "ℹ️ How it works"
]

nav_columns = st.columns(4, gap="small")
for column, label in zip(nav_columns, navigation_pages):
    with column:
        active = st.session_state.current_page == label
        if st.button(
            label,
            key=f"nav_{navigation_pages.index(label)}",
            use_container_width=True,
            type="primary" if active else "secondary"
        ):
            st.session_state.current_page = label
            st.rerun()

page = st.session_state.current_page

if page == "📚 For you":
    st.markdown('<div class="section-title">Your recommended bookshelf</div>', unsafe_allow_html=True)
    st.markdown('<p class="section-note">Explore your top 10 recommendations. Filter familiar books or discover new titles.</p>', unsafe_allow_html=True)
    filter_col, search_col = st.columns([1.2, 2], gap="medium")
    with filter_col:
        view = st.radio("Show books", ["All 10", "Borrow again", "Discover"], horizontal=True, key="book_filter")
    with search_col:
        search = st.text_input("Search these recommendations", placeholder="Search title or author…", key="book_search")

    shown = selected.copy()
    if view == "Borrow again":
        shown = shown[shown["item_id"].isin(borrowed)]
    elif view == "Discover":
        shown = shown[~shown["item_id"].isin(borrowed)]
    if search.strip():
        term = search.casefold().strip()
        shown = shown[shown["item_id"].apply(
            lambda book: term in title_of(book).casefold() or term in author_of(book).casefold()
        )]
    st.caption(f"Showing {len(shown)} of {len(selected)} recommendations · Ranking unchanged")
    book_grid(shown, history, borrowed)

    if repeats == len(selected) and len(selected):
        st.markdown('<div class="callout"><strong>Why are all ten books repeats?</strong> This reader’s borrowing patterns strongly favor familiar books. Choose another model to compare new-book suggestions.</div>', unsafe_allow_html=True)
    with st.expander("What do the recommendation labels mean?"):
        st.write("**Borrow again:** A book already in this reader’s borrowing history. **Discover:** A book not previously borrowed by this reader. Explanations are generated from saved model reasons, not from an online AI service.")

if page == "🕘 Reading history":
    st.markdown('<div class="section-title">Reading history</div>', unsafe_allow_html=True)
    st.caption("Actual borrowing records, newest first. Repeated entries indicate that the book was borrowed more than once.")
    table = history.merge(items[["item_id", "Title", "Author", "Subjects"]], on="item_id", how="left")
    table["Title"] = table["Title"].fillna("Unknown title").astype(str).str.rstrip(" /")
    table = table.rename(columns={"date": "Borrowed on", "Title": "Book", "Author": "Author", "Subjects": "Topics"})
    st.dataframe(table[["Borrowed on", "Book", "Author", "Topics"]], hide_index=True, use_container_width=True, height=410)
    if not history.empty:
        recent = history.copy()
        recent["Month"] = recent["date"].dt.to_period("M").astype(str)
        monthly = recent.groupby("Month").size().rename("Borrowings")
        if len(monthly) > 1:
            st.markdown("#### Borrowing activity over time")
            st.bar_chart(monthly)

if page == "⚖️ Compare models":
    st.markdown('<div class="section-title">Compare methods for this reader</div>', unsafe_allow_html=True)
    st.caption("Each method predicts its own list. This comparison uses the same reader and shows whether a book was borrowed before.")
    other_models = [m for m in models if m != model]
    if other_models:
        competitor = st.selectbox("Compare with", other_models, key="competitor_model")
        left, right = st.columns(2, gap="large")
        for column, chosen_model in [(left, model), (right, competitor)]:
            rows = recommendations[(recommendations["user_id"] == user_id) & (recommendations["model"] == chosen_model)].sort_values("rank").head(10)
            with column:
                with st.container(border=True):
                    st.markdown(f"#### {chosen_model}")
                    st.caption(f"{int(rows['item_id'].isin(borrowed).sum())} repeat suggestions · {len(rows)} total")
                    for _, row in rows.iterrows():
                        book_id = int(row["item_id"])
                        badge = "↻" if book_id in borrowed else "✦"
                        st.markdown(f"**{int(row['rank']):02d}. {badge} {title_of(book_id)}**  ")
                        st.caption(author_of(book_id))
        st.caption("↻ Previously borrowed · ✦ New discovery")
    else:
        st.info("There is only one model available in recommendations.csv.")

if page == "ℹ️ How it works":

    st.markdown(
        '<div class="section-title">How our recommendations work</div>',
        unsafe_allow_html=True
    )

    st.write(
        "The app uses predictions calculated before launch. "
        "Selecting a reader or switching models does not retrain anything."
    )

    # ---------------------------------------------------------
    # Recommendation methods
    # ---------------------------------------------------------

    st.markdown("""
| Method | How it recommends books |
|---|---|
| History | Uses previous borrowings and recency to predict reborrowing |
| Item-item CF | Recommends books borrowed by readers with similar book choices |
| TF-IDF Content | Finds similar books based on titles, authors, subjects and publishers |
| Final hybrid | Combines history with item-item CF and TF-IDF similarity |
""")

    st.info(
        "Final hybrid: normalized History + 0.05 × Item-CF + 0.10 × Content. "
        "Historical Kaggle MAP@10: 0.17207."
    )

    # ---------------------------------------------------------
    # Experimental evidence
    # ---------------------------------------------------------

    st.markdown("#### Experimental evidence")

    for figure, label in [
        ("model_comparison.png", "Local validation results"),
        ("hybrid_weights.png", "Tuning the final hybrid weights"),
    ]:
        image = FIGURE_DIR / figure

        if image.is_file():
            st.image(
                str(image),
                caption=label,
                use_container_width=True
            )

    # ---------------------------------------------------------
    # Offline execution information
    # ---------------------------------------------------------

    st.caption(
        "All books, prediction lists, metadata and images are local files. "
        "No network calls are made when using the website."
    )
