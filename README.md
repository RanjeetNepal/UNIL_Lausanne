# 📚 The Lazy Librarian — Team UNIL_Lausanne

An AI librarian that predicts the **next 10 books** each reader of a university library will borrow.

| | |
|---|---|
| **Final Kaggle score (MAP@10)** | **0.17207** (baseline: 0.15283, **+12.6 %**) |
| **Final model** | Hybrid of three item-to-item recommenders: re-borrowing + collaborative similarity + content similarity (TF-IDF) |
| **Website** | Streamlit, fully offline: `streamlit run app/app.py` |
| **Video** | _<link to the unlisted YouTube video>_ |
| **Team** | _Edon Fazliu_, _Ranjeet Sapkota_, _Emilie Thiên-Thao Pham_ |

---

## Table of contents
1. [Progress table](#progress-table)
2. [Exploratory Data Analysis](#exploratory-data-analysis)
3. [Baseline Performance](#baseline-performance)
4. [Our Model](#our-model)
5. [Performance Gain](#performance-gain)
6. [Examples](#examples)
7. [Tooling & Cost Reflection](#tooling--cost-reflection)
8. [AI-Assisted Coding](#ai-assisted-coding)
9. [Collaboration & Sources](#collaboration--sources)
10. [Leaderboard Score](#leaderboard-score)
11. [Execution Guide](#execution-guide)

---

## Progress table

Local MAP@10 is computed on our own temporal validation split (see [Evaluation set-up](#evaluation-set-up)); "–" means not computed / not submitted.

| # | Model | Local MAP@10 | Kaggle MAP@10 | Notes |
|---|---|---|---|---|
| 1 | Popularity (same 10 books for everyone) | 0.015 | – | non-personalised reference |
| 2 | Item-item CF (cosine) | – | 0.02572 | first experiments, before allowing re-borrowing |
| 3 | Item-item CF, normalised | – | 0.01187 | |
| 4 | User-user CF (30 / 150 neighbours) | – | 0.02928 / 0.03110 | |
| 5 | Content-based (TF-IDF) alone | – | 0.02342 | |
| 6 | Recent books weighted more / + IDF + author / author + genre | – | 0.03151 / 0.03408 / 0.03421 | |
| 7 | User-user CF, already-borrowed books excluded | 0.032 | – | shows why the first experiments scored so low |
| 8 | **Classical item-based CF** | 0.163 | 0.13819 | our reproduction of the classical formula |
| 9 | Classical user-based CF | 0.180 | – | |
| 10 | **History** (re-borrowing only) | 0.191 | 0.15947 | first model above the baseline |
| 11 | Hybrid sparse item-item + repeat boost 3.5 | – | 0.16732 | `experiments/` |
| 12 | Sparse item-item + repeat boost 1.2 (50 / 200 neighbours) | 0.1975 (200) | 0.16847 / 0.16858 | `experiments/` |
| 13 | Sparse item-item + repeat boost 3.0 / 5.0 | – | 0.16821 / 0.16820 | |
| 14 | History + Item-CF | 0.200 | – | notebook 02 |
| 15 | History + Content (TF-IDF) | 0.205 | – | notebook 02 |
| 16 | **Hybrid: History + 0.05 × Item-CF + 0.1 × Content** | **0.208** | **0.17207** | **final model** |

---

## Exploratory Data Analysis

Notebook: `notebooks/01_first_tests.ipynb`.

### The data
| | |
|---|---|
| Interactions (borrows) | 87,047, from January 2023 to October 2024 |
| Users | 7,838 (all of them must be predicted, all have a history) |
| Books in the catalogue | 15,291 (15,109 borrowed at least once) |
| Density of the user × book matrix | **0.053 %** (sparsity 99.95 %) |

### Long-tail distributions
![Interactions distribution](reports/figures/interactions_distribution.png)

- Users: at least 3 borrows, **median 6**, maximum 385. **31 %** of users have only 3 interactions.
- Books: **median 4** borrows, maximum 380. 2,091 books (14 %) were borrowed only once or twice, and 182 books were never borrowed (**item cold start**).
- There is **no user cold start**: every user to predict has a history.

### Key finding: re-borrowing is very frequent
- **26.5 %** of the interactions repeat a (user, book) pair that already exists.
- **52 %** of the users borrowed at least one book more than once.
- In our validation split, **30 %** of the "future" borrows are books the user had already borrowed.

In a library, books are returned: people borrow a textbook again during the semester, a law commentary, a travel guide, a comic for their children, or simply extend a loan. Many recommender systems remove the items a user has already seen, but **here this divides the score by more than 5** (row 7 vs row 9 of the progress table). This finding shaped the whole project.

### When do people borrow?
![Interactions over time](reports/figures/interactions_time.png)

### Book metadata (`items.csv`)
| Field | Missing |
|---|---|
| Title | 0 % |
| Publisher | 0.2 % |
| ISBN | 4.7 % |
| Subjects | 14.5 % |
| Author | 17.4 % |

- The catalogue is mostly **French** (with German and English), from a university library: comics (*Bandes dessinées*, *Mangas*), Swiss law (*Schweiz*, *Bundesrecht*), practical and travel guides, novels, textbooks, children's books. Most frequent publishers: Gallimard, Flammarion, Albin Michel.
- Consequence: a text model must handle French; the subjects are the most informative field for content similarity.

---

## Baseline Performance

- Provided baseline ("classical collaborative filtering"): **MAP@10 = 0.15283** on Kaggle.
- Our reproduction of the classical item-based CF formula: 0.163 locally, **0.13819** on Kaggle.
- The classical user-based CF scores 0.180 locally, which corresponds to about 0.151 on Kaggle with our local/Kaggle ratio: the provided baseline is most likely a **user-based CF**.

![Baselines](reports/figures/baselines.png)

---

## Our Model

Notebook: `notebooks/02_hybrid_model.ipynb`, code: `src/models.py`.

### Idea
Our model combines **three item-to-item recommenders**. They all use the same formula and only differ in the similarity between books:

$$\text{score}_u(i) = \sum_{j \in \text{books of } u} w_u(j) \cdot \text{sim}(i, j)$$

| Component | Similarity sim(i, j) | Weight w_u(j) of the user's books | Role |
|---|---|---|---|
| **History** | 1 if i = j, else 0 (a book is only similar to itself) | number of borrows + recency | books the user will probably **borrow again** |
| **Item-CF** | cosine between the books' borrowers (books borrowed by the same readers) | recency² | **new** books: "readers who borrowed X also borrowed…" |
| **Content** | cosine between TF-IDF vectors of title + author + subjects + publisher | recency² | **new** books with a similar description |

For Item-CF and Content, the similarity of a book with itself is set to 0, so they only propose **other** books. Recency = percentage rank of the last borrow among the user's books (the most recent book has weight 1).

### Combination
Each component's scores are divided by the user's maximum (so they are all between 0 and 1), then:

$$\text{score} = \text{History} + 0.05 \times \text{ItemCF} + 0.1 \times \text{Content}$$

The small weights keep the books already borrowed on top of the list; Item-CF and Content mainly decide **which new books** complete the top-10. The weights were chosen with a grid search on the validation set:

![Hybrid weights](reports/figures/hybrid_weights.png)

### Design choices and why
- **Allow re-borrowing**: the strongest signal in the data (see EDA).
- **Item-to-item rather than user-to-user**: we tested user-user CF; alone it scores 0.180, but most of its hits are books the user already borrowed (a user is perfectly similar to himself). Inside the hybrid it brought no gain (0.2080 → 0.2082), so we kept the simpler model. Item-to-item also gives concrete explanations ("similar to *X*, which you borrowed"), used on the website.
- **No division by the sum of similarities** (unlike the classical item-based formula): that division favours books similar to *few* other books, which are often rare, noisy books.
- **Recent books count more**: it helps the Content model (0.040 → 0.047 alone); for Item-CF the effect inside the hybrid is negligible.
- **TF-IDF for content**: the metadata are short, keyword-like texts (titles, subject headings) in French, for which word overlap works well; TF-IDF is fast (3 s), runs locally and needs no pretrained model.

---

## Performance Gain

![Model comparison](reports/figures/model_comparison.png)

| | Local MAP@10 | Kaggle MAP@10 |
|---|---|---|
| Provided baseline | – | 0.15283 |
| History alone | 0.191 | 0.15947 |
| Our earlier best (sparse item-item + repeat boost) | 0.1975 | 0.16858 |
| **Final hybrid** | **0.208** | **0.17207 (+12.6 % vs baseline)** |

### What improved, and why
**1. Hits split into re-borrows and new books (validation set):**

| Model | Correct re-borrows | Correct new books |
|---|---|---|
| History | 4,348 | 2 |
| Item-CF alone | 3,130 | 494 |
| Content alone | 490 | 1,095 |
| **Hybrid** | **4,352** | **796** |

The hybrid keeps all the re-borrow hits of History and adds **796 correct new books**.

**2. Content helps more than collaborative similarity.** Many books have only 1-2 borrows, so their collaborative similarity is based on one or two readers and is noisy; their title and subjects always exist. Content alone finds twice as many correct new books as Item-CF.

**3. The gain is largest for users with little history:**

![MAP by activity](reports/figures/map_by_activity.png)

| Training borrows of the user | Users | History | Hybrid |
|---|---|---|---|
| 1-2 | 2,445 | 0.188 | **0.219** |
| 3-5 | 2,457 | 0.196 | **0.215** |
| 6-15 | 1,943 | 0.190 | 0.196 |
| 16+ | 993 | 0.186 | 0.188 |

When we know little about a user, his few books leave free slots in the top-10, which are filled by similar books. Very active users mostly re-borrow, and their own books fill the whole top-10.

---

## Examples

### A good recommendation (user 1923, AP@10 = 0.67)
- **History**: *The Babylonian Gilgamesh epic* (borrowed **4 times**), *Sociologie de la jeunesse* (Galland).
- **Real next borrows**: *Enquêter sur la jeunesse* (Amsellem-Mainguy) and *The Babylonian Gilgamesh epic* again.
- **Hybrid top-10**: #1 *The Babylonian Gilgamesh epic* ✅ (History: most borrowed book), #6 *Enquêter sur la jeunesse* ✅ (a new book close to *Sociologie de la jeunesse*: same topic, youth sociology).
- **Why it works**: the re-borrow is caught by History, and the new book is found by similarity although the user borrowed only one sociology book.
- Note: #3 is another edition of *Sociologie de la jeunesse* with a different id — the catalogue contains duplicates.

### A bad recommendation (user 0, AP@10 = 0)
- **History**: 20 different books — pedagogy (*Pour une pédagogie du projet*, *Une classe qui coopère*…), a few essays, and three travel guides (*Pays-Bas*, *Amsterdam : balades urbaines*, *Amsterdam + Rotterdam, Delft et La Haye 2024-2025*).
- **Real next borrows**: *Pays-Bas* and *Amsterdam* (other editions / other guides), a history of the United States, two books on women's health, a sociology book.
- **Hybrid top-10**: 10 books the user had already borrowed, none borrowed again.
- **Why it fails**: the user has more than 10 past books, so History fills the **whole** top-10 and the discovery models never get a slot — although other Netherlands / Amsterdam guides, exactly what he borrowed next, are the kind of books content similarity finds. The other next borrows (US history, health) are new topics that nothing in his history announces.
- **Lesson**: limiting the number of re-borrow slots for very active users could improve the score for this group (see [possible improvements](#lessons-learned-and-possible-improvements)).

More examples can be explored on the website (tab "Compare models" shows the 5 models side by side, with ✅ on books already borrowed).

---

## Tooling & Cost Reflection

### What runs where
| Step | Where | External service? |
|---|---|---|
| Training, tuning, evaluation, submission (notebooks 01-02) | locally, laptop | ❌ none |
| Pre-computed recommendations for the website (`app/recommendations.csv`) | locally (notebook 02) | ❌ none |
| Demo profiles (`app/demo_users.csv`) | locally (`prepare_app.py`) | ❌ none |
| Book covers (`app/covers/`) | data preparation only (`prepare_app.py`) | ✅ Open Library covers API, then Google Books API |
| Website (`app/app.py`) | locally | ❌ none — only reads local files |

### APIs, GenAI tools and pretrained models
| Tool | Purpose | Cost | Necessary? |
|---|---|---|---|
| Open Library covers API | download book covers by ISBN | free, no key | no — only for the website's appearance |
| Google Books API | covers not found on Open Library (better coverage of French books) | free (personal API key, **not included** in the repository) | no — idem |
| _<GenAI assistant used, see below>_ | coding help, debugging, explanations, drafting | _<free / subscription>_ | no, but it saved time |
| Pretrained models (BERT, Sentence-Transformers…) | **not used** | – | – |

Covers were found for _151_ / 428 books (the books shown for the 15 demo profiles). Books without a cover (often academic or Swiss law books) show a placeholder.

### Computational cost
| Step | Time (laptop) | Memory |
|---|---|---|
| History model | ~4 s | small |
| TF-IDF + content similarity (15,291 × 15,291) | ~3 s | ~0.9 GB |
| Collaborative similarity (15,291 × 15,291) | ~18 s | ~0.9 GB |
| Full hybrid training + prediction for 7,838 users | < 1 min | |
| Notebook 02 complete (with tuning, analysis, export) | ~15 min | peak ~4.5 GB |
| Website | instant (reads a 19 MB CSV) | small |

### Scalability, deployability, sustainability
- The **similarity matrices are dense** (n_books²): fine for 15,000 books, but a library with 1 million books would need sparse matrices and keeping only the top-k neighbours per book (as in our earlier sparse model in `experiments/`, which trains in ~3 s with little memory).
- **Deployment**: the recommendations are pre-computed once (e.g. every night), so the website needs no computation and no model at request time.
- **Sustainability**: no GPU, no paid API, no large pretrained model; the only external calls are a few hundred cover downloads, done once.
- **Trade-off**: our earlier sparse model (0.16858) is much cheaper in memory; the final hybrid is more accurate (+2 %) thanks to the content signal. Combining the sparse implementation with the content signal would give the best of both.

---

## AI-Assisted Coding

_<Adapt this section to how your team really worked.>_

We used a generative AI assistant (_<name, e.g. Claude by Anthropic>_) during the project:
- **Planning**: breaking the project into steps (EDA → local evaluation → baselines → hybrid → website → report).
- **Code**: gave idea of what to do to improve the model, helped to code when needed, also mainly for the streamlit website.
- **Debugging**: memory errors with the large similarity matrices (solution: float32 and freeing matrices one at a time), Python / virtual environment set-up, cover download issues (API quota).
- **Learning**: explanations of MAP@10, of why re-borrowing matters, of how TF-IDF can be used inside an item-to-item recommender, and of Streamlit, which we had not used before.
- **Report**: drafting this README from our results.

---

## Collaboration & Sources

- **Libraries**: NumPy, pandas, scikit-learn (`cosine_similarity`, `TfidfVectorizer`), Matplotlib, seaborn, Streamlit, requests.
- **Data sources (preparation only)**: Open Library Covers API (https://openlibrary.org/dev/docs/api/covers), Google Books API (https://developers.google.com/books).
- **Documentation**: scikit-learn and Streamlit documentation.

---

## Leaderboard Score

- **Team name**: UNIL_Lausanne
- **Final Kaggle score (MAP@10)**: **0.17207**
- Submission file: `submissions/hybrid.csv`

---

## Execution Guide

Everything runs **fully offline** once the repository is cloned.

### 1. Install
Requires Python 3.10 or newer.
```bash
git clone <repository URL>
cd UNIL_Lausanne
python -m venv .venv
.venv\Scripts\activate            # Mac / Linux: source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Data
Put the three competition files in `data/` with these names: `interactions.csv`, `items.csv`, `sample_submission.csv`.

### 3. Start the website
```bash
streamlit run app/app.py --server.headless true
```
Then open http://localhost:8501. The pre-computed recommendations, demo profiles and covers are already in `app/`, so nothing else is needed.

In the website:
- choose a **demo profile** or any **user ID** in the sidebar;
- choose the **model** (baseline, History, Item-CF, Content or Hybrid);
- tab **Recommendations**: top-10 with cover, title, author and an explanation; for the hybrid model, split into "Borrow again" and "Discover";
- tabs **Reading history**, **Compare models** (5 models side by side) and **About the models**.

### 4. (Optional) Reproduce the results
```bash
jupyter notebook
```
Run `notebooks/01_first_tests.ipynb`, then `notebooks/02_hybrid_model.ipynb` (*Restart & Run All*, ~15 min, ~4.5 GB of memory). Notebook 02 regenerates `submissions/hybrid.csv` and `app/recommendations.csv`.

### 5. (Optional) Download the covers again — needs internet
```bash
set GOOGLE_BOOKS_KEY=<your free Google Books API key>     # Mac / Linux: export GOOGLE_BOOKS_KEY=...
python app/prepare_app.py
```
