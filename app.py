"""Review Match: read Goodreads reviews against your own criteria.

Secrets (Streamlit settings, or .streamlit/secrets.toml locally):
    APP_PASSWORD        password for the app (omit only for local testing)
    OPENAI_API_KEY      reads reviews with gpt-4.1-mini
    HF_DATASET_REPO     e.g. "eliz19/review-match-data" (private)
    HF_TOKEN            Hugging Face read token for that repo
    HF_CACHE_TOKEN      optional write token: saves the evidence cache to the repo,
                        so processed books survive app restarts
    DAILY_BUDGET_USD    optional spending cap per day (default 2)
    LOCAL_DATA_DIR      optional: use local data files instead of downloading
    FAKE_LLM            optional: "1" uses a fake model (tests and offline demos)
"""

import hmac
import os
import threading
import uuid

import streamlit as st

from reviewmatch import PRESETS, WEIGHT_LABELS
from reviewmatch.cache import EvidenceCache
from reviewmatch.data import CACHE_FILE, DataStore, download_cache, download_data, upload_cache
from reviewmatch.engine import PROMPT_VERSION, BudgetExceeded, Engine
from reviewmatch.llm import FakeLLM, OpenAIChat
from reviewmatch.score import Characteristic

st.set_page_config(page_title="Review Match", page_icon="📚", layout="wide")

MIN_REVIEWS_DEFAULT = 5
QUOTES_SHOWN = 6
PRESENCE_WORDS = {"present": "has it", "absent": "lacks it"}


def secret(name, default=None):
    try:
        value = st.secrets.get(name)
    except Exception:
        value = None
    return value if value not in (None, "") else os.environ.get(name, default)


# ---------------------------------------------------------------- password ---

def require_password():
    password = secret("APP_PASSWORD")
    if not password or st.session_state.get("authed"):
        return
    st.title("📚 Review Match")
    entered = st.text_input("Password", type="password", key="password_input")
    if entered:
        if hmac.compare_digest(entered, str(password)):
            st.session_state.authed = True
            st.rerun()
        st.error("That password isn't right.")
    st.caption("A research prototype for R175 CounterTechnologies. Ask the author for access.")
    st.stop()


# ---------------------------------------------------------------- resources --

@st.cache_resource(show_spinner="Loading the book data. The first start takes a minute or two ...")
def get_engine():
    repo, token = secret("HF_DATASET_REPO"), secret("HF_TOKEN")
    data_dir = secret("LOCAL_DATA_DIR")
    work_dir = data_dir or "data"
    if not data_dir:
        missing = [n for n in ("HF_DATASET_REPO", "HF_TOKEN") if not secret(n)]
        if missing:
            raise RuntimeError(
                f"missing secret(s): {', '.join(missing)}. In Manage app → Settings → Secrets, "
                "add them as NAME = \"value\" lines, with no [section] heading above them.")
        download_data(repo, token, work_dir)
        download_cache(repo, token, work_dir)
    store = DataStore(work_dir)

    if secret("FAKE_LLM"):
        llm = FakeLLM()
    elif secret("OPENAI_API_KEY"):
        llm = OpenAIChat(secret("OPENAI_API_KEY"), secret("OPENAI_MODEL", "gpt-4.1-mini"))
    else:
        llm = None
    model = llm.model if llm else secret("OPENAI_MODEL", "gpt-4.1-mini")
    cache = EvidenceCache(os.path.join(work_dir, CACHE_FILE), model, PROMPT_VERSION)
    return Engine(store, cache, llm, daily_budget_usd=float(secret("DAILY_BUDGET_USD", 2)))


def save_cache_in_background(engine):
    repo, token = secret("HF_DATASET_REPO"), secret("HF_CACHE_TOKEN")
    if not (repo and token) or secret("LOCAL_DATA_DIR"):
        return

    def run():
        try:
            engine.cache.flush()
            upload_cache(repo, token, engine.cache.path)
        except Exception as exc:  # never break the app over a backup
            print("Cache upload failed:", exc)

    threading.Thread(target=run, daemon=True).start()


# --------------------------------------------------------- characteristics ---

def _new_row(text="", weight=0):
    rid = uuid.uuid4().hex[:8]
    st.session_state[f"text_{rid}"] = text
    st.session_state[f"weight_{rid}"] = weight
    return rid


def load_preset(name):
    st.session_state.rows = [_new_row(t, w) for t, w in PRESETS[name]]
    st.session_state.preset = name


def add_row():
    text = st.session_state.get("new_char", "").strip()
    if text:
        st.session_state.rows.append(_new_row(text, 1))
    st.session_state.new_char = ""


def clear_rows():
    st.session_state.rows = []
    st.session_state.preset = None


def remove_row(rid):
    st.session_state.rows = [r for r in st.session_state.rows if r != rid]


def current_characteristics():
    out = []
    for rid in st.session_state.rows:
        text = st.session_state.get(f"text_{rid}", "").strip()
        if text:
            out.append(Characteristic(text, int(st.session_state.get(f"weight_{rid}", 0))))
    return out


def sidebar(engine):
    st.sidebar.header("What matters to you")
    st.sidebar.caption("Describe what you look for, or avoid, in your own words. "
                       "Changing how much you like something re-scores instantly; "
                       "new wording means the reviews are read again for it.")
    cols = st.sidebar.columns(3)
    for i, (col, name) in enumerate(zip(cols, PRESETS)):
        col.button(name, key=f"preset_{i}", on_click=load_preset, args=(name,),
                   help=f"Load an example {name.lower()} reader", width="stretch")
    cols[2].button("Clear all", key="clear_all", on_click=clear_rows, width="stretch")
    if st.session_state.get("preset"):
        st.sidebar.caption(f"Loaded: {st.session_state.preset}")

    for rid in list(st.session_state.rows):
        box = st.sidebar.container(border=True)
        top = box.columns([6, 1])
        top[0].text_input("Characteristic", key=f"text_{rid}", label_visibility="collapsed")
        top[1].button("✕", key=f"del_{rid}", on_click=remove_row, args=(rid,),
                      help="Remove this characteristic")
        box.select_slider("How you feel about it", options=list(WEIGHT_LABELS),
                          format_func=WEIGHT_LABELS.get, key=f"weight_{rid}",
                          label_visibility="collapsed")

    add = st.sidebar.columns([4, 1], vertical_alignment="bottom")
    add[0].text_input("Add a characteristic", key="new_char",
                      placeholder="e.g. witty dialogue", on_change=add_row)
    add[1].button("Add", key="add_char", on_click=add_row, width="stretch")

    st.sidebar.divider()
    budget = engine.daily_budget_usd
    st.sidebar.caption(
        f"Model: {engine.model} · spent today: ${engine.cache.spent_today():.3f}"
        + (f" of ${budget:.2f}" if budget is not None else "")
        + f" · {engine.cache.count():,} readings cached")


# ------------------------------------------------------------------ search ---

def search_panel(engine):
    if "query" not in st.session_state:  # restore the last search after visiting a book
        st.session_state.query = st.session_state.get("last_query", "")
    query = st.text_input("Search for a book by title or author", key="query",
                          placeholder="e.g. Wuthering Heights")
    st.session_state.last_query = query
    only_reviewed = st.checkbox(f"Only books with at least {MIN_REVIEWS_DEFAULT} written reviews",
                                value=True, key="only_reviewed")
    if not query.strip():
        return
    hits = engine.store.search(query, limit=8,
                               min_sampled=MIN_REVIEWS_DEFAULT if only_reviewed else 0)
    if not hits:
        st.info("No matching books. Try fewer words, or untick the filter above.")
        return
    for w in hits:
        c = st.columns([7, 3, 2])
        year = f" ({w['year']})" if w["year"] else ""
        c[0].markdown(f"**{w['title']}**{year}  \n{w['author'] or 'Unknown author'}")
        avg = f"{w['avg_rating']:.2f} ★" if w["avg_rating"] else "no ratings"
        c[1].markdown(f"{avg} · {w['ratings_count']:,} ratings  \n"
                      f"{w['n_sampled']} written reviews sampled")
        if c[2].button("Open", key=f"open_{w['work_id']}", width="stretch"):
            st.session_state.work_id = w["work_id"]
            st.rerun()


# -------------------------------------------------------------------- book ---

def quote_card(q):
    feeling = WEIGHT_LABELS[q.weight].lower()
    line = (f"**{q.characteristic}** · the review says the book {PRESENCE_WORDS[q.presence]} "
            f"· you: {feeling} · {q.stars}★ review")
    body = f"{line}\n\n> {q.quote}"
    if q.reversal:
        who = "disliked" if q.attitude == "negative" else "liked"
        body += (f"\n\n:orange-badge[↺ the reviewer {who} this, but for you it counts the other way]")
    return body


def quote_column(col, title, items, empty):
    col.subheader(title)
    if not items:
        col.caption(empty)
        return
    for q in items[:QUOTES_SHOWN]:
        col.container(border=True).markdown(quote_card(q))
    if len(items) > QUOTES_SHOWN:
        with col.expander(f"{len(items) - QUOTES_SHOWN} more"):
            for q in items[QUOTES_SHOWN:]:
                st.markdown(quote_card(q))
                st.divider()


def book_panel(engine, work_id, chars):
    work, reviews = engine.load(work_id)
    if not work:
        st.warning("That book isn't in the data.")
        return

    head = st.columns([1, 6])
    if work["image_url"] and "nophoto" not in work["image_url"]:
        head[0].image(work["image_url"], width=90)
    year = f" ({work['year']})" if work["year"] else ""
    head[1].markdown(f"## {work['title']}{year}\n{work['author'] or 'Unknown author'}")
    if head[1].button("← Back to search"):
        st.session_state.work_id = None
        st.rerun()

    if not reviews:
        st.info("This book has no written reviews in the 2017 data, so there is nothing to read.")
        return

    unread = engine.unread(reviews, chars)
    if unread:
        names = ", ".join(f"“{c.text}”" for c in unread)
        est = engine.estimate_usd(len(reviews), len(unread))
        st.info(f"Not read yet for this book: {names}. Reading its {len(reviews)} sampled reviews "
                f"for {'it' if len(unread) == 1 else 'them'} costs about ${est:.3f}.")
        if st.button("Read the reviews for my characteristics", type="primary"):
            bar = st.progress(0.0, text="Reading reviews ...")
            try:
                stats = engine.process(
                    reviews, chars,
                    progress=lambda d, t: bar.progress(d / t, text=f"Reading reviews ... {d} of {t} batches"))
                if stats["failed_batches"]:
                    st.warning(f"{stats['failed_batches']} batch(es) failed; press the button again to retry them.")
                save_cache_in_background(engine)
                st.rerun()
            except BudgetExceeded as exc:
                st.error(str(exc))
            except Exception as exc:
                st.error(f"Reading failed: {exc}")

    active = [c for c in chars if c.weight]
    result = engine.result(work, reviews, chars)

    m = st.columns(3)
    m[0].metric("Goodreads average", f"{result.average:.2f} ★",
                help=f"All {result.n_ratings:,} ratings in the 2017 data, star-only ones included.")
    if not active:
        m[1].info("Add characteristics in the sidebar, and mark how you feel about them, to see your match.")
        return
    if unread:  # the match only appears once the reviews are read for every characteristic
        return
    m[1].metric("Your match", f"{result.match:.2f} ★", delta=f"{result.match - result.average:+.2f}",
                help="The same ratings, with the written reviews re-read for your characteristics.")
    m[2].metric("Reviews that spoke to your characteristics",
                f"{result.n_with_evidence} of {result.n_reviews}")

    if result.n_with_evidence < 10:
        st.caption("Few reviews mention your characteristics, so your match stays close to the "
                   "average and is less certain.")

    rows = [{"Characteristic": c.text, "You": WEIGHT_LABELS[c.weight],
             "Says the book has it": c.present, "Says it lacks it": c.absent,
             "Unclear": c.unclear, "Effect on your match": round(c.effect, 2)}
            for c in result.characteristics]
    st.dataframe(rows, hide_index=True, width="stretch",
                 column_config={"Effect on your match": st.column_config.NumberColumn(format="%+.2f")})

    left, right = st.columns(2)
    quote_column(left, "What raises your match", result.raises,
                 "No review gave evidence that raises your match.")
    quote_column(right, "What lowers your match", result.lowers,
                 "No review gave evidence that lowers your match.")

    with st.expander("How this is calculated"):
        st.markdown(
            "Goodreads averages every rating, as if each were a verdict that applies to everyone. "
            "Here, each written review is read for what it says the book **contains**, against your "
            "characteristics, and moves from the reviewer's stars towards your verdict in proportion "
            "to how much of what you care about it covers. A review that mentions none of your "
            "characteristics keeps its stars.\n\n"
            "Only a few percent of ratings come with a written review, and written reviewers tend to "
            "be harsher. So the written reviews at each star level speak for **all** the ratings at "
            "that level, star-only ones included:")
        st.dataframe([{"Stars": f"{lv['stars']}★", "Share of all ratings": f"{lv['share']:.1%}",
                       "Written reviews sampled": lv["n_sample"],
                       "Their value for you": round(lv["mean_personal"], 2)}
                      for lv in result.levels], hide_index=True)
        if result.written_only_match is not None:
            st.caption(f"For comparison, the written reviews that mention your characteristics "
                       f"average {result.written_only_match:.2f} for you on their own (the Milestone 3 measure).")
        st.caption("Data: UCSD Goodreads Book Graph, collected 2017 (Wan & McAuley 2018; Wan et al. "
                   "2019), academic use only. The sample is random among reviews of at least 10 words.")

    with st.expander(f"All {len(reviews)} sampled reviews"):
        personal = {x.review_id: x for x in result.reviews}
        for r in reviews:
            p = personal[r.review_id]
            tag = f" → {p.personal:.1f} for you" if p.m is not None else ""
            st.markdown(f"**{r.stars}★{tag}**  \n{r.text[:600]}{'...' if len(r.text) > 600 else ''}")
            st.divider()


# -------------------------------------------------------------------- main ---

def main():
    require_password()
    if "rows" not in st.session_state:
        st.session_state.rows = []
        st.session_state.work_id = None
    try:
        engine = get_engine()
    except Exception as exc:
        st.error(f"Couldn't load the data: {exc}")
        st.stop()

    sidebar(engine)
    st.title("📚 Review Match")
    st.caption("A star average treats every review as a verdict that applies to everyone. "
               "This reads the same reviews against what **you** care about, and shows its working.")
    if engine.llm is None:
        st.warning("No OpenAI key is configured, so only books that were already read can be scored.")

    if st.session_state.get("work_id"):
        book_panel(engine, st.session_state.work_id, current_characteristics())
    else:
        search_panel(engine)


main()
