"""Review Match: read Goodreads reviews against your own criteria.

Secrets (Streamlit settings, or .streamlit/secrets.toml locally):
    APP_PASSWORD        password for the app (omit only for local testing)
    OPENAI_API_KEY      reads reviews with gpt-4.1-mini
    HF_DATASET_REPO     e.g. "eliz19/review-match-data" (private)
    HF_TOKEN            Hugging Face read token for that repo
    HF_CACHE_TOKEN      optional write token: saves the evidence cache to the repo,
                        so processed books survive app restarts
    DAILY_BUDGET_USD    optional spending cap per day (default 2)
    SHOW_COST           optional; set to true to show costs in the app (hidden by default)
    LOCAL_DATA_DIR      optional: use local data files instead of downloading
    FAKE_LLM            optional: "1" uses a fake model (tests and offline demos)
"""

import hmac
import json
import os
import threading
import uuid

import streamlit as st

from reviewmatch import WEIGHT_LABELS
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


def show_cost():
    """Costs are hidden unless the secret SHOW_COST is set to true."""
    return str(secret("SHOW_COST", "false")).strip().lower() in ("1", "true", "yes")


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
        download_cache(repo, token, os.path.join(work_dir, CACHE_FILE))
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


def add_row():
    # Called once per form submission (Enter or the Add button); then empties the box.
    text = st.session_state.get("new_char", "").strip()
    if text:
        st.session_state.rows.append(_new_row(text, 1))
    st.session_state.new_char = ""


def clear_rows():
    st.session_state.rows = []


# Edits in the sidebar are a draft. Only Save applies them to the match and keeps them in the
# page's address (?c=...), so reloading or bookmarking the page brings them back. No accounts
# and nothing stored on the server.

def saved_prefs():
    try:
        return [(str(t), int(w)) for t, w in json.loads(st.query_params.get("c", "[]"))
                if str(t).strip() and int(w) in WEIGHT_LABELS]
    except (ValueError, TypeError):
        return []


def listed_prefs():
    return [(c.text, c.weight) for c in current_characteristics()]


def applied_characteristics():
    return [Characteristic(t, w) for t, w in st.session_state.applied]


def save_rows():
    prefs = listed_prefs()
    st.session_state.applied = prefs
    if prefs:
        st.query_params["c"] = json.dumps(prefs, separators=(",", ":"), ensure_ascii=False)
    else:
        st.query_params.pop("c", None)
    st.toast("Saved. Your match now uses this list; bookmark the page to keep it.")


def remove_row(rid):
    st.session_state.rows = [r for r in st.session_state.rows if r != rid]


def current_characteristics():
    out = []
    for rid in st.session_state.rows:
        text = st.session_state.get(f"text_{rid}", "").strip()
        if text:
            out.append(Characteristic(text, int(st.session_state.get(f"weight_{rid}", 0))))
    return out


SIDEBAR_CSS = """<style>
[class*="st-key-char_"] {
    position: relative; overflow: visible;
    padding: 0.6rem 0.8rem 0.4rem !important; gap: 0.4rem !important;   /* compact boxes */
}
[class*="st-key-del_"] { position: absolute; top: -9px; right: -9px; width: auto !important; z-index: 2; }
[class*="st-key-del_"] button {
    width: 22px; height: 22px; min-height: 0; padding: 0; border: none; border-radius: 50%;
    background: rgba(0, 0, 0, 0.09); color: rgba(0, 0, 0, 0.55); line-height: 1;
}
[class*="st-key-del_"] button:hover { background: rgba(0, 0, 0, 0.18); color: rgba(0, 0, 0, 0.8); }
[class*="st-key-del_"] button p { font-size: 11px; line-height: 1; }

/* Loading bar across the top of the sidebar. It overlays the sidebar, so nothing moves.
   While a change is on its way to the server a highlight slides along it (only visible if the
   round trip is slow); once the server has applied the change, it fills and fades out. */
section[data-testid="stSidebar"]::after {
    content: ""; position: absolute; top: 0; left: 0; right: 0; height: 3px;
    z-index: 1000; pointer-events: none; opacity: 0;
    background: linear-gradient(90deg, transparent 0 30%, #7a4e2d 50%, transparent 70% 100%);
    background-size: 200% 100%;
    animation: rm-slide 1.1s linear infinite;
}
.stApp[data-test-script-state="running"] section[data-testid="stSidebar"]::after,
.stApp[data-test-script-state="rerunRequested"] section[data-testid="stSidebar"]::after { opacity: 1; }
@keyframes rm-slide { from { background-position: 100% 0; } to { background-position: 0% 0; } }

section[data-testid="stSidebar"]:has(.rm-saved-0)::before,
section[data-testid="stSidebar"]:has(.rm-saved-1)::before {
    content: ""; position: absolute; top: 0; left: 0; right: 0; height: 3px;
    z-index: 1001; pointer-events: none; background: #7a4e2d; transform-origin: left;
}
/* Two copies of the animation, alternated per change, so back-to-back changes each replay it. */
section[data-testid="stSidebar"]:has(.rm-saved-0)::before { animation: rm-fill0 0.35s ease-out both, rm-fade0 0.5s ease 0.8s both; }
section[data-testid="stSidebar"]:has(.rm-saved-1)::before { animation: rm-fill1 0.35s ease-out both, rm-fade1 0.5s ease 0.8s both; }
@keyframes rm-fill0 { from { transform: scaleX(0); } to { transform: scaleX(1); } }
@keyframes rm-fill1 { from { transform: scaleX(0); } to { transform: scaleX(1); } }
@keyframes rm-fade0 { from { opacity: 1; } to { opacity: 0; } }
@keyframes rm-fade1 { from { opacity: 1; } to { opacity: 0; } }
</style>"""


# Text boxes get a small ↵ on their right instead of Streamlit's "Press Enter to ..." line.
GLOBAL_CSS = """<style>
[data-testid="InputInstructions"] { display: none !important; }
[data-testid="stTextInput"] div:has(> input) { position: relative; }
[data-testid="stTextInput"] div:has(> input) input { padding-right: 2.1rem; }
[data-testid="stTextInput"] div:has(> input)::after {
    content: "↵"; position: absolute; right: 0.45rem; top: 50%; transform: translateY(-50%);
    width: 1.35rem; height: 1.35rem; border-radius: 50%; pointer-events: none;
    display: flex; align-items: center; justify-content: center;
    font-size: 0.85rem; line-height: 1; background: rgba(0, 0, 0, 0.07); color: rgba(0, 0, 0, 0.4);
    transition: background 0.15s, color 0.15s;
}
[data-testid="stTextInput"] div:has(> input):focus-within::after { background: #7a4e2d; color: #fff; }
/* Only on the search box: not the password box (it has a show/hide eye there), the
   characteristic boxes, or the add box (which has its own Add button). */
.st-key-password_input div:has(> input)::after,
.st-key-new_char div:has(> input)::after,
[class*="st-key-text_"] div:has(> input)::after { content: none; }
.st-key-password_input div:has(> input) input,
.st-key-new_char div:has(> input) input,
[class*="st-key-text_"] div:has(> input) input { padding-right: 0; }
</style>"""


def preferences_changed():
    """True on the run that applies (saves) a change to the reader's characteristics."""
    prefs = tuple(st.session_state.applied)
    changed = "prefs_seen" in st.session_state and st.session_state.prefs_seen != prefs
    st.session_state.prefs_seen = prefs
    if changed:
        st.session_state.prefs_n = st.session_state.get("prefs_n", 0) + 1
    return changed


def sidebar(engine):
    # Always one (zero-height) element here, so the sidebar never shifts.
    done = (f'<div class="rm-saved-{st.session_state.prefs_n % 2}"></div>'
            if preferences_changed() else '<div class="rm-idle"></div>')
    st.sidebar.html(SIDEBAR_CSS + done)
    st.sidebar.header("What matters to you")
    # The add box stays at the top; characteristics list below it in the order added.
    # One form, one submission: typing and then clicking Add used to fire both the text box's
    # change handler and the button's, adding the same characteristic twice.
    with st.sidebar.form("add_form", clear_on_submit=True, border=False):
        add = st.container(horizontal=True, vertical_alignment="bottom", gap="small")
        add.text_input("Add a characteristic", key="new_char", placeholder="e.g. witty dialogue")
        add.form_submit_button("Add", key="add_char", on_click=add_row)

    for rid in list(st.session_state.rows):
        # The ✕ is a small bubble on the box's top-right corner (see SIDEBAR_CSS).
        box = st.sidebar.container(border=True, key=f"char_{rid}")
        box.button("✕", key=f"del_{rid}", on_click=remove_row, args=(rid,),
                   help="Remove this characteristic")
        box.text_input("Characteristic", key=f"text_{rid}", label_visibility="collapsed",
                       live=True)  # Save lights up while typing, not only after leaving the box
        box.select_slider("How you feel about it", options=list(WEIGHT_LABELS),
                          format_func=WEIGHT_LABELS.get, key=f"weight_{rid}",
                          label_visibility="collapsed")

    unsaved = listed_prefs() != st.session_state.applied
    if st.session_state.rows or unsaved:
        actions = st.sidebar.container(horizontal=True, gap="small")
        if st.session_state.rows:
            actions.button("Clear all", key="clear_all", on_click=clear_rows)
        actions.button("Save" if unsaved else "Saved ✓", key="save", on_click=save_rows,
                       type="primary" if unsaved else "secondary", disabled=not unsaved,
                       help="Keep this list when you reload or bookmark the page")

    if show_cost():
        st.sidebar.caption(f"${engine.cache.spent_today():.2f} spent today")


# ------------------------------------------------------------------ search ---

def search_panel(engine):
    if "query" not in st.session_state:  # restore the last search after visiting a book
        st.session_state.query = st.session_state.get("last_query", "")
    query = st.text_input("Search for a book", key="query", placeholder="Title or author")
    st.session_state.last_query = query
    only_reviewed = st.checkbox(f"{MIN_REVIEWS_DEFAULT}+ reviews only", value=True,
                                key="only_reviewed")
    if not query.strip():
        return
    hits = engine.store.search(query, limit=8,
                               min_sampled=MIN_REVIEWS_DEFAULT if only_reviewed else 0)
    if not hits:
        st.info("No matches.")
        return
    for w in hits:
        c = st.columns([7, 3, 2])
        year = f" ({w['year']})" if w["year"] else ""
        c[0].markdown(f"**{w['title']}**{year}  \n{w['author'] or 'Unknown author'}")
        avg = f"{w['avg_rating']:.2f} ★" if w["avg_rating"] else "no ratings"
        c[1].markdown(f"{avg} · {w['ratings_count']:,} ratings")
        if c[2].button("Open", key=f"open_{w['work_id']}", width="stretch"):
            st.session_state.work_id = w["work_id"]
            st.rerun()


# -------------------------------------------------------------------- book ---

def quote_card(q):
    body = f"**{q.characteristic}** · {PRESENCE_WORDS[q.presence]} · {q.stars}★\n\n> {q.quote}"
    if q.reversal:
        who = "disliked" if q.attitude == "negative" else "liked"
        body += f"\n\n:orange-badge[↺ reviewer {who} this]"
    return body


def quote_column(col, title, items, empty=""):
    col.subheader(title)
    if not items:
        col.caption("None")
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

    if not reviews:
        st.info("No written reviews for this book.")
        return

    unread = engine.unread(reviews, chars)
    if unread:
        label = "Read the reviews for my characteristics"
        if show_cost():
            label += f" (~${engine.estimate_usd(len(reviews), len(unread)):.2f})"
        if st.button(label, type="primary",
                     help="Not read yet: " + ", ".join(c.text for c in unread)):
            bar = st.progress(0.0, text="Reading reviews ...")
            try:
                stats = engine.process(
                    reviews, chars,
                    progress=lambda d, t: bar.progress(d / t, text="Reading reviews ..."))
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
        m[1].info("Add characteristics and press Save to see your match.")
        return
    if unread:  # the match only appears once the reviews are read for every characteristic
        return
    shown_match, shown_avg = round(result.match, 2), round(result.average, 2)
    m[1].metric("Your match", f"{shown_match:.2f} ★", delta=f"{shown_match - shown_avg:+.2f}",
                help="The same ratings, with the written reviews re-read for your characteristics. "
                     "A review can't go above 5★, so a book that's already loved has little room to rise.")
    m[2].metric("Evidence for you", f"{len(result.raises)} ↑  ·  {len(result.lowers)} ↓",
                help=f"Readings that raise or lower your match, from {result.n_with_evidence} of "
                     f"{result.n_reviews} sampled reviews. On a highly rated book most reviews are "
                     "already near 5★, so good news has little room to raise the match; the balance "
                     "here shows it plainly.")

    rows = [{"Characteristic": c.text, "You": WEIGHT_LABELS[c.weight], "Has it": c.present,
             "Lacks it": c.absent, "Unclear": c.unclear, "Effect": round(c.effect, 2)}
            for c in result.characteristics]
    st.dataframe(rows, hide_index=True, width="stretch",
                 column_config={"Effect": st.column_config.NumberColumn(
                     format="%+.2f", help="How far this characteristic moved your match")})

    left, right = st.columns(2)
    quote_column(left, "Raises your match", result.raises, "")
    quote_column(right, "Lowers your match", result.lowers, "")

    with st.expander("How this is calculated"):
        st.markdown(
            "Each written review is read for what it says the book **contains**. It moves from the "
            "reviewer's stars towards your verdict in proportion to how much of what you care about "
            "it covers. A like the book lacks never counts against it; a dislike it lacks counts in its "
            "favour. The written reviews at each star level then stand in for **all** ratings at "
            "that level, star-only ones included, and each level starts from 5 imaginary reviews "
            "that agree with its stars, so no single review can swing it.")
        st.dataframe([{"Stars": f"{lv['stars']}★", "Share of all ratings": f"{lv['share']:.1%}",
                       "Written reviews sampled": lv["n_sample"],
                       "Their value for you": round(lv["mean_personal"], 2)}
                      for lv in result.levels], hide_index=True)
        st.caption("Data: UCSD Goodreads Book Graph, 2017 (Wan & McAuley 2018; Wan et al. 2019).")

    with st.expander(f"All {len(reviews)} sampled reviews"):
        personal = {x.review_id: x for x in result.reviews}
        for r in reviews:
            p = personal[r.review_id]
            tag = f" → {p.personal:.1f} for you" if p.m is not None else ""
            st.markdown(f"**{r.stars}★{tag}**  \n{r.text[:600]}{'...' if len(r.text) > 600 else ''}")
            st.divider()


# -------------------------------------------------------------------- main ---

def back_to_search():
    st.session_state.work_id = None


def main():
    st.html(GLOBAL_CSS)
    require_password()
    if "rows" not in st.session_state:
        st.session_state.applied = saved_prefs()
        st.session_state.rows = [_new_row(t, w) for t, w in st.session_state.applied]
        st.session_state.work_id = None
    try:
        engine = get_engine()
    except Exception as exc:
        st.error(f"Couldn't load the data: {exc}")
        st.stop()

    sidebar(engine)
    if st.session_state.get("work_id"):
        st.button("← Back to search", key="back", on_click=back_to_search)
    st.title("📚 Review Match")
    if engine.llm is None:
        st.warning("No OpenAI key configured.")

    if st.session_state.get("work_id"):
        book_panel(engine, st.session_state.work_id, applied_characteristics())
    else:
        search_panel(engine)


main()
