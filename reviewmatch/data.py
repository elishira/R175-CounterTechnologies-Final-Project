"""Read-only access to the prepared store (works.sqlite + reviews.parquet)."""

import html
import os
import re
import sqlite3
import threading

import duckdb

from .score import Review

DATA_FILES = ("works.sqlite", "reviews.parquet", "meta.json")
CACHE_FILE = "evidence_cache.sqlite"
_SPOILER = re.compile(r"\((?:view|hide) spoiler\)[\[\]]?")
_WORD = re.compile(r"\w+", re.UNICODE)

WORK_COLUMNS = ("work_id", "title", "author", "year", "avg_rating", "ratings_count",
                "r1", "r2", "r3", "r4", "r5", "gr_text_reviews", "n_text_reviews",
                "n_sampled", "image_url")


# Common English function words. Real English prose is roughly 40-50% these; other
# languages and transliterations score close to zero.
_ENGLISH = frozenset("""
the and a an of to in is it i that this was for with as but on not be are you he she
they his her my me so at by have had has from or if what all its about just one were
there would when which their more no very really much can will too do did than then
been some like out who how we only up because them our also even into could should
""".split())


def looks_english(text, threshold=0.2):
    letters = [ch for ch in text if ch.isalpha()]
    if not letters or sum(ch.isascii() for ch in letters) / len(letters) < 0.9:
        return False
    words = re.findall(r"[a-z']+", text.lower())
    return bool(words) and sum(w in _ENGLISH for w in words) / len(words) >= threshold


def clean_review(text):
    return _SPOILER.sub("", html.unescape(text or "")).strip()


def find_in_repo(files, name):
    """The repo path of `name`: at the top level if there, else the shortest path ending in it."""
    if name in files:
        return name
    matches = sorted((f for f in files if f.rsplit("/", 1)[-1] == name), key=len)
    return matches[0] if matches else None


def download_data(repo_id, token, local_dir):
    """Download the store, wherever in the repo the files were uploaded, into local_dir."""
    import shutil

    from huggingface_hub import HfApi, hf_hub_download

    os.makedirs(local_dir, exist_ok=True)
    files = HfApi(token=token).list_repo_files(repo_id, repo_type="dataset")
    for name in ("works.sqlite", "reviews.parquet"):
        path = find_in_repo(files, name)
        if path is None:
            listed = ", ".join(files[:20]) or "nothing"
            raise FileNotFoundError(
                f"{name} isn't in the Hugging Face repo {repo_id}. The repo contains: {listed}. "
                "Re-run the upload cell (7) of the Colab notebook, or check HF_DATASET_REPO.")
        got = hf_hub_download(repo_id=repo_id, filename=path, repo_type="dataset", token=token,
                              local_dir=local_dir)
        target = os.path.join(local_dir, name)
        if os.path.abspath(got) != os.path.abspath(target):
            shutil.move(got, target)
    return local_dir


def download_cache(repo_id, token, dest_path):
    """Restore the shared evidence cache from the repo, if there is one, as a normal
    writable file at dest_path. Does nothing if dest_path already exists."""
    import shutil
    import tempfile

    from huggingface_hub import hf_hub_download

    if os.path.exists(dest_path):
        return dest_path
    try:
        with tempfile.TemporaryDirectory() as tmp:
            got = hf_hub_download(repo_id=repo_id, filename=CACHE_FILE, repo_type="dataset",
                                  token=token, local_dir=tmp)
            shutil.copyfile(got, dest_path)
        os.chmod(dest_path, 0o644)
        return dest_path
    except Exception:
        return None


def upload_cache(repo_id, token, path):
    from huggingface_hub import HfApi

    HfApi(token=token).upload_file(path_or_fileobj=path, path_in_repo=CACHE_FILE,
                                   repo_id=repo_id, repo_type="dataset",
                                   commit_message="Update evidence cache")


class DataStore:
    def __init__(self, data_dir):
        self.works_path = os.path.join(data_dir, "works.sqlite")
        self.reviews_path = os.path.join(data_dir, "reviews.parquet")
        for p in (self.works_path, self.reviews_path):
            if not os.path.exists(p):
                raise FileNotFoundError(p)
        self._duck = duckdb.connect()
        self._duck.execute("SET memory_limit='600MB'")
        self._duck.execute("SET threads=2")
        self._lock = threading.Lock()

    def _sqlite(self):
        return sqlite3.connect(f"file:{self.works_path}?mode=ro", uri=True)

    def search(self, query, limit=20, min_sampled=0):
        """Title/author search, most-rated first. The last word matches as a prefix."""
        terms = _WORD.findall(query.lower())
        if not terms:
            return []
        fts = " ".join(f'"{t}"' for t in terms[:-1]) + f' "{terms[-1]}"*'
        sql = (f"SELECT {', '.join('w.' + c for c in WORK_COLUMNS)} "
               "FROM works_fts f JOIN works w ON w.work_id = f.rowid "
               "WHERE works_fts MATCH ? AND w.n_sampled >= ? "
               "ORDER BY w.ratings_count DESC LIMIT ?")
        with self._sqlite() as con:
            rows = con.execute(sql, (fts.strip(), min_sampled, limit)).fetchall()
        return [dict(zip(WORK_COLUMNS, r)) for r in rows]

    def work(self, work_id):
        with self._sqlite() as con:
            row = con.execute(f"SELECT {', '.join(WORK_COLUMNS)} FROM works WHERE work_id = ?",
                              (int(work_id),)).fetchone()
        return dict(zip(WORK_COLUMNS, row)) if row else None

    def reviews(self, work_id):
        with self._lock:
            rows = self._duck.execute(
                "SELECT review_id, rating, text FROM read_parquet(?) WHERE work_id = ? "
                "ORDER BY review_id", [self.reviews_path, int(work_id)]).fetchall()
        reviews = [Review(rid, int(stars), clean_review(text)) for rid, stars, text in rows]
        return [r for r in reviews if looks_english(r.text)]

    @staticmethod
    def star_counts(work):
        return {s: int(work.get(f"r{s}") or 0) for s in (1, 2, 3, 4, 5)}
