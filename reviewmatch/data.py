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


def clean_review(text):
    return _SPOILER.sub("", html.unescape(text or "")).strip()


def download_data(repo_id, token, local_dir):
    from huggingface_hub import hf_hub_download

    os.makedirs(local_dir, exist_ok=True)
    for name in DATA_FILES:
        hf_hub_download(repo_id=repo_id, filename=name, repo_type="dataset", token=token,
                        local_dir=local_dir)
    return local_dir


def download_cache(repo_id, token, local_dir):
    """Fetch the shared evidence cache if one has been uploaded; returns its path or None."""
    from huggingface_hub import hf_hub_download

    try:
        return hf_hub_download(repo_id=repo_id, filename=CACHE_FILE, repo_type="dataset",
                               token=token, local_dir=local_dir, force_download=True)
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
        return [Review(rid, int(stars), clean_review(text)) for rid, stars, text in rows]

    @staticmethod
    def star_counts(work):
        return {s: int(work.get(f"r{s}") or 0) for s in (1, 2, 3, 4, 5)}
