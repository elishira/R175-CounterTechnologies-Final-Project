"""Build the review-match data store from the UCSD Goodreads Book Graph files.

Inputs (from https://mengtingwan.github.io/data/goodreads.html, academic use only):
    goodreads_books.json.gz, goodreads_book_works.json.gz,
    goodreads_book_authors.json.gz, goodreads_reviews_dedup.json.gz

Outputs (written to out_dir):
    works.sqlite    one row per work (editions grouped) + an FTS5 index on title/author.
                    Includes the work's full star distribution (r1..r5, all ratings, star-only
                    ones included) so the app can weight written reviews against silent ratings.
    reviews.parquet up to `max_reviews` sampled written reviews per work, sorted by work_id
    meta.json       build parameters and counts

Sampling: for each work, eligible written reviews (star rating 1-5, at least `min_words`
words) are ordered by a hash of their review_id and the first `max_reviews` are kept.
That is a deterministic uniform random sample, so the star mix of the sample
matches the work's real star mix in expectation.
"""

import json
import os
import sqlite3
import time

import duckdb

BOOKS = "goodreads_books.json.gz"
WORKS = "goodreads_book_works.json.gz"
AUTHORS = "goodreads_book_authors.json.gz"
REVIEWS = "goodreads_reviews_dedup.json.gz"
RAW_FILES = [BOOKS, WORKS, AUTHORS, REVIEWS]


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def _json(path, columns):
    """SQL for reading only the given keys of a newline-delimited JSON(.gz) file."""
    cols = ", ".join(f"'{k}': '{v}'" for k, v in columns.items())
    return (
        f"read_json('{path}', format='newline_delimited', ignore_errors=true, "
        f"maximum_object_size=67108864, columns={{{cols}}})"
    )


def build(raw_dir, out_dir, work_db, max_reviews=50, min_words=5, max_chars=2000,
          threads=2, memory_limit="9GB"):
    os.makedirs(out_dir, exist_ok=True)
    tmp_dir = os.path.join(os.path.dirname(os.path.abspath(work_db)), "duck_tmp")
    os.makedirs(tmp_dir, exist_ok=True)

    con = duckdb.connect(work_db)
    con.execute(f"SET threads={int(threads)}")
    con.execute(f"SET memory_limit='{memory_limit}'")
    con.execute(f"SET temp_directory='{tmp_dir}'")
    con.execute("SET preserve_insertion_order=false")

    def p(name):
        return os.path.join(raw_dir, name)

    log("1/6 Reading book editions ...")
    con.execute(f"""
        CREATE OR REPLACE TABLE books AS
        SELECT TRY_CAST(book_id AS BIGINT) AS book_id,
               TRY_CAST(work_id AS BIGINT) AS work_id,
               title, image_url,
               authors[1].author_id AS first_author_id
        FROM {_json(p(BOOKS), {'book_id': 'VARCHAR', 'work_id': 'VARCHAR', 'title': 'VARCHAR',
                               'image_url': 'VARCHAR',
                               'authors': 'STRUCT(author_id VARCHAR, role VARCHAR)[]'})}
        WHERE TRY_CAST(work_id AS BIGINT) IS NOT NULL
          AND TRY_CAST(book_id AS BIGINT) IS NOT NULL
    """)
    log(f"    {con.execute('SELECT count(*) FROM books').fetchone()[0]:,} editions")

    log("2/6 Reading works and authors ...")
    # rating_dist looks like "5:123|4:45|3:20|2:5|1:2|total:195" and covers every rating,
    # including star-only ones with no written review.
    star_cols = ",\n               ".join(
        f"COALESCE(TRY_CAST(regexp_extract(rating_dist, '(?:^|\\|){s}:(\\d+)', 1) AS BIGINT), 0) AS r{s}"
        for s in range(1, 6))
    con.execute(f"""
        CREATE OR REPLACE TABLE works_raw AS
        SELECT TRY_CAST(work_id AS BIGINT) AS work_id,
               TRY_CAST(best_book_id AS BIGINT) AS best_book_id,
               original_title,
               TRY_CAST(original_publication_year AS INTEGER) AS year,
               TRY_CAST(ratings_count AS BIGINT) AS ratings_count,
               TRY_CAST(ratings_sum AS BIGINT) AS ratings_sum,
               TRY_CAST(text_reviews_count AS BIGINT) AS gr_text_reviews,
               {star_cols}
        FROM {_json(p(WORKS), {'work_id': 'VARCHAR', 'best_book_id': 'VARCHAR',
                               'original_title': 'VARCHAR',
                               'original_publication_year': 'VARCHAR',
                               'ratings_count': 'VARCHAR', 'ratings_sum': 'VARCHAR',
                               'text_reviews_count': 'VARCHAR', 'rating_dist': 'VARCHAR'})}
        WHERE TRY_CAST(work_id AS BIGINT) IS NOT NULL
    """)
    con.execute(f"""
        CREATE OR REPLACE TABLE authors AS
        SELECT author_id, name
        FROM {_json(p(AUTHORS), {'author_id': 'VARCHAR', 'name': 'VARCHAR'})}
    """)
    log(f"    {con.execute('SELECT count(*) FROM works_raw').fetchone()[0]:,} works")

    log("3/6 Reading reviews (the slow step: ~15.7M reviews) ...")
    con.execute(f"""
        CREATE OR REPLACE TABLE rev AS
        SELECT r.review_id, b.work_id, r.rating,
               left(r.review_text, {int(max_chars)}) AS text,
               r.date_added
        FROM {_json(p(REVIEWS), {'review_id': 'VARCHAR', 'book_id': 'VARCHAR',
                                 'rating': 'INTEGER', 'review_text': 'VARCHAR',
                                 'date_added': 'VARCHAR'})} r
        JOIN books b ON b.book_id = TRY_CAST(r.book_id AS BIGINT)
        WHERE r.rating BETWEEN 1 AND 5
          AND r.review_text IS NOT NULL
          AND length(trim(r.review_text))
              - length(replace(trim(r.review_text), ' ', '')) + 1 >= {int(min_words)}
    """)
    n_eligible = con.execute("SELECT count(*) FROM rev").fetchone()[0]
    log(f"    {n_eligible:,} eligible written reviews")

    log(f"4/6 Sampling up to {max_reviews} reviews per work ...")
    con.execute("""
        CREATE OR REPLACE TABLE rev_counts AS
        SELECT work_id, count(*) AS n_text_reviews FROM rev GROUP BY work_id
    """)
    con.execute(f"""
        CREATE OR REPLACE TABLE pick AS
        SELECT review_id FROM (
            SELECT review_id,
                   row_number() OVER (PARTITION BY work_id ORDER BY hash(review_id), review_id) AS rn
            FROM rev)
        WHERE rn <= {int(max_reviews)}
    """)
    reviews_path = os.path.join(out_dir, "reviews.parquet")
    con.execute(f"""
        COPY (
            SELECT r.work_id, r.review_id, r.rating, r.text, r.date_added
            FROM rev r WHERE r.review_id IN (SELECT review_id FROM pick)
            ORDER BY r.work_id, r.review_id
        ) TO '{reviews_path}' (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 50000)
    """)
    n_sampled = con.execute(f"SELECT count(*) FROM read_parquet('{reviews_path}')").fetchone()[0]
    log(f"    {n_sampled:,} sampled reviews written")

    log("5/6 Building the works table ...")
    con.execute(f"""
        CREATE OR REPLACE TABLE works_out AS
        SELECT w.work_id,
               COALESCE(NULLIF(trim(w.original_title), ''), bb.title) AS title,
               a.name AS author,
               w.year,
               CASE WHEN w.ratings_count > 0
                    THEN round(CAST(w.ratings_sum AS DOUBLE) / w.ratings_count, 2) END AS avg_rating,
               COALESCE(w.ratings_count, 0) AS ratings_count,
               w.r1, w.r2, w.r3, w.r4, w.r5,
               COALESCE(w.gr_text_reviews, 0) AS gr_text_reviews,
               COALESCE(c.n_text_reviews, 0) AS n_text_reviews,
               LEAST(COALESCE(c.n_text_reviews, 0), {int(max_reviews)}) AS n_sampled,
               bb.image_url
        FROM works_raw w
        LEFT JOIN books bb ON bb.book_id = w.best_book_id
        LEFT JOIN authors a ON a.author_id = bb.first_author_id
        LEFT JOIN rev_counts c ON c.work_id = w.work_id
        WHERE COALESCE(NULLIF(trim(w.original_title), ''), bb.title) IS NOT NULL
    """)

    log("6/6 Writing works.sqlite with a search index ...")
    sqlite_path = os.path.join(out_dir, "works.sqlite")
    if os.path.exists(sqlite_path):
        os.remove(sqlite_path)
    sq = sqlite3.connect(sqlite_path)
    sq.execute("""
        CREATE TABLE works (
            work_id INTEGER PRIMARY KEY, title TEXT, author TEXT, year INTEGER,
            avg_rating REAL, ratings_count INTEGER,
            r1 INTEGER, r2 INTEGER, r3 INTEGER, r4 INTEGER, r5 INTEGER,
            gr_text_reviews INTEGER, n_text_reviews INTEGER,
            n_sampled INTEGER, image_url TEXT)
    """)
    cur = con.execute("""
        SELECT work_id, title, author, year, avg_rating, ratings_count,
               r1, r2, r3, r4, r5, gr_text_reviews,
               n_text_reviews, n_sampled, image_url FROM works_out
    """)
    n_works = 0
    while True:
        rows = cur.fetchmany(100_000)
        if not rows:
            break
        sq.executemany("INSERT OR IGNORE INTO works VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
        n_works += len(rows)
    sq.execute("""
        CREATE VIRTUAL TABLE works_fts USING fts5(
            title, author, content='works', content_rowid='work_id',
            tokenize='unicode61 remove_diacritics 2')
    """)
    sq.execute("INSERT INTO works_fts(works_fts) VALUES('rebuild')")
    sq.commit()
    sq.close()

    meta = {
        "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source": "UCSD Goodreads Book Graph (Wan & McAuley 2018; Wan et al. 2019)",
        "params": {"max_reviews": max_reviews, "min_words": min_words, "max_chars": max_chars},
        "counts": {"works": n_works, "eligible_reviews": n_eligible, "sampled_reviews": n_sampled},
    }
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    con.close()

    for name in ("works.sqlite", "reviews.parquet", "meta.json"):
        size = os.path.getsize(os.path.join(out_dir, name)) / 1e6
        log(f"    {name}: {size:,.1f} MB")
    log("Done.")
    return meta


def search(out_dir, query, limit=5):
    """Full-text search over works, most-rated first (what the app will do)."""
    sq = sqlite3.connect(os.path.join(out_dir, "works.sqlite"))
    terms = " ".join(f'"{t}"' for t in query.replace('"', " ").split())
    rows = sq.execute("""
        SELECT w.work_id, w.title, w.author, w.year, w.avg_rating, w.ratings_count, w.n_sampled
        FROM works_fts f JOIN works w ON w.work_id = f.rowid
        WHERE works_fts MATCH ?
        ORDER BY w.ratings_count DESC LIMIT ?
    """, (terms, limit)).fetchall()
    sq.close()
    return rows


def reviews_for(out_dir, work_id):
    """The sampled reviews for one work (what the app will do)."""
    path = os.path.join(out_dir, "reviews.parquet")
    return duckdb.execute(
        f"SELECT review_id, rating, text FROM read_parquet('{path}') WHERE work_id = ?",
        [work_id]).fetchall()
