"""End-to-end test of the data prep on a tiny synthetic copy of the UCSD file layout."""

import gzip
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "data_prep"))
import build_store  # noqa: E402

WORDS = "this is the kind of book that I " * 4  # 32 English words: passes the length and language filters


def _write(path, records):
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")


def make_raw(raw):
    os.makedirs(raw, exist_ok=True)
    # Two editions of Wuthering Heights (work 1), one edition of another book (work 2),
    # and a work with no reviews at all (work 3). Values are strings, as in the real files,
    # plus extra keys the build must ignore.
    _write(os.path.join(raw, build_store.BOOKS), [
        {"book_id": "10", "work_id": "1", "title": "Wuthering Heights (Penguin)",
         "image_url": "http://img/10.jpg", "authors": [{"author_id": "100", "role": ""}],
         "popular_shelves": [{"count": "5", "name": "classics"}], "isbn": "x"},
        {"book_id": "11", "work_id": "1", "title": "Wuthering Heights (Oxford)",
         "image_url": "http://img/11.jpg", "authors": [{"author_id": "100", "role": ""}]},
        {"book_id": "20", "work_id": "2", "title": "Jane Eyre",
         "image_url": "http://img/20.jpg", "authors": [{"author_id": "101", "role": ""}]},
        {"book_id": "30", "work_id": "3", "title": "Unreviewed Book",
         "image_url": "", "authors": []},
    ])
    _write(os.path.join(raw, build_store.WORKS), [
        {"work_id": "1", "best_book_id": "10", "original_title": "Wuthering Heights",
         "original_publication_year": "1847", "ratings_count": "100", "ratings_sum": "383",
         "text_reviews_count": "60", "rating_dist": "5:40|4:25|3:15|2:12|1:8|total:100"},
        {"work_id": "2", "best_book_id": "20", "original_title": "",
         "original_publication_year": "1847", "ratings_count": "10", "ratings_sum": "41"},
        {"work_id": "3", "best_book_id": "30", "original_title": "Unreviewed Book",
         "original_publication_year": "", "ratings_count": "0", "ratings_sum": "0"},
    ])
    _write(os.path.join(raw, build_store.AUTHORS), [
        {"author_id": "100", "name": "Emily Brontë", "average_rating": "3.9"},
        {"author_id": "101", "name": "Charlotte Brontë"},
    ])
    reviews = []
    # 60 eligible reviews of work 1 spread over both editions: the cap of 50 must apply.
    for i in range(60):
        reviews.append({"review_id": f"r1-{i}", "book_id": "10" if i % 2 else "11",
                        "rating": 1 + i % 5, "review_text": f"Review {i} " + WORDS,
                        "date_added": "Fri Aug 25 13:55:02 -0700 2017", "user_id": "u"})
    # Ineligible: no star rating, too short, missing text.
    reviews.append({"review_id": "bad-0", "book_id": "10", "rating": 0, "review_text": WORDS})
    reviews.append({"review_id": "bad-1", "book_id": "10", "rating": 5, "review_text": "Too short."})
    reviews.append({"review_id": "bad-2", "book_id": "10", "rating": 4})
    # A six-word review: excluded at min_words=20, kept at the default of 5.
    reviews.append({"review_id": "short-6", "book_id": "20", "rating": 3,
                    "review_text": "Plain heroine but a lovely ending.", "date_added": "x"})
    # Three eligible reviews of work 2.
    for i in range(3):
        reviews.append({"review_id": f"r2-{i}", "book_id": "20", "rating": 4,
                        "review_text": "Jane " + WORDS, "date_added": "x"})
    _write(os.path.join(raw, build_store.REVIEWS), reviews)


def test_build(tmp_path):
    raw, out = str(tmp_path / "raw"), str(tmp_path / "out")
    make_raw(raw)
    meta = build_store.build(raw, out, str(tmp_path / "work.duckdb"),
                             max_reviews=50, min_words=20, memory_limit="1GB")

    assert meta["counts"] == {"works": 3, "eligible_reviews": 63, "sampled_reviews": 53}

    hits = build_store.search(out, "wuthering")
    assert len(hits) == 1
    work_id, title, author, year, avg, n_ratings, n_sampled = hits[0]
    assert (work_id, title, author, year, avg, n_ratings, n_sampled) == (
        1, "Wuthering Heights", "Emily Brontë", 1847, 3.83, 100, 50)

    # The full star distribution (star-only ratings included) is kept for weighting.
    import sqlite3
    sq = sqlite3.connect(os.path.join(out, "works.sqlite"))
    assert sq.execute("SELECT r1, r2, r3, r4, r5, gr_text_reviews FROM works WHERE work_id = 1"
                      ).fetchone() == (8, 12, 15, 25, 40, 60)
    assert sq.execute("SELECT r5, gr_text_reviews FROM works WHERE work_id = 3").fetchone() == (0, 0)
    sq.close()

    # Empty original_title falls back to the best edition's title; accents are searchable.
    assert build_store.search(out, "jane eyre")[0][1] == "Jane Eyre"
    assert build_store.search(out, "bronte")[0][0] == 1

    revs = build_store.reviews_for(out, 1)
    assert len(revs) == 50
    assert all(1 <= r[1] <= 5 for r in revs)
    assert not any(r[0].startswith("bad") for r in revs)
    assert len(build_store.reviews_for(out, 3)) == 0

    # The sample is deterministic: a rebuild picks the same reviews.
    build_store.build(raw, str(tmp_path / "out2"), str(tmp_path / "work2.duckdb"),
                      memory_limit="1GB")
    assert sorted(build_store.reviews_for(str(tmp_path / "out2"), 1)) == sorted(revs)
    # With the default minimum of 5 words, the six-word review is kept.
    assert len(build_store.reviews_for(str(tmp_path / "out2"), 2)) == 4
