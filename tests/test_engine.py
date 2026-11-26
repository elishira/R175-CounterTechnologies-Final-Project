import os

import pytest

from data_prep import build_store
from reviewmatch.cache import EvidenceCache
from reviewmatch.data import DataStore, clean_review
from reviewmatch.engine import BudgetExceeded, Engine
from reviewmatch.llm import FakeLLM
from reviewmatch.score import Characteristic
from tests.test_build_store import make_raw


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("store")
    make_raw(str(tmp / "raw"))
    build_store.build(str(tmp / "raw"), str(tmp / "out"), str(tmp / "w.duckdb"), memory_limit="1GB")
    return DataStore(str(tmp / "out"))


def test_search_prefix_and_filters(store):
    assert store.search("wuther")[0]["title"] == "Wuthering Heights"
    assert store.search("bronte heights")[0]["work_id"] == 1
    assert store.search("unreviewed") and not store.search("unreviewed", min_sampled=1)
    assert store.search("  ") == [] and store.search('"; drop') == []


def test_work_and_reviews(store):
    work = store.work(1)
    assert work["avg_rating"] == 3.83 and DataStore.star_counts(work) == {1: 8, 2: 12, 3: 15, 4: 25, 5: 40}
    assert len(store.reviews(1)) == 50 and store.work(999) is None
    assert clean_review("A (view spoiler)[secret (hide spoiler)] &amp; B") == "A secret  & B"


def test_engine_processes_once_and_rescoring_is_free(store, tmp_path):
    llm = FakeLLM()
    cache = EvidenceCache(str(tmp_path / "c.sqlite"), "fake", "v1")
    engine = Engine(store, cache, llm, batch_size=5, workers=2)
    work, reviews = engine.load(1)
    chars = [Characteristic("Review", 2), Characteristic("Word", -1)]

    before = engine.result(work, reviews, chars)
    assert before.missing_pairs == 100 and before.match == pytest.approx(before.average)
    assert [c.text for c in engine.unread(reviews, chars)] == ["Review", "Word"]

    stats = engine.process(reviews, chars)
    assert stats["reviews"] == 50 and stats["failed_batches"] == 0 and llm.calls == 10
    after = engine.result(work, reviews, chars)
    assert after.missing_pairs == 0 and after.n_with_evidence == 50

    # A new weight is instant; the same wording in different case/spacing is reused.
    calls = llm.calls
    engine.result(work, reviews, [Characteristic("  review ", -2)])
    assert engine.process(reviews, [Characteristic("REVIEW", 1)])["reviews"] == 0
    assert llm.calls == calls
    # Neutral characteristics are never sent to the model.
    assert engine.process(reviews, chars + [Characteristic("Jane", 0)])["reviews"] == 0
    # Only a new characteristic is sent to the model.
    stats = engine.process(reviews, chars + [Characteristic("Jane", 1)])
    assert stats["characteristics"] == 1 and llm.calls == calls + 10


def test_budget_cap(store, tmp_path):
    cache = EvidenceCache(str(tmp_path / "c.sqlite"), "fake", "v1")
    cache.add_spend(1.99)
    engine = Engine(store, cache, FakeLLM(), daily_budget_usd=2.0)
    work, reviews = engine.load(1)
    with pytest.raises(BudgetExceeded):
        engine.process(reviews, [Characteristic("Review", 1)] * 1 + [Characteristic(f"x{i}", 1) for i in range(20)])


def test_no_model_configured(store, tmp_path):
    engine = Engine(store, EvidenceCache(str(tmp_path / "c.sqlite"), "fake", "v1"), llm=None)
    work, reviews = engine.load(1)
    with pytest.raises(RuntimeError):
        engine.process(reviews, [Characteristic("Review", 1)])
    assert os.path.exists(tmp_path / "c.sqlite")


def test_find_in_repo():
    from reviewmatch.data import find_in_repo
    assert find_in_repo(["works.sqlite", "out/works.sqlite"], "works.sqlite") == "works.sqlite"
    assert find_in_repo([".gitattributes", "out/works.sqlite", "a/b/works.sqlite"],
                        "works.sqlite") == "out/works.sqlite"
    assert find_in_repo(["README.md"], "works.sqlite") is None


def test_reviews_are_english_only(store, tmp_path):
    from reviewmatch.data import looks_english
    assert all(looks_english(r.text) for r in store.reviews(1))
    assert not looks_english("Nastorozhilo tol'ko otnoshenie detei k mame")
