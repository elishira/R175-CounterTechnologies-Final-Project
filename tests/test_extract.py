from reviewmatch.extract import build_user_message, extract, parse_batch
from reviewmatch.llm import FakeLLM
from reviewmatch.score import Characteristic, Review
from reviewmatch.verify import quote_in_review

CHARS = [Characteristic("Violence", 2), Characteristic("Romance", -1)]
REVIEWS = [Review(f"id{i}", 1 + i % 5, t) for i, t in enumerate([
    "So much violence. I hated it.",
    "There is no romance at all, thankfully.",
    "Lovely prose, nothing else to say.",
    "Violence and romance everywhere.",
    "Fine.", "Violence!", "Romance?"])]


def test_quote_verification():
    review = "I “loved” it &amp; the <br />ending… was perfect.  Truly."
    assert quote_in_review('"loved" it & the ending', review)
    assert quote_in_review("the ending... Truly", review)
    assert quote_in_review("WAS PERFECT", review)
    assert not quote_in_review("I adored it", review)
    assert not quote_in_review("it", review)          # too short to prove anything


def test_parse_batch_fills_every_pair_and_checks_quotes():
    batch = REVIEWS[:2]
    data = {"reviews": [
        {"review_id": "R1", "findings": [
            {"characteristic_id": 1, "presence": "present", "reviewer_attitude": "negative",
             "quote": "So much violence"},
            {"characteristic_id": 1, "presence": "absent", "reviewer_attitude": "neutral",
             "quote": "duplicate ignored"},
            {"characteristic_id": 9, "presence": "present", "reviewer_attitude": "neutral",
             "quote": "out of range ignored"}]},
        {"review_id": "R2", "findings": [
            {"characteristic_id": 2, "presence": "absent", "reviewer_attitude": "positive",
             "quote": "an invented quote"}]},
        {"review_id": "R7", "findings": []}]}
    data["reviews"][1]["findings"].append(
        {"characteristic_id": 1, "presence": "not_applicable", "reviewer_attitude": "neutral",
         "quote": "no romance", "why": "backed out"})
    out = {(e.review_id, e.char_key): e for e in parse_batch(data, CHARS, batch)}
    assert len(out) == 4
    assert out[("id0", "violence")].presence == "present" and out[("id0", "violence")].quote_ok
    assert out[("id0", "romance")].presence == "not_mentioned"
    assert out[("id1", "romance")].presence == "absent" and not out[("id1", "romance")].quote_ok
    assert out[("id1", "violence")].presence == "not_mentioned"   # "not_applicable" backs out


def test_user_message_layout():
    msg = build_user_message(CHARS, REVIEWS[:2])
    assert "C1: Violence" in msg and "C2: Romance" in msg and "[R2]" in msg


def test_extract_with_fake_llm_batches_and_survives_failures():
    llm = FakeLLM(fail_batches=1)
    progress = []
    evidence, usage, failed = extract(llm, REVIEWS, CHARS, batch_size=3, workers=1,
                                      progress=lambda d, t: progress.append((d, t)))
    assert failed == 1 and llm.calls == 3 and progress[-1] == (3, 3)
    assert len(evidence) == (len(REVIEWS) - 3) * len(CHARS)
    got = {(e.review_id, e.char_key): e.presence for e in evidence}
    assert got[("id3", "violence")] == "present" and got[("id4", "violence")] == "not_mentioned"
    assert usage["input"] > 0
