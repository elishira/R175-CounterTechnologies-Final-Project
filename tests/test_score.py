import pytest

from reviewmatch.score import Characteristic, Evidence, Review, score

VIOLENCE = Characteristic("Violence", 2)
ROMANCE = Characteristic("Romance", -1)
REVIEWS = [Review("A", 2, "..."), Review("B", 5, "..."), Review("C", 3, "...")]
STARS = {1: 0, 2: 10, 3: 10, 4: 0, 5: 80}   # all ratings, star-only included


def ev(rid, char, presence, attitude="neutral", ok=True):
    return Evidence(rid, char.key, presence, attitude, "q", ok)


EVIDENCE = {
    ("A", VIOLENCE.key): ev("A", VIOLENCE, "present", "negative"),   # 2-star reviewer hated it
    ("A", ROMANCE.key): ev("A", ROMANCE, "not_mentioned"),
    ("B", VIOLENCE.key): ev("B", VIOLENCE, "not_mentioned"),
    ("B", ROMANCE.key): ev("B", ROMANCE, "present", "positive"),     # 5-star reviewer loved it
    ("C", VIOLENCE.key): ev("C", VIOLENCE, "unclear"),
    ("C", ROMANCE.key): ev("C", ROMANCE, "not_mentioned"),
}


def test_no_characteristics_gives_the_goodreads_average():
    r = score(REVIEWS, {}, [], STARS)
    assert r.match == pytest.approx(4.5)
    assert r.average == pytest.approx(4.5)
    assert r.n_ratings == 100


def test_hand_worked_example_coverage_blend():
    r = score(REVIEWS, EVIDENCE, [VIOLENCE, ROMANCE], STARS, prior=0)
    by_id = {x.review_id: x for x in r.reviews}
    # A: m = 2*1/2 = 1, coverage = 2/3, full = 5 -> 2 + 2/3 * (5 - 2) = 4
    assert by_id["A"].personal == pytest.approx(4.0)
    # B: m = -1*1/1 = -1, coverage = 1/3, full = 1 -> 5 + 1/3 * (1 - 5) = 3.667
    assert by_id["B"].personal == pytest.approx(5 - 4 / 3)
    # C: only 'unclear' -> keeps its 3 stars
    assert by_id["C"].personal == 3 and by_id["C"].m is None
    # Book: 10% of all ratings are 2*, 10% are 3*, 80% are 5*
    assert r.match == pytest.approx(0.1 * 4 + 0.1 * 3 + 0.8 * (5 - 4 / 3))
    assert r.average == pytest.approx(4.5)
    assert r.written_only_match == pytest.approx((5 + 1) / 2)
    assert r.n_with_evidence == 2 and r.missing_pairs == 0


def test_full_blend_is_milestone_3_behaviour():
    r = score(REVIEWS, EVIDENCE, [VIOLENCE, ROMANCE], STARS, blend="full", prior=0)
    assert r.match == pytest.approx(0.1 * 5 + 0.1 * 3 + 0.8 * 1)


def test_quotes_split_into_raises_and_lowers_with_reversals():
    r = score(REVIEWS, EVIDENCE, [VIOLENCE, ROMANCE], STARS)
    assert [(q.review_id, q.characteristic, q.reversal) for q in r.raises] == [("A", "Violence", True)]
    assert [(q.review_id, q.characteristic, q.reversal) for q in r.lowers] == [("B", "Romance", True)]


def test_changing_a_weight_needs_no_new_evidence():
    liked = score(REVIEWS, EVIDENCE, [VIOLENCE, ROMANCE], STARS).match
    flipped = score(REVIEWS, EVIDENCE, [Characteristic("Violence", -2), ROMANCE], STARS)
    assert flipped.match < liked
    assert flipped.missing_pairs == 0
    assert [q.review_id for q in flipped.lowers] == ["A", "B"]


def test_characteristic_summaries_and_effects():
    r = score(REVIEWS, EVIDENCE, [VIOLENCE, ROMANCE], STARS, prior=0)
    v, ro = r.characteristics
    assert (v.present, v.absent, v.unclear, v.not_mentioned) == (1, 0, 1, 1)
    # Without the violence evidence A keeps its 2 stars: match drops by 0.1 * (4 - 2)
    assert v.effect == pytest.approx(0.2)
    # Without the romance evidence B keeps its 5 stars: match rises by 0.8 * 4/3
    assert ro.effect == pytest.approx(-0.8 * 4 / 3)


def test_failed_quotes_count_as_no_evidence():
    bad = dict(EVIDENCE)
    bad[("A", VIOLENCE.key)] = ev("A", VIOLENCE, "present", "negative", ok=False)
    r = score(REVIEWS, bad, [VIOLENCE, ROMANCE], STARS)
    assert {x.review_id: x.personal for x in r.reviews}["A"] == 2
    assert r.characteristics[0].failed_quotes == 1


def test_missing_evidence_and_neutral_weights():
    r = score(REVIEWS, {}, [VIOLENCE, Characteristic("Pacing", 0)], STARS)
    assert r.missing_pairs == 3          # only Violence is active; Neutral is ignored
    assert r.match == pytest.approx(r.average)


def test_without_star_counts_falls_back_to_the_sample():
    r = score(REVIEWS, {}, [], None)
    assert r.match == pytest.approx((2 + 5 + 3) / 3)


def test_absence_counts_only_for_dislikes():
    """A missing like changes nothing; a missing dislike is good news."""
    reviews = [Review("A", 3, "...")]
    liked, disliked = Characteristic("Dark atmosphere", 2), Characteristic("Romance", -2)
    ev_abs = {("A", liked.key): Evidence("A", liked.key, "absent", "positive", "q", True),
              ("A", disliked.key): Evidence("A", disliked.key, "absent", "positive", "q", True)}
    r = score(reviews, ev_abs, [liked, disliked], {3: 1})
    # Only the dislike counts: m = (-2 * -1) / 2 = 1 -> full 5; coverage 2/4 -> 3 + 0.5 * 2 = 4
    assert r.reviews[0].personal == pytest.approx(4.0)
    assert [q.characteristic for q in r.raises] == ["Romance"] and r.lowers == []
    # A liked characteristic that is absent on its own leaves the review at its stars.
    only_liked = score(reviews, ev_abs, [liked], {3: 1})
    assert only_liked.reviews[0].personal == 3 and only_liked.n_with_evidence == 0
    assert only_liked.characteristics[0].absent == 1   # still reported, just not scored


def test_shrinkage_limits_a_single_review():
    """One review in a thin star level moves that level by at most 1/(1 + PRIOR)."""
    plain = score(REVIEWS, EVIDENCE, [VIOLENCE, ROMANCE], STARS, prior=0)
    shrunk = score(REVIEWS, EVIDENCE, [VIOLENCE, ROMANCE], STARS)   # default prior = 5
    # Level 2 has one review moved from 2 to 4: plain mean 4, shrunk (4 + 5*2)/6 = 2.33
    lv2 = [lv for lv in shrunk.levels if lv["stars"] == 2][0]
    assert lv2["mean_personal"] == pytest.approx((4 + 5 * 2) / 6)
    assert abs(shrunk.match - shrunk.average) < abs(plain.match - plain.average)
    # Still exactly the average when there is no evidence.
    assert score(REVIEWS, {}, [VIOLENCE], STARS).match == pytest.approx(4.5)
