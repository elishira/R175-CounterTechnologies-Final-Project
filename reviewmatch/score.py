"""Turn review evidence into a personal match.

Per review (re-reading it for this reader)
    For each of the reader's characteristics the review gives evidence on,
    e = +1 if the review says the book has it, -1 if it says the book lacks it.
    p is the reader's weight (-2 Strongly dislike ... +2 Strongly like).
    Absence only counts for dislikes ("no romance at all" helps a reader who dislikes
    romance); a liked characteristic the book lacks is ignored.

        m = sum(p * e) / sum(|p|)          (Milestone 3 formula, between -1 and +1)
        full = 3 + 2 * m                   (the same thing on the 1-5 star scale)

    "coverage" blend (default): the review moves from its own star rating towards
    `full` in proportion to how much of the reader's stated priorities it speaks to:

        coverage = sum(|p| over characteristics with evidence) / sum(|p| over all)
        personal = stars + coverage * (full - stars)

    A review that says nothing about the reader's characteristics keeps its stars.
    "full" blend: personal = full whenever there is evidence (Milestone 3 behaviour).

Per book (written reviewers speak for silent raters)
    Written reviews are a small, harsher-than-average slice of all ratings, so each
    star level s is weighted by its share of ALL ratings (star-only ones included):

        match = sum_s  share_s * (sum(personal at s) + PRIOR * s) / (n_s + PRIOR)

    Each level starts with PRIOR imaginary reviews that agree with its star rating
    (shrinkage), so a single, possibly misread, review in a thin level can't dominate.
    A level with no sampled written review keeps its own value s. With no
    characteristics set, the match equals the Goodreads average exactly.
"""

from dataclasses import dataclass, field

PRESENCE_SIGN = {"present": 1, "absent": -1}
STARS = (1, 2, 3, 4, 5)


def normalize_characteristic(text):
    return " ".join(str(text).lower().split())


@dataclass(frozen=True)
class Characteristic:
    text: str
    weight: int  # -2 .. +2

    @property
    def key(self):
        return normalize_characteristic(self.text)


@dataclass(frozen=True)
class Review:
    review_id: str
    stars: int
    text: str


@dataclass(frozen=True)
class Evidence:
    review_id: str
    char_key: str
    presence: str   # present | absent | unclear | not_mentioned
    attitude: str   # positive | negative | mixed | neutral | none
    quote: str
    quote_ok: bool

    @property
    def sign(self):
        return PRESENCE_SIGN.get(self.presence, 0) if self.quote_ok else 0


@dataclass
class QuoteItem:
    review_id: str
    stars: int
    characteristic: str
    weight: int
    presence: str
    attitude: str
    quote: str
    effect: int          # +1 raises the reader's match, -1 lowers it
    reversal: bool       # the reviewer's feeling about it is the opposite of its effect for this reader


@dataclass
class ReviewScore:
    review_id: str
    stars: int
    m: float | None
    coverage: float
    personal: float


@dataclass
class CharSummary:
    text: str
    weight: int
    present: int = 0
    absent: int = 0
    unclear: int = 0
    not_mentioned: int = 0
    failed_quotes: int = 0
    unread: int = 0
    effect: float = 0.0   # match with this characteristic minus match without it


@dataclass
class MatchResult:
    match: float
    average: float
    n_ratings: int
    n_reviews: int
    n_with_evidence: int
    written_only_match: float | None
    levels: list = field(default_factory=list)       # per star level: share, sample size, mean personal
    reviews: list = field(default_factory=list)      # ReviewScore
    raises: list = field(default_factory=list)       # QuoteItem
    lowers: list = field(default_factory=list)       # QuoteItem
    characteristics: list = field(default_factory=list)  # CharSummary
    missing_pairs: int = 0


def _active(characteristics):
    seen, out = set(), []
    for c in characteristics:
        if c.weight and c.key and c.key not in seen:
            seen.add(c.key)
            out.append(c)
    return out


def _review_scores(reviews, evidence, active, blend):
    total_w = sum(abs(c.weight) for c in active)
    scores, items, missing = [], [], 0
    for r in reviews:
        num = den = 0
        for c in active:
            ev = evidence.get((r.review_id, c.key))
            if ev is None:
                missing += 1
                continue
            e = ev.sign
            if not e or (e < 0 and c.weight > 0):
                # No evidence, or a liked characteristic the book lacks: liking dark books
                # says nothing against light ones, so a missing like changes nothing.
                continue
            num += c.weight * e
            den += abs(c.weight)
            effect = 1 if c.weight * e > 0 else -1
            items.append(QuoteItem(
                r.review_id, r.stars, c.text, c.weight, ev.presence, ev.attitude, ev.quote, effect,
                reversal=(effect > 0 and ev.attitude == "negative")
                or (effect < 0 and ev.attitude == "positive")))
        if den:
            m = num / den
            coverage = den / total_w
            full = 3 + 2 * m
            personal = full if blend == "full" else r.stars + coverage * (full - r.stars)
        else:
            m, coverage, personal = None, 0.0, float(r.stars)
        scores.append(ReviewScore(r.review_id, r.stars, m, coverage, personal))
    return scores, items, missing


PRIOR = 5  # imaginary reviews per star level that agree with the star rating


def _book_match(scores, star_counts, prior=PRIOR):
    total = sum(star_counts.get(s, 0) for s in STARS) if star_counts else 0
    levels = []
    if total:
        match = average = 0.0
        for s in STARS:
            share = star_counts.get(s, 0) / total
            sample = [x.personal for x in scores if x.stars == s]
            # Shrinkage: `prior` imaginary reviews at exactly s stars, so one (possibly
            # misread) review in a thin level moves that level by at most 1/(n + prior).
            mean = (sum(sample) + prior * s) / (len(sample) + prior) if sample or prior else float(s)
            match += share * mean
            average += share * s
            levels.append({"stars": s, "share": share, "n_sample": len(sample), "mean_personal": mean})
    else:  # no rating counts available: fall back to the plain sample
        match = sum(x.personal for x in scores) / len(scores) if scores else 0.0
        average = sum(x.stars for x in scores) / len(scores) if scores else 0.0
    return match, average, levels, total


def score(reviews, evidence, characteristics, star_counts=None, blend="coverage", prior=PRIOR):
    """reviews: list[Review]; evidence: {(review_id, char_key): Evidence};
    characteristics: list[Characteristic]; star_counts: {1: n1, ..., 5: n5} for ALL ratings."""
    active = _active(characteristics)
    scores, items, missing = _review_scores(reviews, evidence, active, blend)
    match, average, levels, total = _book_match(scores, star_counts, prior)

    with_evidence = [x for x in scores if x.m is not None]
    written_only = (sum(3 + 2 * x.m for x in with_evidence) / len(with_evidence)
                    if with_evidence else None)

    summaries = []
    for c in active:
        cs = CharSummary(c.text, c.weight)
        for r in reviews:
            ev = evidence.get((r.review_id, c.key))
            if ev is None:
                cs.unread += 1
            elif ev.presence in ("present", "absent") and not ev.quote_ok:
                cs.failed_quotes += 1
            elif ev.presence == "present":
                cs.present += 1
            elif ev.presence == "absent":
                cs.absent += 1
            elif ev.presence == "unclear":
                cs.unclear += 1
            else:
                cs.not_mentioned += 1
        # Effect = how far this characteristic's evidence moved the match: score again as if
        # no review had mentioned it, keeping the reader's priorities (and coverage) unchanged.
        without_ev = {k: v for k, v in evidence.items() if k[1] != c.key}
        without, _, _ = _review_scores(reviews, without_ev, active, blend)
        cs.effect = match - _book_match(without, star_counts, prior)[0]
        summaries.append(cs)

    def order(q):
        return (-abs(q.weight), not q.reversal, q.stars if q.effect > 0 else -q.stars)

    return MatchResult(
        match=match, average=average, n_ratings=total, n_reviews=len(reviews),
        n_with_evidence=len(with_evidence), written_only_match=written_only, levels=levels,
        reviews=scores,
        raises=sorted([q for q in items if q.effect > 0], key=order),
        lowers=sorted([q for q in items if q.effect < 0], key=order),
        characteristics=summaries, missing_pairs=missing)
