"""Ask the model what each review says the BOOK contains, for the reader's own characteristics."""

from concurrent.futures import ThreadPoolExecutor, as_completed

from .score import Evidence
from .verify import quote_in_review

PROMPT_VERSION = "v1"

SYSTEM = """You read book reviews for a reader who has described, in their own words, \
characteristics they care about. For each review, report what the review says about \
whether the BOOK has each characteristic.

Rules:
- Judge what the book contains, not whether the reviewer liked it. "Too much violence, \
I hated it" means violence is present. "I wish there had been more romance" means \
romance is mostly absent.
- presence: "present" if the review states or clearly implies the book has the \
characteristic; "absent" if it states or clearly implies the book lacks it; "unclear" \
if the review touches on it but is ambiguous or contradictory.
- If a review says nothing relevant to a characteristic, leave that characteristic out. \
Most reviews mention only a few characteristics, and many mention none.
- reviewer_attitude: how the reviewer feels about that characteristic in this book \
("positive", "negative", "mixed" or "neutral").
- quote: copy the shortest passage (at most 30 words) from the review that supports \
your answer, exactly as written, character for character. Never paraphrase or fix typos.
- Interpret each characteristic the way the reader most plausibly means it.
- Use only the review text, never your own knowledge of the book. Ignore remarks about \
film or TV adaptations.
- Reviews may be in any language; quote them in their original language."""

SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["reviews"],
    "properties": {
        "reviews": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["review_id", "findings"],
                "properties": {
                    "review_id": {"type": "string"},
                    "findings": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": ["characteristic_id", "presence",
                                         "reviewer_attitude", "quote"],
                            "properties": {
                                "characteristic_id": {"type": "integer"},
                                "presence": {"type": "string",
                                             "enum": ["present", "absent", "unclear"]},
                                "reviewer_attitude": {"type": "string",
                                                      "enum": ["positive", "negative",
                                                               "mixed", "neutral"]},
                                "quote": {"type": "string"},
                            },
                        },
                    },
                },
            },
        }
    },
}


def build_user_message(characteristics, batch):
    lines = ["CHARACTERISTICS"]
    lines += [f"C{i}: {c.text.strip()}" for i, c in enumerate(characteristics, 1)]
    lines += ["", "REVIEWS"]
    for i, r in enumerate(batch, 1):
        lines += [f"[R{i}]", r.text.strip(), ""]
    return "\n".join(lines)


def parse_batch(data, characteristics, batch):
    """Every (review, characteristic) pair gets an Evidence; unmentioned ones are
    'not_mentioned'. Quotes that can't be found in the review are flagged."""
    by_label = {f"R{i}": r for i, r in enumerate(batch, 1)}
    found = {}
    for item in (data or {}).get("reviews", []):
        review = by_label.get(str(item.get("review_id", "")).strip("[] "))
        if review is None:
            continue
        for f in item.get("findings", []):
            cid = f.get("characteristic_id")
            if not isinstance(cid, int) or not 1 <= cid <= len(characteristics):
                continue
            c = characteristics[cid - 1]
            if (review.review_id, c.key) in found:
                continue
            presence = f.get("presence")
            if presence not in ("present", "absent", "unclear"):
                continue
            quote = str(f.get("quote", ""))
            found[(review.review_id, c.key)] = Evidence(
                review.review_id, c.key, presence, f.get("reviewer_attitude", "neutral"),
                quote, quote_in_review(quote, review.text))
    out = []
    for r in batch:
        for c in characteristics:
            out.append(found.get((r.review_id, c.key)) or
                       Evidence(r.review_id, c.key, "not_mentioned", "none", "", True))
    return out


def extract(llm, reviews, characteristics, batch_size=5, workers=8, progress=None):
    """Returns (evidence list, usage dict, number of failed batches)."""
    seen, chars = set(), []
    for c in characteristics:
        if c.key and c.key not in seen:
            seen.add(c.key)
            chars.append(c)
    if not chars or not reviews:
        return [], {"input": 0, "output": 0}, 0

    batches = [reviews[i:i + batch_size] for i in range(0, len(reviews), batch_size)]
    evidence, usage, failed, done = [], {"input": 0, "output": 0}, 0, 0

    def run(batch):
        data, use = llm.complete_json(SYSTEM, build_user_message(chars, batch), SCHEMA,
                                      "review_evidence")
        return parse_batch(data, chars, batch), use

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(run, b) for b in batches]
        for fut in as_completed(futures):
            try:
                evs, use = fut.result()
                evidence.extend(evs)
                usage["input"] += use["input"]
                usage["output"] += use["output"]
            except Exception:  # a failed batch stays unread and can be retried later
                failed += 1
            done += 1
            if progress:
                progress(done, len(batches))
    return evidence, usage, failed
