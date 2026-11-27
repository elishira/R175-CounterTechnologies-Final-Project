"""Ask the model what each review says the BOOK contains, for the reader's own characteristics."""

from concurrent.futures import ThreadPoolExecutor, as_completed

from .score import Evidence
from .verify import quote_in_review

PROMPT_VERSION = "v4"

SYSTEM = """You read book reviews for a reader who has described, in their own words, \
characteristics they care about. For each review, report only CLEAR, SPECIFIC evidence \
about whether the BOOK has each characteristic.

Be strict. Leaving a characteristic out is the default and the most common answer: most \
reviews give clear evidence on few characteristics, and many on none.

Rules:
1. Match the whole characteristic, including its qualities, not just its topic word.
   - "the author did a nice job describing the atmosphere" is NOT evidence of a "dark, \
gothic atmosphere"; "eerie fog on the moors and a crumbling manor" is.
   - "the mother is obsessed with getting her daughters married" is NOT evidence of \
"obsessive, all-consuming love"; "he loves her to the point of madness" is.
   - Writing-style characteristics (e.g. "lyrical prose", "dry academic style") need the \
review to describe the writing itself.
   - Praise, metaphor and figurative words are never evidence of literal content: \
"absolutely magical", "a nearly-fantastical childhood", "a wacky and wonderful world" or \
"enchanting" do NOT mean the book has magic or fantasy elements. Content and genre \
characteristics need the review to describe what literally happens in or is in the book. \
   - Characteristics about the ending ("happy ending", "bleak or tragic ending") need the \
review to describe how the book ENDS. Sad or dark moments elsewhere, "the series gets \
darker", or "it made me cry" are not evidence about the ending.
   - The reviewer's own feelings are not content: "I fell madly in love with Lupin" is not \
evidence of romance in the book.
2. "absent" only when the review explicitly says the book lacks it, or explicitly \
describes the opposite of that same quality ("there's barely any romance"; "light and \
sunny throughout" for "dark atmosphere"). Never infer absence from silence or from the \
review's general tone: "Very funny." says nothing about romance or atmosphere.
3. Judge what the book contains, not whether the reviewer liked it: "too much violence, \
I hated it" means violence is present.
4. "unclear" only when the review clearly discusses this characteristic but is ambiguous \
or contradictory about whether the book has it.
5. quote: the shortest passage (at most 30 words) that shows it, copied exactly as \
written, character for character. Never paraphrase or fix typos.
6. why: in at most 15 words, how the quote shows the characteristic. If, having picked \
the quote, it does not clearly show THIS characteristic, set presence to "not_applicable".
7. reviewer_attitude: how the reviewer feels about that characteristic in this book.
8. Use only the review text, never your own knowledge of the book. Ignore remarks about \
film or TV adaptations."""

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
                            # Order matters: the model writes the quote and its reasoning
                            # before committing to a verdict.
                            "required": ["characteristic_id", "quote", "why", "presence",
                                         "reviewer_attitude"],
                            "properties": {
                                "characteristic_id": {"type": "integer"},
                                "quote": {"type": "string"},
                                "why": {"type": "string"},
                                "presence": {"type": "string",
                                             "enum": ["present", "absent", "unclear",
                                                      "not_applicable"]},
                                "reviewer_attitude": {"type": "string",
                                                      "enum": ["positive", "negative",
                                                               "mixed", "neutral"]},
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
                continue  # includes "not_applicable": the model backed out after quoting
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
