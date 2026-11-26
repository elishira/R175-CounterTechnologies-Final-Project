"""Ties the store, the cache, the model and the scoring together."""

from .extract import PROMPT_VERSION, extract
from .llm import cost_usd
from .score import score

# Rough per-review cost with gpt-4.1-mini, used only for the estimate shown before
# processing: ~450 prompt tokens shared by a batch of 5, ~250 tokens of review text,
# ~40 output tokens per characteristic mentioned.
_EST_IN_PER_REVIEW, _EST_OUT_PER_CHAR = 340, 12


class BudgetExceeded(Exception):
    pass


class Engine:
    def __init__(self, store, cache, llm=None, daily_budget_usd=None, batch_size=5, workers=8):
        self.store, self.cache, self.llm = store, cache, llm
        self.daily_budget_usd = daily_budget_usd
        self.batch_size, self.workers = batch_size, workers

    @property
    def model(self):
        return self.cache.model

    @staticmethod
    def active(characteristics):
        """Characteristics that affect the score: worded, not Neutral, first of each wording."""
        seen, out = set(), []
        for c in characteristics:
            if c.weight and c.key and c.key not in seen:
                seen.add(c.key)
                out.append(c)
        return out

    def load(self, work_id):
        work = self.store.work(work_id)
        reviews = self.store.reviews(work_id) if work else []
        return work, reviews

    def unread(self, reviews, characteristics):
        """Scoring characteristics (not Neutral) not yet read for every review."""
        chars = self.active(characteristics)
        have = self.cache.get([r.review_id for r in reviews], [c.key for c in chars])
        return [c for c in chars if any((r.review_id, c.key) not in have for r in reviews)]

    def estimate_usd(self, n_reviews, n_chars):
        return cost_usd(self.model, n_reviews * _EST_IN_PER_REVIEW,
                        n_reviews * n_chars * _EST_OUT_PER_CHAR)

    def result(self, work, reviews, characteristics, blend="coverage"):
        chars = self.active(characteristics)
        evidence = self.cache.get([r.review_id for r in reviews], [c.key for c in chars])
        return score(reviews, evidence, chars, self.store.star_counts(work), blend=blend)

    def process(self, reviews, characteristics, progress=None):
        """Read the reviews for characteristics not yet in the cache. Returns stats."""
        if self.llm is None:
            raise RuntimeError("No language model configured (missing OPENAI_API_KEY).")
        need = self.unread(reviews, characteristics)
        if not need:
            return {"reviews": 0, "characteristics": 0, "usd": 0.0, "failed_batches": 0}
        have = self.cache.get([r.review_id for r in reviews], [c.key for c in need])
        todo = [r for r in reviews if any((r.review_id, c.key) not in have for c in need)]
        if self.daily_budget_usd is not None:
            projected = self.cache.spent_today() + self.estimate_usd(len(todo), len(need))
            if projected > self.daily_budget_usd:
                raise BudgetExceeded(
                    f"Today's spending cap of ${self.daily_budget_usd:.2f} would be exceeded "
                    f"(spent ${self.cache.spent_today():.2f} so far).")
        evidence, usage, failed = extract(self.llm, todo, need, batch_size=self.batch_size,
                                          workers=self.workers, progress=progress)
        self.cache.put(evidence)
        usd = cost_usd(self.model, usage["input"], usage["output"])
        self.cache.add_spend(usd)
        return {"reviews": len(todo), "characteristics": len(need), "usd": usd,
                "failed_batches": failed, "tokens": usage}


__all__ = ["Engine", "BudgetExceeded", "PROMPT_VERSION"]
