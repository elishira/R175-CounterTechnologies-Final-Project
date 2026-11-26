"""The language model behind evidence extraction, plus a fake one for tests."""

import json

# US dollars per million tokens (OpenAI list prices, Nov 2026).
PRICES = {
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1-nano": (0.10, 0.40),
    "gpt-4.1": (2.00, 8.00),
}


def cost_usd(model, input_tokens, output_tokens):
    price_in, price_out = PRICES.get(model, PRICES["gpt-4.1-mini"])
    return (input_tokens * price_in + output_tokens * price_out) / 1e6


class OpenAIChat:
    def __init__(self, api_key, model="gpt-4.1-mini", timeout=90):
        from openai import OpenAI

        self.client = OpenAI(api_key=api_key, max_retries=3, timeout=timeout)
        self.model = model

    def complete_json(self, system, user, schema, name):
        resp = self.client.chat.completions.create(
            model=self.model,
            temperature=0,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            response_format={"type": "json_schema",
                             "json_schema": {"name": name, "strict": True, "schema": schema}},
        )
        usage = {"input": resp.usage.prompt_tokens, "output": resp.usage.completion_tokens}
        return json.loads(resp.choices[0].message.content), usage


class FakeLLM:
    """Deterministic stand-in: a characteristic counts as present when its first word
    appears in the review, absent when the review says 'no <first word>'."""

    model = "fake"

    def __init__(self, fail_batches=0):
        self.calls = 0
        self.fail_batches = fail_batches

    def complete_json(self, system, user, schema, name):
        self.calls += 1
        if self.calls <= self.fail_batches:
            raise RuntimeError("simulated API failure")
        chars, reviews, current = {}, {}, None
        section = None
        for line in user.splitlines():
            if line.startswith("CHARACTERISTICS"):
                section = "c"
            elif line.startswith("REVIEWS"):
                section = "r"
            elif section == "c" and line.startswith("C") and ":" in line:
                cid, text = line.split(":", 1)
                chars[int(cid[1:])] = text.strip().lower()
            elif section == "r" and line.startswith("[R") and line.endswith("]"):
                current = line[1:-1]
                reviews[current] = ""
            elif section == "r" and current:
                reviews[current] += line + "\n"
        out = []
        for rid, text in reviews.items():
            low = text.lower()
            findings = []
            for cid, ctext in chars.items():
                word = ctext.split()[0]
                if f"no {word}" in low:
                    i = low.index(f"no {word}")
                    findings.append({"characteristic_id": cid, "presence": "absent",
                                     "reviewer_attitude": "negative",
                                     "quote": text[i:i + len(f"no {word}")]})
                elif word in low:
                    i = low.index(word)
                    attitude = "negative" if "hated" in low else "positive"
                    findings.append({"characteristic_id": cid, "presence": "present",
                                     "reviewer_attitude": attitude,
                                     "quote": text[i:i + len(word)]})
            out.append({"review_id": rid, "findings": findings})
        n_in = len(system + user) // 4
        return {"reviews": out}, {"input": n_in, "output": 30 * len(out)}
