# Review Match

*Revolutionizing the review: a critique of media reviews.* R175 CounterTechnologies final project.

A Goodreads star average treats every review as a verdict that transfers between readers. It is
really testimony from one position: a description of the book plus one person's valuation of it.
Review Match keeps the description and swaps in **your** valuation. You describe what you look for,
or avoid, in your own words; a language model reads a sample of real reviews for what they say the
book contains; and the app shows the Goodreads average beside your personal match, with the quotes
that raise and lower it.

## How it works

1. **Data** (`data_prep/`, run once in Colab): the UCSD Goodreads Book Graph (2017) is reduced to
   every work (editions grouped, about 1.5M) with its full star distribution, plus a random sample of
   up to 50 written reviews per work. Stored privately on Hugging Face.
2. **Reading** (`reviewmatch/extract.py`): gpt-4.1-mini reads batches of reviews against the reader's
   characteristics and reports, for each one, whether the review says the book has it, lacks it, or
   is unclear, the reviewer's attitude, and a supporting quote. Every quote is checked against the
   review text (`verify.py`) and discarded if it isn't there.
3. **Caching** (`cache.py`): readings are stored per review and exact wording, so changing how much
   you like something re-scores instantly; only new wording calls the model.
4. **Scoring** (`score.py`): each written review moves from the reviewer's stars towards the reader's
   verdict in proportion to how much of the reader's priorities it covers. Only a few percent of
   ratings come with written reviews, and written reviewers are harsher than raters overall, so the
   written reviews at each star level stand in for *all* ratings at that level, star-only ones
   included. With no characteristics set, the match equals the Goodreads average exactly.

## Run it

```bash
pip install -r requirements-dev.txt
cp .streamlit/secrets.toml.example .streamlit/secrets.toml   # fill in your values
streamlit run app.py
python -m pytest            # tests use a fake model and a tiny synthetic dataset
```

To try the app offline without any keys, set `LOCAL_DATA_DIR` to a folder built by
`data_prep/build_store.py` and `FAKE_LLM = "1"`.

## Data and licence

Data: Mengting Wan and Julian McAuley, "Item Recommendation on Monotonic Behavior Chains", RecSys 2018;
Mengting Wan, Rishabh Misra, Ndapa Nakashole and Julian McAuley, "Fine-Grained Spoiler Detection from
Large-Scale Review Corpora", ACL 2019. The dataset is for academic use only and may not be
redistributed, so **no data or review text is stored in this repository**, and the live app is
password-protected. A live demo is available on request.
