"""Generate prepare_data.ipynb (the Colab notebook) from build_store.py.

Run: python data_prep/make_notebook.py
Keeps the notebook's build code identical to the tested module.
"""

import os

import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

with open(os.path.join(HERE, "build_store.py"), encoding="utf-8") as f:
    build_src = f.read()

cells = [
    md("""# Review Match: data prep (run once in Colab)

This notebook downloads the UCSD Goodreads Book Graph, groups editions into works,
samples up to 50 written reviews per work, and uploads two files to your **private**
Hugging Face dataset repo:

- `works.sqlite`: every work (about 1.5M) with title, author, year, Goodreads average,
  the full star distribution (every rating, including star-only ones) and a search index
- `reviews.parquet`: the sampled written reviews, sorted by work

**Time:** roughly 45–90 minutes, mostly waiting. Keep this tab open while it runs.

**Before you start**

1. In the left sidebar, click the **key icon (Secrets)** → **Add new secret**. Name it exactly
   `HF_TOKEN_WRITE`, paste your Hugging Face *write* token as the value, and switch on
   **Notebook access**.
2. In the first code cell below, replace `YOUR_HF_USERNAME` with your Hugging Face username.
3. Then **Runtime → Run all**.

*Data: Wan & McAuley (RecSys 2018); Wan et al. (ACL 2019). Academic use only; do not redistribute.
The Hugging Face repo must stay private.*"""),
    code("""# 1. Settings
HF_DATASET_REPO = "YOUR_HF_USERNAME/review-match-data"   # <- change this

MAX_REVIEWS_PER_BOOK = 50   # reviews kept per work
MIN_WORDS = 5               # shorter written reviews count as star-only
MAX_CHARS = 2000            # longer reviews are trimmed

BASE_URL = "https://datarepo.eng.ucsd.edu/mcauley_group/gdrive/goodreads/"
RAW_DIR, OUT_DIR, WORK_DB = "/content/raw", "/content/out", "/content/work.duckdb"

assert "YOUR_HF_USERNAME" not in HF_DATASET_REPO, "Set HF_DATASET_REPO to your Hugging Face username first"
print("Settings OK")"""),
    code("""# 2. Install libraries and check the machine
!pip -q install duckdb huggingface_hub
!df -h /content | tail -1
!free -g | head -2"""),
    code("""# 3. Download the UCSD files (about 7.5 GB; skips files already downloaded)
import os, subprocess
os.makedirs(RAW_DIR, exist_ok=True)
FILES = ["goodreads_book_works.json.gz", "goodreads_book_authors.json.gz",
         "goodreads_books.json.gz", "goodreads_reviews_dedup.json.gz"]
for name in FILES:
    path = os.path.join(RAW_DIR, name)
    print(f"Downloading {name} ...", flush=True)
    result = subprocess.run(["wget", "-c", "-q", "--show-progress", "--progress=dot:giga",
                             "-O", path, BASE_URL + name])
    if result.returncode != 0 or os.path.getsize(path) < 1000:
        raise RuntimeError(
            f"Download of {name} failed. Open https://mengtingwan.github.io/data/goodreads.html, "
            "right-click the file's link, choose 'Copy link address', and set BASE_URL in cell 1 "
            "to everything before the file name.")
    print(f"  {os.path.getsize(path) / 1e9:.2f} GB")"""),
    code("%%writefile /content/build_store.py\n" + build_src),
    code("""# 5. Build the store (the reviews step is the slow one)
import sys, importlib
sys.path.insert(0, "/content")
import build_store; importlib.reload(build_store)
meta = build_store.build(RAW_DIR, OUT_DIR, WORK_DB,
                         max_reviews=MAX_REVIEWS_PER_BOOK, min_words=MIN_WORDS,
                         max_chars=MAX_CHARS, threads=os.cpu_count(), memory_limit="9GB")
meta"""),
    code("""# 6. Sanity checks: these should look sensible before uploading
from collections import Counter
for q in ["wuthering heights", "pride and prejudice", "twilight"]:
    print(f"\\nSearch: {q!r}")
    for work_id, title, author, year, avg, n_ratings, n_sampled in build_store.search(OUT_DIR, q, 3):
        print(f"  {work_id:>10}  {title[:45]:45}  {str(author)[:20]:20}  {year}  avg {avg}  "
              f"{n_ratings:,} ratings  {n_sampled} reviews sampled")

import sqlite3
sq = sqlite3.connect(f"{OUT_DIR}/works.sqlite")
print("\\nWorks by number of usable reviews:")
for label, cond in [("0", "n_sampled = 0"), ("1-4", "n_sampled BETWEEN 1 AND 4"),
                    ("5-19", "n_sampled BETWEEN 5 AND 19"), ("20+", "n_sampled >= 20")]:
    n = sq.execute(f"SELECT count(*) FROM works WHERE {cond}").fetchone()[0]
    print(f"  {label:>5} reviews: {n:,} works")
sq.close()

work_id = build_store.search(OUT_DIR, "wuthering heights", 1)[0][0]
sq = sqlite3.connect(f"{OUT_DIR}/works.sqlite")
r1, r2, r3, r4, r5, n_ratings, gr_text = sq.execute(
    "SELECT r1, r2, r3, r4, r5, ratings_count, gr_text_reviews FROM works WHERE work_id = ?",
    (work_id,)).fetchone()
sq.close()
print(f"\\nWuthering Heights, all ratings: 1*={r1:,} 2*={r2:,} 3*={r3:,} 4*={r4:,} 5*={r5:,} "
      f"(total {n_ratings:,}; {gr_text:,} with written reviews on Goodreads)")
revs = build_store.reviews_for(OUT_DIR, work_id)
print(f"\\nWuthering Heights: {len(revs)} sampled reviews; stars:",
      dict(sorted(Counter(r[1] for r in revs).items())))
for review_id, stars, text in revs[:2]:
    print(f"\\n[{stars} stars] {text[:300]}...")"""),
    code("""# 7. Upload to your private Hugging Face dataset repo
from google.colab import userdata
from huggingface_hub import HfApi
api = HfApi(token=userdata.get("HF_TOKEN_WRITE"))
api.create_repo(HF_DATASET_REPO, repo_type="dataset", private=True, exist_ok=True)
info = api.repo_info(HF_DATASET_REPO, repo_type="dataset")
assert info.private, "The dataset repo must be private (licence: no redistribution)"
api.upload_folder(folder_path=OUT_DIR, repo_id=HF_DATASET_REPO, repo_type="dataset",
                  commit_message=f"Data store built {meta['built_at']}")
print(f"Uploaded. Check: https://huggingface.co/datasets/{HF_DATASET_REPO}/tree/main")"""),
    md("""**Done.** Send Claude the output of cells 5 and 6 (the counts, file sizes and sanity checks).
You can close Colab after the upload finishes; the files live on Hugging Face now."""),
]

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["colab"] = {"name": "prepare_data.ipynb", "provenance": []}
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3"}
out = os.path.join(HERE, "prepare_data.ipynb")
nbf.write(nb, out)
print("Wrote", out)
