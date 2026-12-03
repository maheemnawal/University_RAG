# NTU Knowledge Assistant

A RAG question-answering system for National Textile University (university administration and student services).
Answers come only from the indexed documents, with citations. If the evidence is weak, the system says it doesn't know.

Roles: **student** (public documents), **faculty** (public + faculty), **admin** (everything).

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # then add your Azure endpoint and key
```

Documents go in `data/raw/`, with one row per file in `data/metadata.csv`
(`filename, source_url, category, format, version, effective_date, access_level, synthetic, scraped_on`; optional `doc_family`).

Build the index:

```bash
python scripts/make_synthetic_docs.py   # restricted, conflicting-version, injection test files
python -m app.ingest                    # re-running skips unchanged files
```

## Run

```bash
uvicorn app.api:app --reload            # API docs: http://localhost:8000/docs
streamlit run streamlit_app.py          # in a second terminal
```

The `X-API-Key` header selects the role (keys are set in `API_KEYS` in `.env`).
If the header is missing or invalid, the API uses `DEFAULT_ROLE` in `app/api.py`.

Example:

```bash
curl -X POST localhost:8000/ask \
  -H "X-API-Key: student-demo-key" -H "Content-Type: application/json" \
  -d '{"question":"What is the tuition fee per credit hour?","mode":"hybrid","top_k":4}'
```

## Evaluation

```bash
python -m app.evaluate validate    # checks the question counts
python -m app.evaluate chunking    # compares chunk configs A/B/C on the dev set
python -m app.evaluate full        # compares dense / keyword / hybrid on the eval set
```

- `data/eval/dev_set.json` is used only to choose the chunk size.
- `data/eval/eval_set.json` is the final evaluation set (60+ questions).
- Results are written to `results/metrics.json` and `results/report.md`.

## API endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | status and chunk count |
| POST | `/ask` | ask a question (`question, top_k, mode, category, source, include_outdated`) |
| GET | `/sources` | documents the caller's role can access |
| POST | `/upload` | upload and index a document (faculty/admin only) |
| GET | `/metrics` | latest evaluation results |

Errors: 403 role not allowed, 413 file too large, 422 invalid input, 502 model failure.

## How it works

- **Chunking:** three configs: A (300/50), B (600/100), C (1000/150). Each has its own index.
- **Storage:** a small numpy + JSON vector store (`app/npstore.py`). A manifest tracks file hashes so unchanged files are not re-embedded.
- **Retrieval:** dense (embeddings), keyword (BM25), or hybrid (reciprocal rank fusion).
- **Access control:** the role filter is applied before ranking, so restricted chunks are never retrieved.
- **Versions:** older versions of the same document are excluded unless `include_outdated` is set.
- **Abstention:** if the best dense similarity is below `MIN_DENSE_SCORE`, the system declines to answer.
- **Citations:** every answer must cite its sources (`[S1]`, `[S2]`). Answers with missing or invalid citations, or with numbers not found in the cited text, are replaced by "I don't know".
- **Prompt injection:** suspicious questions are blocked, and retrieved chunks that look like instructions are excluded.

## Limitations

- Injection detection uses regex patterns and can be bypassed.
- The grounding check is lexical (numbers and word overlap), not a full faithfulness test.
- Evaluation accuracy uses expected keywords, so answers should also be checked by hand.
- Scanned PDFs have no extractable text and are skipped.
- Azure sends retrieved text to the provider.
- API keys are a simple demo of role mapping. A real system should use proper authentication.

## Project layout

```
app/                 config, providers, ingest, npstore, retrieval, rag, evaluate, api
scripts/             make_synthetic_docs.py
notebooks/           analysis of evaluation results
streamlit_app.py     frontend
tests/               unit tests
data/                raw/, metadata.csv, eval/
storage/  results/   generated files
SCREENSHOTS/ evidence of working
```