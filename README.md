# Appliance Helper

A RAG demo that answers questions from home appliance manuals, with page citations.
Built with Streamlit, LangChain, LangGraph, Pinecone and OpenAI.

All seven manuals are ingested: LG washer and dryer, Dacor fridge, Sony TV, KitchenAid microwave, TP-Link Deco router and Nespresso Vertuo Next.

Search is hybrid: each question goes to a semantic index and a keyword index in Pinecone, and the two rankings are merged. The two best semantic results are always kept. When a question contains an exact term, such as an error code, the keyword index is searched for that term alone.

## Setup

Needs [uv](https://docs.astral.sh/uv/), a [Pinecone](https://app.pinecone.io) API key and an [OpenAI](https://platform.openai.com/api-keys) API key.

```bash
uv sync
cp .env.example .env    # then add PINECONE_API_KEY and OPENAI_API_KEY
```

## Run

The manual PDFs aren't in this repository. Download them from the manufacturers and put them in `Manuals/`, with the file names given in `manuals.yaml`.

```bash
uv run python ingest.py            # once, and again when manuals.yaml or a manual changes
uv run streamlit run app.py
```

`uv run python ingest.py --dry-run` extracts and chunks text pages without calling any API.

Some pages are read as images by the chat model. Results are cached in `data/pages/`; delete a page's file to have it read again.

## Check

```bash
uv run pytest                              # offline
uv run python eval/run_eval.py             # routing, and hybrid against semantic and keyword search
uv run python eval/run_eval.py --answers   # also saves the answers to eval/results/
uv run python eval/judge.py                # an OpenAI model checks the latest saved answers against the manual pages
uv run python eval/judge.py --self-test    # checks the judge itself on known good and bad answers
```

## Layout

| Path | What it does |
|---|---|
| `manuals.yaml` | Which pages of each manual are ingested, and how |
| `docs/data-decisions.md` | Why pages and sections are included or left out |
| `ingest.py` | Extract, chunk and load into Pinecone |
| `rag/graph.py` | LangGraph workflow: triage, retrieve, follow pointers to other sections, then answer; or list the manuals; or decline |
| `rag/store.py` | The two Pinecone indexes and hybrid search |
| `rag/chats.py` | The last 10 chats, saved in `data/chats.json`. There is no login, so everyone who opens the app shares them |
| `app.py` | Streamlit chat: a card and sample questions for each appliance, and how each answer was found |
| `.streamlit/config.toml` | Light and dark color themes |
| `eval/questions.csv` | Test questions with expected answers and source pages |
