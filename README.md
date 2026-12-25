# Appliance Helper

Ask a question about a home appliance and get an answer from its manual, with links to the pages it came from. The app is a small, working example of retrieval-augmented generation (RAG): it searches the manuals first, then has a language model write an answer using only what was found.

[See the app](#the-app) · [Run it](#run-it-locally) · [How it works](#how-it-works) · [Test results](#test-results) · [Troubleshooting](#troubleshooting) · [Limitations](#limitations)

![The start page, with a card for each appliance and sample questions for the washer](docs/images/welcome.png)

> **This is a demo.** It covers seven specific appliance models, in English only. It has no login, and it isn't a substitute for the manual when safety matters.

## Why manuals are hard to search

- **People don't use the manual's words.** Someone asks about "little droplets" inside the fridge. The manual's section is called "Condensation".
- **Exact codes matter.** `PF` means a water level fault on the washer and a power fault on the dryer.
- **The answer can be on two pages.** The washer manual explains the `OE` code on one page and how to clean the drain filter on another.

The app handles these by searching by meaning and by exact words, then combining the results.

## The app

It covers a dryer, washer, fridge, TV, microwave, router and coffee machine.

- **Start:** type a question about any of the appliances, or pick one to see sample questions.
- **Focus:** while an appliance is picked, questions are assumed to be about it. A label above the question box shows the pick, and clicking it clears it. If a question is clearly about another appliance, the app ignores the pick.
- **Citations:** click a number such as [1] to open the manual page in the app, next to the text the answer used.
- **How I found this:** open this section under an answer to see what was searched and how the results ranked.
- **Recent chats:** the sidebar keeps the last 10.

### Questions to try

| Question | What it shows |
|---|---|
| My washer is showing OE. What does it mean and how do I fix it? | Keyword search finds the page with the fix, which search by meaning alone ranks too low to use. |
| Little droplets keep appearing on the sides inside my refrigerator. Why? | Search by meaning finds "Condensation", although the question doesn't use that word. |
| I'm getting a PF code. What should I do? | The code means different things on the washer and dryer, so the answer covers both. Pick the washer first and it covers only the washer. |
| What is the model of my router? | Answered from the app's list of manuals, without a search. |
| How long is the warranty on my dryer? | Declined, because warranty text was left out on purpose. |

![An answer about the OE code with numbered citations, and the ranking table below it](docs/images/answer.png)

## Run it locally

You need:

- [uv](https://docs.astral.sh/uv/), which also installs the right Python version (3.12 or 3.13)
- a [Pinecone API key](https://app.pinecone.io)
- an [OpenAI API key](https://platform.openai.com/api-keys) with credit
- the seven manual PDFs, which aren't in this repository because they belong to the manufacturers

**1. Install**

```bash
git clone https://github.com/xkanti75/appliance-helper.git
cd appliance-helper
uv sync
cp .env.example .env
```

Add your two keys to `.env`. Git ignores that file; never commit it.

**2. Add the manuals**

Download the PDFs from the manufacturers and put them in a folder called `Manuals/`. Name each one as shown under `file:` in [manuals.yaml](manuals.yaml). Use the same editions, because pages are chosen by number.

**3. Load the manuals**

```bash
uv run python ingest.py
```

This creates two Pinecone indexes and fills them. The first run also has the OpenAI model read 110 pages as images, which takes longer and costs more than later runs. The readings are saved in `data/pages/` and reused.

**4. Start the app**

```bash
uv run streamlit run app.py
```

Open the address it prints, usually http://localhost:8501, and try the OE question above. The answer should cite pages 48 and 38 of the washer manual.

## How it works

### Loading the manuals

1. **Choose pages.** [manuals.yaml](manuals.yaml) lists the pages to use: 273 of 641. Other languages, warranty text, regulatory notices and most general safety lists are left out. [Data decisions](docs/data-decisions.md) gives the reason for each choice.
2. **Read them.** Most pages use normal PDF text extraction. The 110 where that fails, such as scans and complex tables, are read as images. Loading stops if an expected error code is missing from a reading.
3. **Split them into passages.** Splits follow the manual's headings, with at most 2,400 characters per passage. Long tables are split between rows, and each part repeats the header. This gives 498 passages.
4. **Store them.** Each passage goes into two Pinecone indexes, one for meaning and one for keywords.

### Answering a question

```mermaid
flowchart TD
    Q["Question"] --> T{"Sort the question"}
    T -->|"Brand, model or which manuals"| C["Answer from the list of manuals"]
    T -->|"Warranty, other appliance or off topic"| D["Decline"]
    T -->|"Anything a manual could answer"| R["Search by meaning and by keyword, then merge"]
    R --> P{"Does a passage mention another section?"}
    P -->|Yes| F["Look up the sections that are needed"]
    P -->|No| G["Write the answer with citations"]
    F --> G
```

1. **Sort.** The model decides whether to search. If so, it rewrites the question so it makes sense without the earlier chat, and picks out exact terms such as error codes. If an appliance is picked and the question fits it, only that manual is searched.
2. **Search.** Both indexes return up to 20 passages. If there are exact terms, the keyword index is searched for those alone.
3. **Merge.** Reciprocal rank fusion gives a passage `1 / (60 + its place)` points from each search. Six passages go forward, always including the top two by meaning. The app shows points multiplied by 1,000. There is no separate reranking model.
4. **Follow pointers.** If a passage says something like "See the Care in Cold Climates section", the app can look up to two such sections in the same manual.
5. **Answer.** The model is told to use only these passages, cite each fact, include safety warnings that apply, and say when the manual doesn't cover something.

### Main tools

| Tool | Used for |
|---|---|
| Streamlit | The web page |
| LangGraph | The steps in the diagram above |
| LangChain | Connecting to the model and the indexes, and splitting text |
| OpenAI `gpt-6.2-sol` | Sorting questions, writing answers and reading image pages |
| Pinecone | The two indexes. It also runs the search models, `llama-text-embed-v2` for meaning and `pinecone-sparse-english-v0` for keywords |
| PyMuPDF4LLM | Extracting text from the PDFs |

## Test results

[eval/questions.csv](eval/questions.csv) has 88 questions, each with an expected answer and, where there is one, its source pages. They include everyday wording, error codes, false assumptions, questions asked with an appliance picked, and questions the app should not answer.

**Sorting:** all 88 were handled the right way: searched, answered from the list or declined.

**Search:** 68 of the questions have known source pages. "All pages found" means the results included every page a full answer needs.

| Search | All pages found | A needed page ranked first |
|---|---:|---:|
| Keyword only | 58 of 68 | 47 of 68 |
| Meaning only | 63 of 68 | **62 of 68** |
| Both, merged | 66 of 68 | 53 of 68 |
| **Both, plus following pointers (the app)** | **67 of 68** | 53 of 68 |

Merging finds more of what an answer needs, but search by meaning alone more often puts a needed page first. The app favors finding everything, because the model reads all the passages.

**Answers:** 78 of 81 were good the last time every answer was reviewed. The seven questions added since were also answered correctly. The weak ones were about muting the microwave (says the manual doesn't cover it), smelly clothes and wrinkled shirts (each leaves out a cause).

**How far to trust these numbers:** results vary slightly between runs. The questions were also used while building the app, and the answers were reviewed by the AI assistant that helped build it, not by an independent person. Expect lower scores on new questions.

### Run the checks

```bash
uv run pytest                              # 53 tests, no API calls
uv run python eval/run_eval.py             # sorting and search scores
uv run python eval/run_eval.py --answers   # also saves the answers to eval/results/
uv run python eval/judge.py                # has a model check the latest saved answers against the manual
```

The `eval/` commands call paid APIs. The tests need the PDFs and the page readings from `ingest.py`; without them, 34 of the 53 pass. `judge.py --self-test` checks the judge against known good and bad answers. It hasn't been run yet, so treat the judge's scores with care.

## Project layout

| Path | What it does |
|---|---|
| [app.py](app.py) | The web page |
| [ingest.py](ingest.py) | Loads the manuals into Pinecone |
| [manuals.yaml](manuals.yaml) | Pages, cleaning rules, icon and sample questions for each manual |
| [rag/graph.py](rag/graph.py) | The question-answering steps and the instructions given to the model |
| [rag/store.py](rag/store.py) | The two indexes, and how results are merged |
| [rag/extract.py](rag/extract.py), [rag/chunk.py](rag/chunk.py) | Reading pages and splitting them into passages |
| [rag/config.py](rag/config.py) | Model names, index names and number of passages |
| [eval/](eval/), [tests/](tests/) | Test questions, scoring and automated tests |
| [docs/data-decisions.md](docs/data-decisions.md) | What was included or left out, and why |

### Change or add a manual

Edit `manuals.yaml`, record the reason in the data decisions, then run `uv run python ingest.py --manual <id>`. Passages that no longer apply are deleted from Pinecone. To preview the passages without calling any API, add `--dry-run` and look in `data/chunks/`. Compare extracted tables with the PDF before trusting them: in one manual, "≥ 1″" came out as "21″".

## Privacy and safety

- **What leaves your computer:** questions, recent chat messages and manual passages go to OpenAI. Search text and manual passages go to Pinecone.
- **Chats are shared.** They are saved in `data/chats.json`, and anyone who can open the app can read them. Add a login before putting it online.
- **Answers can be wrong or incomplete.** Check the cited page before acting, especially for gas, electrical or installation work. Some general safety advice was left out, as listed in the [data decisions](docs/data-decisions.md#general-safety-chapters).

## Troubleshooting

| Problem | What to check |
|---|---|
| The app asks for missing keys | Add them to `.env`, then restart the app. |
| Every question gets an error or "I couldn't find anything" | Check both keys and your OpenAI credit. Then make sure `ingest.py` finished, using the same Pinecone key as the app. |
| `ingest.py` can't find a file | The names in `Manuals/` must match `manuals.yaml` exactly. |
| An answer is missing something the manual says | Open "How I found this" to see whether the page was found. If not, check that `manuals.yaml` includes it. |
| A page was read wrongly | Delete its file in `data/pages/` and run `ingest.py` again. |
| A code change doesn't show up | Restart the app. |

## Limitations

| Now | Possible next step |
|---|---|
| The test questions also guided the design. | Write new questions that aren't used for tuning, and have a person grade the answers. |
| Everyone shares one list of chats. | Add a login and separate storage for each person. |
| Clicking elsewhere while an answer is being written loses that question. | Save the question before the answer starts. |
| Each manual's pages and cleaning rules are chosen by hand. | Suggest page choices automatically, for a person to approve. |
