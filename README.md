# Agentic Document Q&A System
A local RAG (Retrieval-Augmented Generation) system that ingests documents and lets you query them through an agentic chatbot. The agent reasons across multiple documents, calls tools iteratively, and maintains conversational memory within a session.

## Architecture
```
# Part 1: Ingestion
docs/          -> source documents (PDF, TXT, MD, CSV, DOCX)
ingest.py      -> ingestion pipeline: parse -> chunk -> embed -> store

# Part 2: Agentic Chatbot
agent.py       -> agentic loop: LLM + tool dispatch + conversation history
app.py         -> Streamlit chat UI
tools.py       -> search_documents, summarize_document, list_documents, query_csv
config.py      -> settings via environment variables
llm_client.py  -> OpenAI-compatible client (DeepSeek / Gemini / Groq / OpenAI)
```
**Stack:** ChromaDB (vector store), sentence-transformers `all-MiniLM-L6-v2` (local embeddings, no API key needed), OpenAI-compatible LLM (provider-switchable via env var)

## Setup
**Prerequisites:** Python 3.11-3.13, [uv](https://docs.astral.sh/uv/)

```bash
uv sync
cp .env.example .env   # then fill in your API key
```

**.env**
```
LLM_PROVIDER=openai          # openai | gemini | deepseek | groq
OPENAI_API_KEY=your-key-here
# GEMINI_API_KEY=
# DEEPSEEK_API_KEY=
# GROQ_API_KEY=
# MODEL=gpt-4o              # optional: overrides the provider's default model
```

## Part 1 - Ingestion Pipeline

### Ingest a folder (recursive)
```bash
uv run python ingest.py --path docs/
```

### Ingest a single file
```bash
uv run python ingest.py --path docs/apa.pdf
```

### Force re-ingestion (skip dedup check)
```bash
uv run python ingest.py --path docs/ --force
```

**Supported formats:** PDF, TXT, Markdown, CSV, DOCX

**What happens:**
1. Each file is parsed with a format-appropriate LangChain loader
2. Content is split into 512-character chunks with 64-character overlap (~100–150 tokens)
3. Each chunk is embedded locally with `all-MiniLM-L6-v2` (~90 MB, downloaded once)
4. Chunks are upserted into ChromaDB with metadata: `filename`, `page`, `chunk_index`
5. Duplicate detection via SHA-256 content hash - re-running skips already-ingested chunks

**Sample documents included in `docs/`:**

> **Note:** The assignment instructions referenced attached PDF loan documents as the primary sample set. Those files were never included in the assignment package despite being explicitly mentioned. The documents below were sourced independently to satisfy the requirement.

| File | Type | Description |
|---|---|---|
| `apa.pdf` | PDF | Sample APA-format psychology paper on the effects of food deprivation on concentration and perseverance |
| `Basket of Goods.md` | Markdown | Blog post on inflation, wealth, and economics |
| `Hackers and Painters.txt` | Plain text | Paul Graham essay on software and creativity |
| `How to Use Leverage.md` | Markdown | Blog post on real estate leverage, BRRRR strategy, and interest rate cycles |
| `organizations-1000.csv` | CSV | Dataset of 1000 organizations with industry/location data |
| `instructions.md` | Markdown | Assignment specification, included so reviewers can reference requirements alongside the code |

## Part 2 - Agentic Chatbot

### Streamlit UI
```bash
uv run streamlit run app.py
```
Then open [http://localhost:8501](http://localhost:8501).

### CLI (one-shot)
```bash
uv run python agent.py -q "What does the APA paper conclude about food deprivation?"
```

### CLI (interactive REPL with tool call visibility)
```bash
uv run python agent.py --verbose
```

### Agent capabilities
The agent runs a custom agentic loop (no framework dependency) with four tools:

| Tool | Description |
|---|---|
| `search_documents(query, n_results)` | Semantic search across all ingested chunks |
| `summarize_document(filename, max_chunks)` | Retrieve ordered chunks from one file |
| `list_documents()` | List all ingested files and chunk counts |
| `query_csv(filename, filter_column, filter_value, group_by)` | Structured CSV aggregation: counts, groupings, column discovery |

The loop calls tools iteratively until it has enough information, then produces a final answer. Conversation history is maintained across turns within a session, so follow-up questions like "expand on that" or "summarize this document" resolve correctly against prior context.

### Sample Q&A

Run these with `--verbose` to see every tool call:

```bash
uv run python agent.py --verbose -q "What documents are available?"
uv run python agent.py --verbose -q "What does the APA paper conclude about food deprivation?"
uv run python agent.py --verbose -q "How many organizations in the dataset are in the Technology industry?"
uv run python agent.py --verbose -q "How does Paul Graham describe the relationship between hackers and painters?"
uv run python agent.py --verbose -q "Based on what's in the knowledge base, how does inflation affect the case for real estate investing?"
uv run python agent.py --verbose   # interactive: ask "summarize this document" after the previous answer to test memory
```

**Q1: What documents are available?** *(exercises `list_documents`)*
```
[tool] list_documents({})

Here are the documents available in the knowledge base:
1. Basket of Goods.md (47 chunks)
2. Hackers and Painters.txt (96 chunks)
3. How to Use Leverage.md (15 chunks)
4. apa.pdf (53 chunks)
5. instructions.md (10 chunks)
6. organizations-1000.csv (1000 chunks)
```

**Q2: What does the APA paper conclude about food deprivation?** *(multi-step search + summarize)*
```
[tool] search_documents({"query": "APA paper food deprivation conclusion"})
[tool] search_documents({"query": "conclusion food deprivation study results findings"})
[tool] summarize_document({"filename": "apa.pdf", "max_chunks": 10})

The study ("Running on Empty") reached mixed conclusions: food deprivation had no
significant effect on concentration scores, but the 12-hour deprivation group spent
significantly less time on the perseverance task than the control or 24-hour group,
a non-linear result. The researchers concluded "we have much more to learn about
short-term food deprivation" and called for further research. [apa.pdf | page 9]
```

**Q3: How many organizations in the dataset are in the Technology industry?** *(CSV aggregation with group-by)*
```
[tool] list_documents({})
[tool] query_csv({"filename": "organizations-1000.csv"})
[tool] query_csv({"filename": "organizations-1000.csv", "filter_column": "Industry", "filter_value": "Technology"})
[tool] query_csv({"filename": "organizations-1000.csv", "group_by": "Industry"})
[tool] query_csv({"filename": "organizations-1000.csv", "filter_column": "Industry", "filter_value": "Information Technology"})
[tool] query_csv({"filename": "organizations-1000.csv", "filter_column": "Industry", "filter_value": "Computer"})

The dataset has no single "Technology" bucket. The closest matches: "Technology" (exact)
= 14 rows, "Information Technology" = 5 rows, "Computer" (partial) = 32 rows. The agent
cross-checks multiple industry labels before giving a definitive answer, rather than
accepting the first number returned. [organizations-1000.csv]
```

**Q4: How does Paul Graham describe the relationship between hackers and painters?** *(multi-chunk semantic retrieval)*
```
[tool] search_documents({"query": "Paul Graham hackers painters relationship"})
[tool] search_documents({"query": "hackers and painters similarities makers"})
[tool] summarize_document({"filename": "Hackers and Painters.txt", "max_chunks": 10})
[tool] search_documents({"query": "hackers like painters learn by doing"})

Graham argues both hackers and painters are "makers": they create things rather than
doing research. He draws parallels in how they learn (by doing, not formal coursework),
their creative process (iterative, start over from scratch), and their relationship to
theory (some is useful, but deep expertise isn't essential for creation). He frames
computers as "just a medium of expression," the way paint is for painters.
[Hackers and Painters.txt | page 0]
```

**Q5: Based on what's in the knowledge base, how does inflation affect the case for real estate investing?** *(cross-document synthesis across two blog posts)*
```
[tool] list_documents({})
[tool] search_documents({"query": "inflation purchasing power CPI real value"})
[tool] search_documents({"query": "real estate leverage returns borrowing inflation hedge"})
[tool] summarize_document({"filename": "Basket of Goods.md", "max_chunks": 8})
[tool] summarize_document({"filename": "How to Use Leverage.md", "max_chunks": 8})

The Basket of Goods post argues that official CPI understates true inflation: cash
loses value faster than reported figures suggest, particularly via substitution bias
and hedonic adjustments. The Leverage post argues that real estate borrowing is a
structural hedge: you take out a loan in today's dollars, repay in cheaper future
dollars, and earn returns on the full appreciated asset value. Together they form a
coherent thesis: inflation erodes undeployed cash, while leveraged real estate
ownership benefits from the same forces that hurt savers.
[Basket of Goods.md | How to Use Leverage.md]
```

**Q6: Give me a brief summary of each document.** *(multi-document summarize, demonstrates full tool suite)*
```
[tool] list_documents({})
[tool] summarize_document({"filename": "Basket of Goods.md", "max_chunks": 8})
[tool] summarize_document({"filename": "Hackers and Painters.txt", "max_chunks": 8})
[tool] summarize_document({"filename": "How to Use Leverage.md", "max_chunks": 8})
[tool] summarize_document({"filename": "apa.pdf", "max_chunks": 8})
[tool] summarize_document({"filename": "instructions.md", "max_chunks": 8})
[tool] query_csv({"filename": "organizations-1000.csv"})

- Basket of Goods.md: Blog post critiquing CPI methodology, substitution bias, housing
  lag, and hedonic adjustments that understate real inflation.
- Hackers and Painters.txt: Paul Graham essay arguing hackers and painters are both
  makers; challenges the framing of "computer science" as a unified discipline.
- How to Use Leverage.md: Blog post on using real estate leverage to build wealth,
  covering the BRRRR strategy and how interest-rate cycles create buying opportunities.
- apa.pdf: APA-format research paper on food deprivation effects on concentration and
  perseverance in undergraduates (mixed results, non-linear effects).
- instructions.md: Take-home assignment spec for this very system.
- organizations-1000.csv: 1,000 synthetic organization records (name, country, industry,
  employees) spanning diverse industries and geographies.
```

## Tests
```bash
uv run pytest tests/ -v
```

All tests, no external dependencies required (LLM calls are mocked, embedder is mocked, ChromaDB runs in-memory).

| File | What it tests |
|---|---|
| `tests/test_config.py` | Defaults, env var overrides |
| `tests/test_ingest.py` | SHA-256 hashing, loader dispatch, chunking, metadata preservation, dedup |
| `tests/test_tools.py` | All 4 tools, TOOL_REGISTRY, JSON schema correctness |
| `tests/test_agent.py` | Dispatch error handling, multi-step loop, max-iteration safety valve, conversational memory |
| `tests/test_llm_client.py` | Provider selection, base URLs, missing API key errors |

## Configuration
All settings are overridable via environment variables:

| Variable | Default | Description |
|---|---|---|
| `LLM_PROVIDER` | `deepseek` | Active LLM provider (`openai`, `gemini`, `deepseek`, `groq`) |
| `MODEL` | | Model name to use; falls back to provider default if not set |
| `OPENAI_API_KEY` | | OpenAI API key (default model: `gpt-4o-mini`) |
| `DEEPSEEK_API_KEY` | | DeepSeek API key (default model: `deepseek-chat`) |
| `GEMINI_API_KEY` | | Gemini API key (default model: `gemini-2.5-flash`) |
| `GROQ_API_KEY` | | Groq API key (default model: `llama-3.3-70b-versatile`) |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | sentence-transformers model |
| `CHROMA_PERSIST_DIR` | `./.chroma_db` | ChromaDB storage path |
| `CHUNK_SIZE` | `512` | Characters per chunk (~100–150 tokens) |
| `CHUNK_OVERLAP` | `64` | Overlap between chunks |
| `TOP_K` | `5` | Default search results |
| `MAX_ITERATIONS` | `8` | Agent loop safety limit |
| `DOCS_DIR` | `./docs` | Directory scanned by `query_csv` for source CSV files |

## Potential Improvements

**Streaming responses**: The agent currently waits for the full answer before displaying it. Switching to streaming would require passing `stream=True` to `client.chat.completions.create`, accumulating delta chunks in the agentic loop, and using `st.write_stream()` in the Streamlit UI. The main complexity is that tool-call detection must still happen mid-stream before routing back into the loop, manageable but meaningfully more complex than the current batch approach, and beyond the scope of this assignment.
