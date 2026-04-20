# Agentic Document Q&A System
A local RAG (Retrieval-Augmented Generation) system that ingests documents and lets you query them through an agentic chatbot. The agent reasons across multiple documents, calls tools iteratively, and maintains conversational memory within a session.

## Architecture
```
docs/          -> source documents (PDF, TXT, MD, CSV, DOCX)
ingest.py      -> ingestion pipeline: parse -> chunk -> embed -> store
agent.py       -> agentic loop: LLM + tool dispatch + conversation history
tools.py       -> search_documents, summarize_document, list_documents
app.py         -> Streamlit chat UI
config.py      -> settings via environment variables
llm_client.py  -> OpenAI-compatible client (DeepSeek / Gemini / Groq)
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

| File | Type | Description |
|---|---|---|
| `apa.pdf` | PDF | Sample APA-format psychology paper on the effects of food deprivation on concentration and perseverance |
| `Basket of Goods.md` | Markdown | Blog post on inflation, wealth, and economics |
| `Hackers and Painters.txt` | Plain text | Paul Graham essay on software and creativity |
| `organizations-1000.csv` | CSV | Dataset of 1000 organizations with industry/location data |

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
| `query_csv(filename, filter_column, filter_value, group_by)` | Structured CSV aggregation — counts, groupings, column discovery |

The loop calls tools iteratively until it has enough information, then produces a final answer. Conversation history is maintained across turns within a session, so follow-up questions like "expand on that" or "summarize this document" resolve correctly against prior context.

### Sample Q&A

Run these with `--verbose` to see every tool call:

```bash
uv run python agent.py --verbose -q "What documents are available?"
uv run python agent.py --verbose -q "What does the APA paper conclude about food deprivation?"
uv run python agent.py --verbose -q "How many organizations in the dataset are in the Technology industry?"
uv run python agent.py --verbose -q "How does Paul Graham describe the relationship between hackers and painters?"
uv run python agent.py --verbose   # interactive: ask "summarize this document" after the previous answer to test memory
```

> **TODO:** Replace this block with actual `--verbose` output from the five queries above.
> Each pair should show the tool calls made (`[tool] name(args)`) and the final answer,
> demonstrating multi-step reasoning, cross-document synthesis, CSV aggregation, and
> conversational memory resolution.

## Tests
```bash
uv run pytest tests/ -v
```

All tests, no external dependencies required (LLM calls are mocked, embedder is mocked, ChromaDB runs in-memory).

| File | What it tests |
|---|---|
| `tests/test_config.py` | Defaults, env var overrides |
| `tests/test_ingest.py` | SHA-256 hashing, loader dispatch, chunking, metadata preservation, dedup |
| `tests/test_tools.py` | All 3 tools, TOOL_REGISTRY, JSON schema correctness |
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
| `CHUNK_SIZE` | `512` | Tokens per chunk |
| `CHUNK_OVERLAP` | `64` | Overlap between chunks |
| `TOP_K` | `5` | Default search results |
| `MAX_ITERATIONS` | `8` | Agent loop safety limit |
| `DOCS_DIR` | `./docs` | Directory scanned by `query_csv` for source CSV files |


