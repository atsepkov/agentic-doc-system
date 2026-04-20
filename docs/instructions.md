# **Take-Home Assignment: Agentic Document Q\&A System**

## **Overview**

Build a document ingestion pipeline and an agentic chatbot that can answer questions about the ingested content. This assignment evaluates your ability to design end-to-end AI systems

**Time estimate:** 4–6 hours 

Use of AI Assisted coding tools and IDE is allowed.

**Submission:** A GitHub repository with code  and a brief write-up.

## **Part 1: File Ingestion Pipeline**

Build a pipeline that accepts uploaded files, processes them, and stores their content in a way that supports semantic retrieval.

### **Requirements**

* **Accept at least two file types (one of them should be a PDF)** from this list:  
  * PDF  
  * Plain text (.txt)  
  * Markdown (.md)  
  * CSV / JSON  
  * DOCX

  Use the attached PDF Loan documents. Additionally, Find 3-5 additional documents online. Add these documents in a /docs folder. Examples:

* A company policy PDF  
* A product FAQ markdown file  
* A CSV of sales data or employee records  
* A research paper excerpt

  These should be rich enough that answering questions requires retrieving from multiple chunks or documents.

* **Parse and chunk** the content:  
  * Split documents into meaningful chunks (e.g., paragraphs, fixed token windows with overlap).  
  * Preserve metadata per chunk: filename, page/line number, chunk index.  
* **Embed and store** each chunk:  
  * Generate vector embeddings for each chunk using an embedding model of your choice (e.g., OpenAI text-embedding-3-small, a local model via sentence-transformers, etc.).  
  * Store embeddings in a vector store (e.g., FAISS, Chroma, Pinecone, pgvector).  
* **Expose an ingestion API or CLI**:  
  * Users should be able to upload or point to files and trigger ingestion.  
  * Duplicate detection is a bonus — don't re-ingest a file that already exists.

### **Deliverables**

* Ingestion module with clear entry point (ingest.py, POST /ingest, etc.)  
* Ability to ingest at least 3-5 sample documents you provide in the repo.

---

## **Part 2: Agentic Chatbot**

Build an agentic chatbot that uses the ingested documents to answer user questions. 

The bot must go beyond simple RAG — it should reason, plan, and use tools to construct its answer.

### **Requirements**

1. **Retrieval Tool**:  
   * The agent must have a tool it can call to search the vector store (e.g., search\_documents(query: str) \-\> list\[Chunk\]).  
   * The agent should decide when and how many times to call this tool.  
2. **At least one additional tool** (your choice):  
   * summarize\_document(filename: str) — summarize all chunks from a specific file.  
   * list\_documents() — list all ingested files.  
   * get\_chunk(chunk\_id: str) — fetch a specific chunk by ID.  
   * A calculator, date tool, or any other tool relevant to your sample documents.  
3. **Agentic loop**:  
   * The agent must support multi-step reasoning: it can call tools multiple times before producing a final answer.  
   * Use any agentic framework: LangChain Agents, Crew AI, LlamaIndex ReAct, Claude tool use, OpenAI function calling, or a custom loop.  
4. **Conversational memory**:  
   * Maintain conversation history within a session so the user can ask follow-up questions (e.g., "Can you expand on that?").  
5. **Chat interface**:  
   * A minimal UI (Streamlit, Gradio, a simple CLI, or a REST API with a curl demo) is acceptable.

### **Deliverables**

* Working chatbot that can answer multi-hop questions across documents.  
* At least 5 sample Q\&A pairs in your write-up demonstrating tool use and reasoning.

