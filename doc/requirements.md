# Product Requirements Document: Chatbot RAG Exploration

## 1. Overview
A Proof of Concept (PoC) Retrieval-Augmented Generation (RAG) chatbot designed to ingest technical system design and programming PDF documents. It provides a web-based chat interface allowing the user to query the ingested documents with high accuracy.

## 2. Product Requirements
- **Target Audience**: Single user (Personal PoC).
- **Core Functionality**: Chat with technical PDFs (system design and programming).
- **Chat History**: The chatbot must maintain conversational memory during the session (persisted in memory, cleared on app restart).
- **Citations**: The UI must display citations (document name and page number) to indicate where the AI sourced its answers.
- **Document Ingestion**: PDFs will be pre-loaded into a local `pdf/` directory. 

## 3. Technical Architecture
- **Language**: Python 3
- **Orchestration**: LangChain (load → chunk → embed → retrieve → answer)
- **UI Framework**: Gradio (for the chat interface)
- **Vector Store**: ChromaDB (local instance)
- **LLM Provider**: Anthropic (Claude 4.6 Sonnet model)
- **Embedding Model**: HuggingFace (open-source local embeddings)
- **PDF Loader**: `pdfplumber` (specifically chosen to better handle code blocks and technical layouts)

## 4. Data Scale & Boundaries
- **Document Volume**: Small scale (< 10 documents).
- **Data Lifecycle**: Append-only system. Updating or deleting individual documents is out of scope for this PoC.

## 5. Engineering Principles & Constraints
- **Secrets Management**: Strict use of a `.env` file from the beginning for managing API keys (e.g., `ANTHROPIC_API_KEY`).
- **Performance**: Standard latency is acceptable; optimizing for extreme speed or response streaming is not a hard constraint.