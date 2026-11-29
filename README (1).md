# FinAgent-RAG

### Autonomous Retrieval and Reasoning for Financial Data

**FinAgent-RAG** is a local, agentic retrieval-augmented generation (RAG) prototype for asking questions about financial contracts and other text-based PDF documents. It combines **Ollama**, **Qwen2.5 3B**, **Nomic Embed Text**, **ChromaDB**, **BM25**, and **Reciprocal Rank Fusion (RRF)** to retrieve evidence and generate answers with source references.

The application includes a **Streamlit interface** for uploading PDFs, tracking indexed documents, viewing the agent's task plan, and inspecting retrieval and citation diagnostics. Inference runs locally; using the core workflow does not require a paid LLM API key.

> **Project status:** Functional local research prototype. Source isolation has passed a targeted retrieval test, but factual citation accuracy, generalized document identification, end-to-end reliability, and performance are not yet comprehensively benchmarked. Do not use generated answers as legal or financial advice without checking the original documents.

## Features

- **PDF upload and indexing:** Validate and upload text-based PDFs (up to 10 MB per upload through the Streamlit UI), extract text with `pypdf`, split text into overlapping chunks, and persist vectors in ChromaDB.
- **Local embeddings and generation:** Use Ollama's `nomic-embed-text` model for embeddings and `qwen2.5:3b` for task planning and grounded responses.
- **Hybrid search:** Combine dense similarity search from ChromaDB with BM25 keyword retrieval, then merge the ranked results with RRF.
- **Agentic task decomposition:** Break complex questions into focused subtasks, retrieve evidence for each, deduplicate results, and select context for the final answer.
- **Source-aware retrieval:** Attempt to identify the contract named in a question, then filter both dense and keyword retrieval to that source when a unique match is detected.
- **Citation-aware answers:** Associate retrieved excerpts with source IDs such as `[S1]`, display their source filenames and chunk numbers, and flag unknown or missing citation IDs.
- **Diagnostics:** Show indexed document counts, the task plan, retrieval information, source references, and an execution log in the Streamlit interface.

## Architecture

```mermaid
flowchart TD
    A[Upload a PDF] --> B[Extract text with pypdf]
    B --> C[Chunk with overlap]
    C --> D[Nomic Embed Text via Ollama]
    D --> E[(Persistent ChromaDB)]

    Q[User question] --> F[Identify named source when possible]
    F --> G[Qwen2.5 task decomposition]
    G --> H[Dense vector retrieval]
    G --> I[BM25 keyword retrieval]
    E --> H
    E --> I
    H --> J[Reciprocal Rank Fusion]
    I --> J
    J --> K[Deduplicate and select evidence]
    K --> L[Qwen2.5 grounded answer]
    L --> M[Answer, source IDs and diagnostics]
```

For document-specific questions, source identification runs on the original question and the selected source is passed to retrieval for agent subtasks. If matching is ambiguous or unsuccessful, the current implementation can search across all indexed documents.

## Tech stack

| Layer | Technology |
| --- | --- |
| UI | Streamlit |
| Language | Python |
| Local model service | Ollama (`http://localhost:11434`) |
| Language model | `qwen2.5:3b` |
| Embeddings | `nomic-embed-text` |
| Vector store | ChromaDB (persistent local collection) |
| Sparse retrieval | `rank-bm25` |
| Fusion | Reciprocal Rank Fusion (RRF) |
| PDF extraction | `pypdf` |
| HTTP requests | `requests` |

## Installation and local setup

The following instructions target **Windows PowerShell**, matching the current local workflow. Install **Python** and **Ollama** before continuing.

### 1. Clone the repository

```powershell
git clone https://github.com/shaikashraf07/FinAgent-RAG.git
cd FinAgent-RAG
```

### 2. Create a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install the dependencies used by the local app

```powershell
python -m pip install --upgrade pip
python -m pip install streamlit requests chromadb pypdf rank-bm25
```

> **Dependency note:** The repository's existing `requirements.txt` is a large legacy dependency list, while `requirements_deploy.txt` does **not** include all packages required by `streamlit_local.py` and `local_rag.py`. The focused command above reflects their direct imports. A tested, pinned local requirements file remains a future improvement.

### 4. Download the Ollama models

```powershell
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
```

### 5. Ensure Ollama is running

Start Ollama if it is not already serving requests:

```powershell
ollama serve
```

In a **separate** terminal, verify the local model service:

```powershell
ollama list
Invoke-RestMethod http://localhost:11434/api/tags
```

If `ollama serve` reports that port `11434` is already in use, check whether an existing Ollama instance is running before starting another one.

### 6. Run the Streamlit app

From the project directory, with the virtual environment activated:

```powershell
python -m streamlit run streamlit_local.py
```

Open the local URL printed in the terminal (normally `http://localhost:8501`). If port 8501 is occupied:

```powershell
python -m streamlit run streamlit_local.py --server.port 8502
```

## How to use

1. **Check connection:** The sidebar should indicate that Ollama is connected and show the active language and embedding models.
2. **Upload a document:** Under **Upload Financial Contracts**, select a text-based PDF (maximum 10 MB) and click **Upload and Index Document**.
3. **Wait for indexing:** The app extracts text, generates embeddings, stores chunks, and reports indexed-document statistics. Indexing can take time depending on the document and hardware.
4. **Ask a question:** Use **Ask Your Financial Documents**. For source-specific questions, clearly identify the relevant agreement or company.
5. **Inspect the result:** Review the answer alongside the **Agent Task Plan**, **Retrieval Diagnostics**, **Citation Validation**, **Source References**, and **Full Execution Log** where shown.
6. **Verify evidence:** Use each cited filename and chunk reference to inspect the underlying contract. Citation-ID validation does **not** establish that a claim is factually correct.

**Example question**

> What are the key obligations and responsibilities of the parties under the Warner Chilcott development agreement?

The example requires a relevant Warner Chilcott PDF to have been indexed first. Actual responses depend on the uploaded documents and retrieved excerpts.

## Repository structure

```text
FinAgent-RAG/
├── local_rag.py             # Local indexing, source-aware hybrid retrieval, task planning, generation
├── streamlit_local.py       # Streamlit PDF upload and question-answering UI
├── test_ollama.py           # Local Ollama connectivity test
├── requirements.txt        # Legacy dependency list (not minimal local setup)
├── requirements_deploy.txt # Incomplete for the local Ollama RAG workflow
├── README.md
├── .gitignore
├── diagram.jpg              # Existing illustration from the original project
└── ui.jpg                   # Existing illustration from the original project
```

The app creates local runtime directories such as `data/user_uploads/` and `chroma_db/`. These contain uploaded documents and indexed data and should **not** be committed to a public repository. The existing `diagram.jpg` and `ui.jpg` are retained assets; they have not been verified as depictions of the latest local implementation.

## How retrieval works

1. A PDF is split into chunks (currently **1,000 characters** with **150-character overlap** by default).
2. Each chunk is embedded through Ollama and persisted in the ChromaDB collection `financial_contracts`.
3. When a question arrives, a source-matching heuristic tries to select the relevant indexed filename.
4. The Qwen model generates a task plan; each subtask retrieves candidate chunks using dense similarity and BM25.
5. RRF combines the two rankings, and the agentic retrieval layer selects distinct evidence chunks.
6. The final Qwen prompt requests concise, grounded answers with excerpt IDs such as `[S1]`.
7. The application checks whether cited IDs exist in the selected evidence and displays source mappings.

## Known limitations

- **Not a guaranteed source verifier:** Citation validation checks citation IDs, not whether a claim is genuinely supported by the associated text.
- **Source-name matching is heuristic:** The current source detector includes a specific normalization case for **Warner Chilcott** and is not a general-purpose contract entity resolver.
- **Cross-document questions require care:** When no unique source is detected, retrieval can search the full collection. Answers comparing contracts need manual verification for document attribution.
- **PDFs must contain extractable text:** The app does not currently include OCR for image-only/scanned PDFs.
- **Local latency varies:** Agent planning, repeated retrieval, and generation can take time; no stable end-to-end performance benchmark is claimed.
- **Limited evaluation:** No published accuracy, faithfulness, retrieval-recall, or latency benchmark is established by the current repository.
- **Local-first prototype:** The main workflow depends on a running Ollama instance and has not been established as a production-hosted service.

## Development priorities

- Add reproducible tests for document isolation and agent retrieval.
- Check answer claims directly against cited excerpts, beyond citation-ID validity.
- Generalize source matching for arbitrary filenames and company names.
- Benchmark retrieval relevance, answer faithfulness, and end-to-end response time.
- Replace legacy requirements with a tested, pinned minimal dependency set.
- Update screenshots and architecture artwork to match the implemented Streamlit interface.

## Security and privacy

The inference workflow runs against a **local Ollama server** by default. Uploaded contracts are written to local disk, and embeddings are stored in a local persistent ChromaDB directory. Keep `.env` files, credentials, uploaded documents, and vector databases out of public Git history. Review all files before publishing, particularly if they contain confidential contract terms or personal data.

## Repository

[GitHub — shaikashraf07/FinAgent-RAG](https://github.com/shaikashraf07/FinAgent-RAG)

---

**Disclaimer:** FinAgent-RAG is a research and learning prototype. Its generated answers may be incomplete or incorrect. Verify important legal, contractual, and financial conclusions against the original source material.
