
import io
import hashlib
from contextlib import redirect_stdout
from pathlib import Path

import requests
import streamlit as st

from local_rag import (
    collection,
    ask_question,
    index_single_pdf,
    LLM_MODEL,
    EMBED_MODEL,
    OLLAMA_URL,
)


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Agentic RAG | Financial Contracts",
    page_icon="📄",
    layout="wide",
)


# ==========================================
# PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "data" / "user_uploads"
MAX_FILE_SIZE = 10 * 1024 * 1024

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# APPLICATION HEADER
# ==========================================

st.title("Agentic RAG for Financial Datasets")

st.caption(
    "Local AI-powered financial contract analysis "
    "using Qwen2.5, ChromaDB, BM25, RRF "
    "and agentic task decomposition."
)


# ==========================================
# OLLAMA CONNECTION
# ==========================================

def check_ollama():
    try:
        response = requests.get(
            f"{OLLAMA_URL}/api/tags",
            timeout=5
        )
        response.raise_for_status()
        return True

    except requests.RequestException:
        return False


# ==========================================
# OUTPUT PARSING
# ==========================================

def extract_section(output, start, end=None):

    if start not in output:
        return ""

    text = output.split(start, 1)[1]

    if end and end in text:
        text = text.split(end, 1)[0]

    return text.strip().strip("=\n- ")


def parse_output(output):

    answer = extract_section(
        output,
        "CITATION-AWARE ANSWER",
        "CITATION VALIDATION"
    )

    citations = extract_section(
        output,
        "CITATION VALIDATION",
        "SOURCE REFERENCES"
    )

    sources = extract_section(
        output,
        "SOURCE REFERENCES",
        "Note: Citation validation"
    )

    task_plan = ""

    if "AGENTIC TASK PLAN" in output:
        task_plan = extract_section(
            output,
            "AGENTIC TASK PLAN",
            "Executing Task"
        )

    retrieval = extract_section(
        output,
        "BALANCED RETRIEVAL RESULTS",
        "CITATION-AWARE ANSWER"
    )

    return {
        "answer": answer,
        "citations": citations,
        "sources": sources,
        "task_plan": task_plan,
        "retrieval": retrieval,
    }


# ==========================================
# SESSION STATE
# ==========================================

if "history" not in st.session_state:
    st.session_state.history = []

if "upload_message" not in st.session_state:
    st.session_state.upload_message = None


# ==========================================
# DATABASE STATISTICS
# ==========================================

def get_database_statistics():

    chunk_count = collection.count()

    if chunk_count == 0:
        return 0, []

    stored = collection.get(
        include=["metadatas"]
    )

    sources = sorted({
        metadata.get("source", "")
        for metadata in stored["metadatas"]
        if metadata and metadata.get("source")
    })

    return chunk_count, sources


chunk_count, unique_sources = get_database_statistics()


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.header("System Information")

    ollama_online = check_ollama()

    if ollama_online:
        st.success("Ollama connected")
    else:
        st.error("Ollama is not responding")

    st.write("**LLM:**", LLM_MODEL)
    st.write("**Embedding Model:**", EMBED_MODEL)

    st.divider()

    st.subheader("Indexed Documents")

    st.metric(
        "Indexed Chunks",
        chunk_count
    )

    st.metric(
        "Source Documents",
        len(unique_sources)
    )

    with st.expander("View Contract Files"):

        if unique_sources:

            for source in unique_sources:
                st.write(source)

        else:
            st.info("No indexed documents.")

    st.divider()

    if st.button(
        "Clear Chat History",
        use_container_width=True
    ):
        st.session_state.history = []
        st.rerun()


# ==========================================
# DASHBOARD METRICS
# ==========================================

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Financial Contracts",
        len(unique_sources)
    )

with col2:
    st.metric(
        "Knowledge Chunks",
        chunk_count
    )

with col3:
    st.metric(
        "Retrieval",
        "Hybrid + Agentic"
    )

st.divider()


# ==========================================
# PDF VALIDATION
# ==========================================

def validate_pdf(file_bytes):

    if not file_bytes:
        raise ValueError(
            "The uploaded PDF is empty."
        )

    if len(file_bytes) > MAX_FILE_SIZE:
        raise ValueError(
            "Maximum PDF size is 10 MB."
        )

    if not file_bytes.startswith(b"%PDF-"):
        raise ValueError(
            "Invalid PDF file format."
        )

    return True


# ==========================================
# SAFE PDF FILENAME
# ==========================================

def get_safe_filename(original_name, file_bytes):

    filename = original_name.replace("\\", "/")
    filename = filename.split("/")[-1]

    filename = "".join(
        character
        if character.isalnum()
        or character in "._-"
        else "_"
        for character in filename
    )

    filename = filename.strip("._")

    if not filename.lower().endswith(".pdf"):
        raise ValueError(
            "Only PDF documents are allowed."
        )

    file_hash = hashlib.sha256(
        file_bytes
    ).hexdigest()[:16]

    return f"{file_hash}_{filename}"


# ==========================================
# VERIFY INDEXED DOCUMENT
# ==========================================

def verify_document_index(file_path):

    if not file_path.exists():
        raise RuntimeError(
            "Uploaded PDF is missing from disk."
        )

    indexed = collection.get(
        where={
            "source": file_path.name
        },
        include=["metadatas"]
    )

    indexed_chunks = len(
        indexed.get("ids", [])
    )

    if indexed_chunks == 0:
        raise RuntimeError(
            "No chunks from this PDF were found "
            "in ChromaDB."
        )

    return indexed_chunks


# ==========================================
# PDF UPLOAD AND INDEXING
# ==========================================

st.subheader("Upload Financial Contracts")

st.write(
    "Upload a financial contract PDF "
    "to make it searchable by the AI assistant."
)

st.caption(
    f"Upload directory: {UPLOAD_DIR}"
)

if st.session_state.upload_message:

    st.success(
        st.session_state.upload_message
    )

    st.session_state.upload_message = None


uploaded_pdf = st.file_uploader(
    "Choose a PDF contract",
    type=["pdf"],
    accept_multiple_files=False
)


if uploaded_pdf is not None:

    st.write(
        "**Selected file:**",
        uploaded_pdf.name
    )

    st.write(
        f"**File size:** "
        f"{uploaded_pdf.size / (1024 * 1024):.2f} MB"
    )

    if st.button(
        "Upload and Index Document",
        type="primary",
        use_container_width=True
    ):

        file_bytes = uploaded_pdf.getvalue()

        try:

            validate_pdf(file_bytes)

            safe_filename = get_safe_filename(
                uploaded_pdf.name,
                file_bytes
            )

            file_path = UPLOAD_DIR / safe_filename

            before_count = collection.count()

            if file_path.exists():

                if file_path.read_bytes() != file_bytes:
                    raise RuntimeError(
                        "A different file already exists "
                        "with the same filename."
                    )

                st.info(
                    "This PDF already exists. "
                    "Checking its database index..."
                )

            else:

                file_path.write_bytes(file_bytes)

            if not file_path.is_file():
                raise RuntimeError(
                    "Failed to save the uploaded PDF."
                )

            if file_path.stat().st_size != len(file_bytes):
                raise RuntimeError(
                    "Saved PDF size does not match "
                    "the uploaded file."
                )

            with st.spinner(
                "Extracting text, generating embeddings "
                "and indexing the document..."
            ):

                chunks_added = index_single_pdf(
                    file_path
                )

            indexed_chunks = verify_document_index(
                file_path
            )

            after_count = collection.count()

            if chunks_added <= 0:
                raise RuntimeError(
                    "No text chunks were produced "
                    "from the PDF."
                )

            st.session_state.upload_message = (
                f"Document indexed and verified! "
                f"File: {uploaded_pdf.name} | "
                f"Indexed chunks: {indexed_chunks} | "
                f"Total database chunks: "
                f"{before_count} → {after_count} | "
                f"Saved at: {file_path}"
            )

            st.rerun()

        except requests.RequestException as error:

            st.error(
                f"Ollama connection error: {error}"
            )

        except Exception as error:

            st.error(
                f"PDF upload or indexing failed: {error}"
            )

            st.write(
                "Check the upload diagnostics below "
                "for the saved PDF and database counts."
            )


# ==========================================
# UPLOAD DIAGNOSTICS
# ==========================================

with st.expander(
    "Upload Diagnostics",
    expanded=False
):

    st.write(
        "**Project directory:**",
        str(BASE_DIR)
    )

    st.write(
        "**Upload directory:**",
        str(UPLOAD_DIR)
    )

    saved_files = sorted(
        UPLOAD_DIR.glob("*.pdf")
    )

    st.metric(
        "Uploaded PDF Files",
        len(saved_files)
    )

    st.metric(
        "ChromaDB Indexed Chunks",
        collection.count()
    )

    if saved_files:

        for saved_file in saved_files:

            st.write(
                f"📄 {saved_file.name}"
            )

    else:

        st.info(
            "No uploaded PDF files found "
            "in the upload directory."
        )


st.divider()


# ==========================================
# QUESTION INPUT
# ==========================================

st.subheader("Ask Your Financial Documents")

with st.form("question_form"):

    question = st.text_area(
        "Enter your question",
        placeholder=(
            "Compare termination conditions, "
            "notice requirements and "
            "post-termination obligations."
        ),
        height=110
    )

    submitted = st.form_submit_button(
        "Generate Answer",
        type="primary",
        use_container_width=True
    )


# ==========================================
# GREETING HANDLER
# ==========================================

def is_greeting(text):

    greetings = {
        "hi",
        "hey",
        "hello",
        "hey hi",
        "good morning",
        "good afternoon",
        "good evening"
    }

    normalized = text.strip().lower()

    normalized = normalized.rstrip(
        "!?., "
    )

    return normalized in greetings


# ==========================================
# QUESTION PROCESSING
# ==========================================

if submitted:

    cleaned_question = question.strip()

    if not cleaned_question:

        st.warning(
            "Please enter a question."
        )

    elif is_greeting(cleaned_question):

        st.session_state.history.insert(
            0,
            {
                "question": cleaned_question,
                "output": "",
                "parsed": {
                    "answer": (
                        "Hello! I'm your Financial Contract "
                        "AI Assistant. Ask me about "
                        "termination clauses, notice periods, "
                        "financial agreements and contractual "
                        "obligations."
                    ),
                    "citations": "",
                    "sources": "",
                    "task_plan": "",
                    "retrieval": ""
                }
            }
        )

    elif not ollama_online:

        st.error(
            "Ollama is offline. "
            "Start Ollama and try again."
        )

    elif collection.count() == 0:

        st.error(
            "No documents indexed. "
            "Upload a financial contract first."
        )

    else:

        try:

            with st.spinner(
                "Planning tasks, retrieving evidence "
                "and generating the answer..."
            ):

                output_buffer = io.StringIO()

                with redirect_stdout(output_buffer):

                    ask_question(cleaned_question)

                output = output_buffer.getvalue()

                parsed = parse_output(output)

                if not parsed["answer"]:

                    st.error(
                        "No answer was returned. "
                        "Check the execution log."
                    )

                    with st.expander(
                        "Execution Log"
                    ):

                        st.code(
                            output,
                            language="text"
                        )

                    st.stop()

                st.session_state.history.insert(
                    0,
                    {
                        "question": cleaned_question,
                        "output": output,
                        "parsed": parsed
                    }
                )

        except requests.RequestException as error:

            st.error(
                f"Ollama connection error: {error}"
            )

        except Exception as error:

            st.error(
                f"Processing error: {error}"
            )


# ==========================================
# DISPLAY RESULTS
# ==========================================

if st.session_state.history:

    st.divider()

    st.header("Question & Answer History")


for index, entry in enumerate(
    st.session_state.history
):

    st.subheader(
        f"Question {len(st.session_state.history) - index}"
    )

    st.write(
        entry["question"]
    )

    parsed = entry["parsed"]

    st.markdown(
        "### AI-Generated Answer"
    )

    st.markdown(
        parsed["answer"]
        if parsed["answer"]
        else "No answer generated."
    )

    with st.expander(
        "Agent Task Plan",
        expanded=False
    ):

        st.text(
            parsed["task_plan"]
            or "No task plan available."
        )

    with st.expander(
        "Retrieval Diagnostics",
        expanded=False
    ):

        st.text(
            parsed["retrieval"]
            or "No retrieval information available."
        )

    with st.expander(
        "Citation Validation",
        expanded=False
    ):

        st.text(
            parsed["citations"]
            or "No citation information available."
        )

    with st.expander(
        "Source References",
        expanded=True
    ):

        st.text(
            parsed["sources"]
            or "No sources available."
        )

    with st.expander(
        "Full Execution Log",
        expanded=False
    ):

        st.code(
            entry["output"],
            language="text"
        )

    st.divider()


# ==========================================
# FOOTER
# ==========================================

st.caption(
    "Research prototype | "
    "Local inference with Ollama | "
    "ChromaDB + BM25 + RRF | "
    "AI-generated answers require source verification."
)
