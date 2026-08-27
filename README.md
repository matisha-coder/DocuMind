# 🧠 DocuMind — AI-Powered PDF Research Assistant

## What is DocuMind?

DocuMind is a simple RAG (Retrieval-Augmented Generation) web application. You upload a PDF, ask questions about it in plain English, and DocuMind retrieves the most relevant parts of the document and uses Google Gemini to generate an answer — along with the exact page numbers the answer came from.

## Features

- 📤 PDF upload (single document)
- 🔍 Semantic retrieval over document chunks (FAISS + sentence embeddings)
- 💬 RAG-based question answering (Gemini)
- 📄 Source page citations for every answer
- 🗣️ Conversational follow-up questions (basic chat memory)
- 📝 One-click document summarization

## Tech Stack

| Layer | Technology |
|---|---|
| Frontend | Streamlit |
| Language | Python |
| RAG orchestration | LangChain |
| PDF text extraction | PyMuPDF (`fitz`) |
| Embeddings | Hugging Face `sentence-transformers/all-MiniLM-L6-v2` |
| Vector store | FAISS |
| LLM | Google Gemini (via `langchain-google-genai`) |
| Config | python-dotenv |

## Architecture

```
PDF
 ↓
Text Extraction (page-by-page, via PyMuPDF)
 ↓
Cleaning (whitespace/blank-line normalization)
 ↓
Chunking (RecursiveCharacterTextSplitter, chunk_size=1000, overlap=150)
 ↓
Embeddings (MiniLM sentence-transformers)
 ↓
FAISS index (chunk text + embeddings + page metadata)
 ↓
User Question
 ↓
Question Embedding → FAISS similarity search (top k=4 chunks)
 ↓
Context + Chat History + Question → Prompt Template
 ↓
Gemini generates the answer
 ↓
Answer + Source Pages displayed in the UI
```

## Project Structure

```
DocuMind/
├── app.py                  # Streamlit UI only
├── requirements.txt
├── README.md
├── .env.example
├── .gitignore
├── utils/
│   ├── pdf_loader.py        # PDF → page-level text
│   ├── text_processor.py    # cleaning, chunking, metadata
│   ├── embeddings.py        # HuggingFace embedding model
│   ├── vector_store.py      # FAISS build + retrieval
│   ├── rag_pipeline.py      # retriever + prompt + Gemini + sources
│   └── prompts.py           # prompt templates
├── tests/
│   └── test_pipeline.py     # non-LLM unit tests
└── data/
    └── .gitkeep
```

## Installation

```bash
git clone <your-repo-url>
cd DocuMind
python -m venv venv
```

Activate the virtual environment before installing dependencies:

PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

Command Prompt:

```bat
venv\Scripts\activate.bat
```

macOS/Linux:

```bash
source venv/bin/activate
```

Then install the dependencies:

```bash
python -m pip install -r requirements.txt
```

## Environment Setup

1. Get a free Gemini API key from [Google AI Studio](https://aistudio.google.com/app/apikey).
2. Copy `.env.example` to `.env`:
   PowerShell:
   ```powershell
   Copy-Item .env.example .env
   ```
   macOS/Linux:
   ```bash
   cp .env.example .env
   ```
3. Add your key to `.env`:
   ```
   GOOGLE_API_KEY=your_actual_key_here
   ```

## Run

```bash
streamlit run app.py
```

Then open the local URL Streamlit prints (usually `http://localhost:8501`).

## RAG Explanation (Plain Language)

A large language model like Gemini doesn't know what's inside *your* PDF — it was trained on general text, not your document. RAG (Retrieval-Augmented Generation) solves this by:

1. Breaking your document into small chunks and converting each chunk into a numeric vector (an "embedding") that captures its meaning.
2. When you ask a question, converting your question into a vector the same way.
3. Finding the document chunks whose vectors are most similar (closest in meaning) to your question — this is FAISS's job.
4. Feeding only those relevant chunks, plus your question, into Gemini.
5. Gemini then answers using that specific context, instead of guessing from general knowledge.

This keeps answers grounded in the actual document and lets you cite exactly which pages they came from.

## Testing

```bash
pytest tests/
```

Tests cover PDF text extraction, empty-document handling, text cleaning, and — most importantly — chunk metadata correctness (every chunk always has valid `start_page`/`end_page`, which is what prevents the earlier `KeyError: 'start_page'` bug from recurring).

## Future Improvements

- OCR support for scanned PDFs
- Multi-document support
- Persistent vector store (currently rebuilt per session)
- Better/hybrid retrieval
- Cloud deployment
- More rigorous evaluation of answer quality
