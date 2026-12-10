# RAG-SLCM

**Retrieval-Augmented Generation for Student Learning and Course Management.**

> **Live Demo:** Open the deployed app on Streamlit Community Cloud at **[https://rag-slcm-fy2jsxmrwas4fy38wmgvyy.streamlit.app/](https://rag-slcm-fy2jsxmrwas4fy38wmgvyy.streamlit.app/)** to upload study PDFs and test all features directly in your browser.

Upload lecture slides and notes (PDF), then:

- **Ask AI**: answers grounded in your material, with document and page references
- **Generate MCQs**: four-option questions with answers and explanations
- **Generate question papers**: Mid-Sem and End-Sem layouts with sections and marks
- **Smart Revision**: a focused revision sheet for a topic or the whole library

## Live Streamlit App

Visit **[https://rag-slcm-fy2jsxmrwas4fy38wmgvyy.streamlit.app/](https://rag-slcm-fy2jsxmrwas4fy38wmgvyy.streamlit.app/)** to launch the assistant:

1. Open **Upload Study Materials** from the sidebar and upload one or more text-based PDFs.
2. Click **Process PDFs** to extract text, build overlapping chunks, and create the vector index.
3. Switch to **Ask AI**, **Generate Question Paper**, **Generate MCQs**, or **Smart Revision** to study and generate practice materials.

*(If you are deploying or managing the app yourself on Streamlit Community Cloud, configure `GEMINI_API_KEY`—and optional `GEMINI_MODEL`, `GEMINI_FALLBACK_MODEL`, or `APP_PASSWORD`—under **App Settings > Secrets**.)*

## How it works

```text
PDF -> ingestion.py -> chunks (600 words, 100 overlap, with page numbers)
    -> vector_store.py -> search index
    -> chatbot.py / quiz_generator.py -> Gemini -> app.py (Streamlit)
```

| File | Owner | Job |
|---|---|---|
| `ingestion.py` | Member 1 | Read PDFs (PyMuPDF, falls back to pypdf), clean text, split into overlapping chunks with page metadata |
| `vector_store.py` | Member 2 | Embeddings and similarity search (sentence-transformers + FAISS; falls back to NumPy keyword search) |
| `chatbot.py` | Member 3 | Grounded question answering with Gemini |
| `quiz_generator.py` | Member 4 | MCQs and exam papers: layout, validation, balanced answer positions |
| `app.py` | Member 5 | Streamlit interface that connects everything |
| `gemini_retry.py` | shared | Retries and backup model when Gemini is busy (503/429) |

## Run locally

Use Python 3.12 or 3.13 (some libraries have no build for newer versions yet).

```bash
python -m venv venv
venv\Scripts\python.exe -m pip install -r requirements.txt     # Windows
venv\Scripts\python.exe -m streamlit run app.py
```

Copy `.env.example` to `.env` and add your free key from [Google AI Studio](https://aistudio.google.com/apikey).
**Never commit `.env`.**

## Deploy

See [DEPLOYMENT.md](DEPLOYMENT.md) for full instructions on hosting and updating on Streamlit Community Cloud.

## Limitations

- Scanned or image-only PDFs have no extractable text (they need OCR).
- Without `sentence-transformers`, search falls back to keyword matching rather than semantic meaning.
- Generated questions come from the uploaded material only; verify them against your syllabus.
