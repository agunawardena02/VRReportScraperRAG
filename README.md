# VRReportScraperRAG

Python project for scraping research report data from the [Verité Research](https://www.veriteresearch.org) website and building a RAG-based chatbot that answers questions about publications using Gemini embeddings and FAISS.

## Features

- **Scraper**: `scrape_verite_reports.py` — fetch report metadata from the VR research reports page
- **RAG index**: `publication_rag_index.py` — download a PDF, chunk it, embed with Gemini, build FAISS index
- **Chatbot UI**: Streamlit app — upload a PDF, paste a PDF URL, or load the latest Verité report; then ask questions

## Setup

1. **Clone the repo**
   ```bash
   git clone https://github.com/agunawardena02/VRReportScraperRAG.git
   cd VRReportScraperRAG
   ```

2. **Create a virtual environment and install dependencies**
   ```bash
   python -m venv venv
   venv\Scripts\activate   # Windows
   # source venv/bin/activate   # macOS/Linux
   pip install -r requirements.txt
   ```

3. **Environment variables**  
   Create a `.env` file in the project root (not committed; see `.gitignore`):
   ```env
   GEMINI_API_KEY=your_google_ai_studio_api_key
   ```
   Or use `GOOGLE_API_KEY`. Get a key from [Google AI Studio](https://aistudio.google.com/apikey).

## Run locally

**Chatbot UI (recommended)**  
```bash
streamlit run rag_chatbot_ui.py
```

**Optional: pre-build FAISS index from a publication URL**  
Edit `publication_rag_index.py` if needed, then:
```bash
python publication_rag_index.py
```

**Scrape report list**  
```bash
python scrape_verite_reports.py
```

## Host on GitHub (Streamlit Community Cloud)

To host the app so anyone can use it in the browser:

1. Push this repo to GitHub (already done).
2. Go to [share.streamlit.io](https://share.streamlit.io), sign in with GitHub.
3. **New app** → choose repo `agunawardena02/VRReportScraperRAG`, branch `main`, main file `rag_chatbot_ui.py`.
4. In **Secrets**, add:
   ```toml
   GEMINI_API_KEY = "your_api_key"
   ```
   or `GOOGLE_API_KEY`.
5. Deploy. The app will run at `https://<your-app>.streamlit.app`.

Note: The first run may take a moment to install dependencies. Users can paste a Verité PDF URL or use “Load latest Verité report” to build the index in-session.

## Repo structure

| File / folder | Purpose |
|---------------|--------|
| `rag_chatbot_ui.py` | Streamlit UI for RAG Q&A (upload/URL/latest report) |
| `publication_rag_chatbot.py` | LangChain + Gemini + FAISS retrieval and chat |
| `publication_rag_index.py` | Build FAISS index from a PDF URL |
| `scrape_verite_reports.py` | Scrape Verité research reports page |
| `data/` | Local cache (FAISS indices, uploads); not in git |

## License

Use as you like; respect Verité Research’s terms for their content.
