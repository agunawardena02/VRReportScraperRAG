"""
Streamlit UI for the publication RAG chatbot.
User can upload a PDF, paste a PDF URL, or load the latest Verité report.
Run: streamlit run rag_chatbot_ui.py
"""
import hashlib
import os
import pathlib
import tempfile

import requests
import streamlit as st
from bs4 import BeautifulSoup
from dotenv import load_dotenv

load_dotenv()

REPORTS_URL = "https://www.veriteresearch.org/services-and-products/research-outputs/research-reports/"
DATA_DIR = pathlib.Path("data")
UPLOAD_CACHE = DATA_DIR / "upload_cache"
EMBED_MODEL = "gemini-embedding-001"
CHAT_MODEL = "gemini-2.5-flash"

UPLOAD_CACHE.mkdir(parents=True, exist_ok=True)


def get_latest_verite_report_pdf_url() -> tuple[str | None, str]:
    """
    Fetch the Verité research reports page, get the first (latest) report's detail URL,
    then find the PDF link on that page. Returns (pdf_url, report_title) or (None, "").
    """
    try:
        r = requests.get(REPORTS_URL, timeout=15)
        r.raise_for_status()
        soup = BeautifulSoup(r.text, "html.parser")
        first_card = soup.select_one("article.elementor-post")
        if not first_card:
            return None, ""
        title_el = first_card.select_one("h3.elementor-post__title")
        link_el = first_card.select_one("a.elementor-post__read-more")
        if not link_el:
            return None, ""
        report_url = link_el.get("href", "").strip()
        title = title_el.get_text(strip=True) if title_el else ""
        if not report_url:
            return None, title
        if report_url.startswith("/"):
            report_url = "https://www.veriteresearch.org" + report_url
        # Fetch report detail page and find PDF link
        r2 = requests.get(report_url, timeout=15)
        r2.raise_for_status()
        soup2 = BeautifulSoup(r2.text, "html.parser")
        pdf_url = None
        for a in soup2.find_all("a", href=True):
            href = a.get("href", "")
            if href.lower().endswith(".pdf") or ".pdf" in href.lower():
                pdf_url = href.strip()
                if pdf_url.startswith("/"):
                    pdf_url = "https://www.veriteresearch.org" + pdf_url
                break
        return pdf_url, title
    except Exception as e:
        st.error(f"Could not fetch latest report: {e}")
        return None, ""


def get_pdf_bytes_from_input(uploaded_file=None, url: str = None) -> bytes | None:
    """Get PDF bytes from uploaded file or URL. Prefer file if both provided.

    URL validation: only allow PDFs hosted on veriteresearch.org.
    """
    if uploaded_file is not None:
        return uploaded_file.read()
    if url and url.strip():
        if "veriteresearch.org" not in url:
            st.error(
                "This chatbot is restricted to **Verité Research** research reports.\n\n"
                "Please provide a PDF URL hosted on `veriteresearch.org`."
            )
            return None
        try:
            r = requests.get(url.strip(), timeout=60)
            r.raise_for_status()
            return r.content
        except Exception as e:
            st.error(f"Could not download PDF from URL: {e}")
            return None
    return None


def build_faiss_from_pdf_bytes(pdf_bytes: bytes, faiss_dir: pathlib.Path) -> "FAISS":
    """Load PDF from bytes, chunk, embed with Gemini, build and save FAISS. Returns the vector store."""
    from langchain_community.document_loaders import PyPDFLoader
    from langchain_community.vectorstores import FAISS
    from langchain_google_genai import GoogleGenerativeAIEmbeddings
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("Set GEMINI_API_KEY or GOOGLE_API_KEY in .env")
    embeddings = GoogleGenerativeAIEmbeddings(model=EMBED_MODEL, google_api_key=api_key)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1200,
        chunk_overlap=150,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
        f.write(pdf_bytes)
        tmp_path = f.name
    try:
        loader = PyPDFLoader(tmp_path)
        docs = loader.load()
    finally:
        os.unlink(tmp_path)

    if not docs:
        raise RuntimeError("No text could be extracted from the PDF.")

    # Quick brand check: make sure this looks like a Verité Research publication.
    # We scan the first few pages for the string "Verité Research" or "Verite Research".
    head_pages = " ".join(d.page_content for d in docs[:5])
    if "verité research" not in head_pages.lower() and "verite research" not in head_pages.lower():
        raise RuntimeError(
            "This chatbot is restricted to **Verité Research** research reports. "
            "The uploaded PDF does not appear to be a Verité Research publication."
        )

    chunks = splitter.split_documents(docs)
    faiss_dir.mkdir(parents=True, exist_ok=True)
    vectordb = FAISS.from_documents(documents=chunks, embedding=embeddings)
    vectordb.save_local(str(faiss_dir))
    return vectordb


def load_vector_db(faiss_dir: pathlib.Path):
    from langchain_community.vectorstores import FAISS
    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    embeddings = GoogleGenerativeAIEmbeddings(model=EMBED_MODEL, google_api_key=api_key)
    return FAISS.load_local(
        str(faiss_dir),
        embeddings,
        allow_dangerous_deserialization=True,
    )


def make_qa_chain(vectordb):
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_google_genai import ChatGoogleGenerativeAI

    retriever = vectordb.as_retriever(search_type="similarity", search_kwargs={"k": 4})
    system_prompt = """You are an assistant that answers questions strictly based on the given publication.
If the answer is not clearly supported by the context, say you don't know or that the publication does not specify.
When answering: Be concise. Cite short quotes or section summaries from the context when helpful."""
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            ("human", "Context from publication:\n{context}\n\nUser question: {question}"),
        ]
    )
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    llm = ChatGoogleGenerativeAI(model=CHAT_MODEL, temperature=0.1, google_api_key=api_key)

    def run(question: str) -> str:
        docs = retriever.invoke(question)
        context = "\n\n---\n\n".join(d.page_content for d in docs)
        messages = prompt.format_messages(context=context, question=question)
        return llm.invoke(messages).content

    return run


# ---------- Page config & CSS (Verité-style maroon theme) ----------
# Maroon palette to match https://www.veriteresearch.org/services-and-products/research-outputs/research-reports/
MAROON_DARK = "#5C252B"   # header, strong accent
MAROON = "#722F37"        # primary
MAROON_LIGHT = "#8B3A42"  # hover/links
MAROON_BG = "#FDF2F4"     # light background tint
TEXT_MUTED = "#5C4033"    # subtitle, captions
ACCENT_GOLD = "#D9A441"   # small accent details

st.set_page_config(
    page_title="Research Q&A | Verité Research",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    f"""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Source+Serif+4:ital,wght@0,400;0,600;1,400&family=Inter:wght@400;500;600&display=swap');

    /* Layout + background */
    .stApp {{
        max-width: 100%;
        width: 100%;
        margin: 0;
        padding: 0;
        box-sizing: border-box;
        background: radial-gradient(circle at top left, #fff 0, {MAROON_BG} 55%, #ffffff 100%);
    }}
    .main .block-container {{
        max-width: 1100px;
        width: 100%;
        padding-top: 1.5rem;
        padding-bottom: 3.25rem;
        padding-left: 2rem;
        padding-right: 2rem;
    }}
    [data-testid="stAppViewContainer"] {{ max-width: 100%; }}

    /* Native Streamlit header */
    header[data-testid="stHeader"] {{
        background: linear-gradient(90deg, {MAROON_DARK}, {MAROON});
        width: 100%;
        box-shadow: 0 2px 12px rgba(0,0,0,0.18);
    }}
    header[data-testid="stHeader"] button {{
        color: white !important;
        background: rgba(255,255,255,0.16) !important;
        border-radius: 999px !important;
        border: 1px solid rgba(255,255,255,0.85) !important;
        box-shadow: 0 0 0 1px rgba(0,0,0,0.1);
    }}
    header[data-testid="stHeader"] button:hover {{
        color: white !important;
        background: rgba(255,255,255,0.26) !important;
        border-color: #ffffff !important;
        box-shadow: 0 0 0 1px rgba(0,0,0,0.18);
    }}
    header[data-testid="stHeader"] a {{ color: white !important; }}

    /* Hero + typography */
    .verite-hero {{
        border-radius: 14px;
        padding: 1.1rem 1.4rem;
        background: linear-gradient(135deg, rgba(92,37,43,0.97), rgba(139,58,66,0.95));
        color: #fff;
        position: relative;
        overflow: hidden;
        box-shadow: 0 14px 26px rgba(38,15,20,0.35);
        margin-bottom: 1.4rem;
    }}
    .verite-hero:before {{
        content: "";
        position: absolute;
        inset: 0;
        background: radial-gradient(circle at 0 0, rgba(255,255,255,0.2), transparent 55%);
        opacity: 0.7;
        pointer-events: none;
    }}
    .verite-hero-title {{
        font-family: 'Source Serif 4', Georgia, serif;
        font-size: clamp(1.5rem, 4vw, 2.1rem);
        font-weight: 600;
        letter-spacing: 0.01em;
        margin-bottom: 0.25rem;
    }}
    .verite-hero-subtitle {{
        font-family: Inter, system-ui, -apple-system, sans-serif;
        font-size: clamp(0.9rem, 2.3vw, 1rem);
        color: rgba(255,255,255,0.9);
        margin-bottom: 0.4rem;
    }}
    .verite-hero-tagline {{
        font-size: 0.8rem;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        color: rgba(255,255,255,0.7);
    }}

    .main-title {{
        font-family: 'Source Serif 4', Georgia, serif;
        font-size: clamp(1.4rem, 4vw, 1.85rem);
        font-weight: 600;
        color: {MAROON_DARK};
        margin-bottom: 0.35rem;
    }}
    .main-subtitle {{
        font-family: Inter, sans-serif;
        font-size: clamp(0.875rem, 2.5vw, 0.95rem);
        color: {TEXT_MUTED};
        margin-bottom: 1.25rem;
        line-height: 1.5;
    }}
    .verite-brand {{
        font-size: 0.85rem;
        color: {MAROON};
        margin-bottom: 0.5rem;
        font-weight: 500;
        letter-spacing: 0.1em;
        text-transform: uppercase;
    }}

    /* Cards */
    .verite-card {{
        border-radius: 12px;
        padding: 1.1rem 1.2rem;
        background: #ffffff;
        box-shadow: 0 10px 24px rgba(0,0,0,0.05);
        border: 1px solid rgba(114,47,55,0.08);
    }}
    .verite-card-header {{
        font-size: 0.9rem;
        font-weight: 600;
        color: {MAROON_DARK};
        margin-bottom: 0.35rem;
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
    }}
    .verite-pill {{
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
        padding: 0.15rem 0.5rem;
        border-radius: 999px;
        font-size: 0.75rem;
        background: rgba(220,182,95,0.1);
        color: {ACCENT_GOLD};
        border: 1px solid rgba(220,182,95,0.4);
    }}
    .verite-meta {{
        font-size: 0.8rem;
        color: {TEXT_MUTED};
        margin-top: 0.35rem;
    }}

    /* Chat messages */
    [data-testid="stChatMessage"] {{
        padding: clamp(0.75rem, 2vw, 1rem) 1rem;
        border-radius: 10px;
        border-left: 4px solid {MAROON};
        background: {MAROON_BG};
        max-width: 100%;
        box-shadow: 0 4px 14px rgba(0,0,0,0.04);
    }}
    [data-testid="stChatMessage"] div[data-testid="stMarkdownContainer"] {{
        font-family: 'Source Serif 4', Georgia, serif;
        font-size: clamp(0.9rem, 2vw, 1rem);
        line-height: 1.6;
        word-wrap: break-word;
    }}

    .stChatInput {{
        padding-bottom: 1rem;
        max-width: 100%;
    }}

    /* Sidebar */
    [data-testid="stSidebar"] > div:first-child {{
        background: linear-gradient(180deg, rgba(92,37,43,0.95), rgba(114,47,55,0.98));
        color: #fff;
    }}
    [data-testid="stSidebar"] h3, [data-testid="stSidebar"] p, [data-testid="stSidebar"] a {{
        color: #fff !important;
    }}
    [data-testid="stSidebar"] a {{
        text-decoration: none;
        border-bottom: 1px solid rgba(255,255,255,0.25);
        padding-bottom: 1px;
    }}
    [data-testid="stSidebar"] a:hover {{
        border-bottom-color: #fff;
    }}

    /* Buttons */
    .stButton > button {{
        background: {MAROON};
        color: white;
        border: none;
        border-radius: 999px;
        padding: 0.5rem 1.2rem;
        min-height: 2.5rem;
        font-weight: 500;
        font-size: 0.9rem;
        box-shadow: 0 5px 14px rgba(114,47,55,0.25);
        transition: transform 0.05s ease-out, box-shadow 0.05s ease-out, background 0.1s ease-out;
    }}
    .stButton > button:hover {{
        background: {MAROON_LIGHT};
        color: white;
        transform: translateY(-1px);
        box-shadow: 0 8px 20px rgba(114,47,55,0.35);
    }}
    .stButton > button:active {{
        transform: translateY(0);
        box-shadow: 0 4px 10px rgba(0,0,0,0.18);
    }}

    footer {{ visibility: hidden; }}

    @media (max-width: 640px) {{
        .main .block-container {{
            padding-left: 1rem;
            padding-right: 1rem;
            padding-top: 1rem;
            padding-bottom: 2rem;
        }}
        .verite-hero {{
            padding: 0.95rem 1.1rem;
        }}
    }}
</style>
""",
    unsafe_allow_html=True,
)

# ---------- Session state ----------
if "messages" not in st.session_state:
    st.session_state.messages = []
if "qa" not in st.session_state:
    st.session_state.qa = None
if "faiss_dir" not in st.session_state:
    st.session_state.faiss_dir = None
if "pub_loaded" not in st.session_state:
    st.session_state.pub_loaded = False

# ---------- Sidebar ----------
with st.sidebar:
    st.markdown("### About")
    st.markdown(
        "**Research Reports** — In-depth analyses providing comprehensive insights. "
        "Add a publication (PDF or link), then ask questions. Answers are based only on that document."
    )
    st.markdown("---")
    st.markdown("**Browse all reports**")
    st.markdown(
        "[Verité Research – Research Reports](https://www.veriteresearch.org/services-and-products/research-outputs/research-reports/)"
    )

# ---------- Header ----------
with st.container():
    st.markdown(
        """
        <div class="verite-hero">
            <div class="verite-hero-tagline">Verité Research · Research Reports</div>
            <div class="verite-hero-title">Ask questions directly from our publications</div>
            <div class="verite-hero-subtitle">
                Upload a report or load the latest publication, then explore it conversationally.
                Answers are grounded only in the selected document.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown('<p class="verite-brand">Research Q&A</p>', unsafe_allow_html=True)
st.markdown('<p class="main-title">Research Reports</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="main-subtitle">In-depth analyses providing comprehensive insights. Add a publication below, then ask questions about it.</p>',
    unsafe_allow_html=True,
)

api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
if not api_key:
    st.error("Set **GEMINI_API_KEY** or **GOOGLE_API_KEY** in your `.env` file.")
    st.stop()

# ---------- Publication input ----------
st.markdown("#### Provide your publication")
col1, col2 = st.columns([1, 1])
with col1:
    uploaded_file = st.file_uploader("Upload PDF", type=["pdf"], label_visibility="collapsed")
with col2:
    pdf_url = st.text_input(
        "Or paste PDF URL",
        placeholder="https://example.com/report.pdf",
        label_visibility="collapsed",
    )

# Buttons: Load from upload/URL, or Load latest Verité report
btn_col1, btn_col2, _ = st.columns([1, 1, 2])
with btn_col1:
    load_clicked = st.button("Load publication & build index")
with btn_col2:
    load_latest_clicked = st.button("Load latest Verité report")

if load_latest_clicked:
    with st.spinner("Fetching latest report from Verité Research…"):
        pdf_url_latest, report_title = get_latest_verite_report_pdf_url()
        if pdf_url_latest:
            st.session_state.latest_report_title = report_title
            pdf_bytes = get_pdf_bytes_from_input(url=pdf_url_latest)
            if pdf_bytes is not None:
                cache_key = hashlib.md5(pdf_bytes).hexdigest()
                faiss_dir = UPLOAD_CACHE / f"{cache_key}_faiss"
                if faiss_dir.exists():
                    with st.spinner("Loading cached index…"):
                        try:
                            vectordb = load_vector_db(faiss_dir)
                            st.session_state.qa = make_qa_chain(vectordb)
                            st.session_state.faiss_dir = str(faiss_dir)
                            st.session_state.pub_loaded = True
                            st.session_state.messages = []
                            st.success(f"Loaded: {report_title}")
                            st.rerun()
                        except Exception as e:
                            st.error(str(e))
                else:
                    with st.spinner("Building index (this may take a minute)…"):
                        try:
                            vectordb = build_faiss_from_pdf_bytes(pdf_bytes, faiss_dir)
                            st.session_state.qa = make_qa_chain(vectordb)
                            st.session_state.faiss_dir = str(faiss_dir)
                            st.session_state.pub_loaded = True
                            st.session_state.messages = []
                            st.session_state.latest_report_title = report_title
                            st.success(f"Loaded: {report_title}. Ask questions below.")
                            st.rerun()
                        except Exception as e:
                            st.error(str(e))
        else:
            st.warning("No PDF link found for the latest report. Try uploading the PDF or pasting its URL.")

if load_clicked:
    pdf_bytes = get_pdf_bytes_from_input(uploaded_file=uploaded_file, url=pdf_url)
    if pdf_bytes is None:
        st.warning("Upload a PDF file or enter a PDF URL, then click **Load publication & build index**.")
    else:
        cache_key = hashlib.md5(pdf_bytes).hexdigest()
        faiss_dir = UPLOAD_CACHE / f"{cache_key}_faiss"
        pdf_path = UPLOAD_CACHE / f"{cache_key}.pdf"

        if faiss_dir.exists():
            with st.spinner("Loading cached index…"):
                try:
                    vectordb = load_vector_db(faiss_dir)
                    st.session_state.qa = make_qa_chain(vectordb)
                    st.session_state.faiss_dir = str(faiss_dir)
                    st.session_state.pub_loaded = True
                    st.session_state.messages = []
                    st.success("Publication loaded from cache.")
                    st.rerun()
                except Exception as e:
                    st.error(str(e))
        else:
            if not pdf_path.exists():
                pdf_path.write_bytes(pdf_bytes)
            with st.spinner("Building index (this may take a minute)…"):
                try:
                    vectordb = build_faiss_from_pdf_bytes(pdf_bytes, faiss_dir)
                    st.session_state.qa = make_qa_chain(vectordb)
                    st.session_state.faiss_dir = str(faiss_dir)
                    st.session_state.pub_loaded = True
                    st.session_state.messages = []
                    st.success("Publication loaded. You can ask questions below.")
                    st.rerun()
                except Exception as e:
                    st.error(str(e))

# ---------- Chat (only when a publication is loaded) ----------
if not st.session_state.pub_loaded or st.session_state.qa is None:
    st.info("Upload a PDF, paste a PDF URL, or click **Load latest Verité report**. Then click **Load publication & build index** (or the latest report is loaded automatically).")
    st.stop()

# Chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Input
if prompt := st.chat_input("Ask a question about the publication…"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking…"):
            try:
                answer = st.session_state.qa(prompt)
                st.markdown(answer)
            except Exception as e:
                st.error(f"Error: {e}")
                answer = ""
    if answer:
        st.session_state.messages.append({"role": "assistant", "content": answer})
