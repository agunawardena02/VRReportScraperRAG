"""
Streamlit UI for the publication RAG chatbot.
User can upload a PDF, paste a PDF URL, or load the latest Verité report.
Run: streamlit run rag_chatbot_ui.py
"""
import hashlib
import os
import pathlib
import tempfile
from typing import Optional

import requests
import streamlit as st
from bs4 import BeautifulSoup
from dotenv import load_dotenv

from app_config import require_api_key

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


def guess_mime_type(filename: str) -> str:
    name = (filename or "").lower()
    if name.endswith(".png"):
        return "image/png"
    if name.endswith(".webp"):
        return "image/webp"
    return "image/jpeg"


def ocr_image_bytes_with_gemini(image_bytes: bytes, mime_type: str) -> str:
    """
    OCR / extract text from an image using Gemini multimodal.
    This avoids system OCR dependencies (tesseract) so it works on Streamlit Cloud.
    """
    from google import genai
    from google.genai import types

    api_key = require_api_key()
    client = genai.Client(api_key=api_key)
    prompt = (
        "Extract all readable text from this image. "
        "Return plain text only (no markdown). "
        "Preserve headings and paragraph breaks where possible."
    )
    resp = client.models.generate_content(
        model=CHAT_MODEL,
        contents=[
            types.Part.from_text(text=prompt),
            types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
        ],
    )
    return (getattr(resp, "text", None) or "").strip()


def docs_from_upload_bytes(file_bytes: bytes, filename: str):
    """
    Convert an uploaded file into a list of LangChain Documents.
    Supported: PDF, DOCX, XLSX/XLS, images (PNG/JPG/JPEG/WEBP).
    """
    from langchain_core.documents import Document

    name = (filename or "").lower()

    # PDF
    if name.endswith(".pdf"):
        from langchain_community.document_loaders import PyPDFLoader

        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
            f.write(file_bytes)
            tmp_path = f.name
        try:
            docs = PyPDFLoader(tmp_path).load()
        finally:
            os.unlink(tmp_path)
        return docs

    # DOCX
    if name.endswith(".docx"):
        import docx

        with tempfile.NamedTemporaryFile(suffix=".docx", delete=False) as f:
            f.write(file_bytes)
            tmp_path = f.name
        try:
            d = docx.Document(tmp_path)
            text = "\n".join(p.text for p in d.paragraphs if p.text and p.text.strip())
        finally:
            os.unlink(tmp_path)
        return [Document(page_content=text, metadata={"source": filename, "type": "docx"})]

    # Excel
    if name.endswith(".xlsx") or name.endswith(".xls"):
        import pandas as pd

        with tempfile.NamedTemporaryFile(suffix=pathlib.Path(name).suffix, delete=False) as f:
            f.write(file_bytes)
            tmp_path = f.name
        try:
            xls = pd.ExcelFile(tmp_path)
            parts: list[str] = []
            for sheet in xls.sheet_names:
                df = xls.parse(sheet)
                # Keep it compact but readable.
                parts.append(f"Sheet: {sheet}\n{df.to_string(index=False)}")
            text = "\n\n".join(parts).strip()
        finally:
            os.unlink(tmp_path)
        return [Document(page_content=text, metadata={"source": filename, "type": "excel"})]

    # Images
    if name.endswith((".png", ".jpg", ".jpeg", ".webp")):
        mime = guess_mime_type(name)
        text = ocr_image_bytes_with_gemini(file_bytes, mime_type=mime)
        return [Document(page_content=text, metadata={"source": filename, "type": "image_ocr"})]

    raise RuntimeError("Unsupported file type. Upload PDF, DOCX, XLSX, or an image (PNG/JPG/WEBP).")


def is_verite_research_report(text_sample: str) -> bool:
    """
    Use Gemini to classify whether the document excerpt is a Verité Research publication.
    Returns True only if the model is confident it is a Verité Research report.
    """
    from langchain_core.messages import HumanMessage
    from langchain_google_genai import ChatGoogleGenerativeAI

    # Cap input to avoid token limits (~12k chars ≈ first several pages)
    sample = (text_sample or "")[:12_000].strip()
    if not sample:
        return False

    api_key = require_api_key()
    llm = ChatGoogleGenerativeAI(
        model=CHAT_MODEL,
        temperature=0,
        google_api_key=api_key,
    )
    prompt = """You are a document classifier. Verité Research (veriteresearch.org) is an independent, Colombo-based research organization that publishes research reports.

Given the following excerpt from a PDF (e.g. title page, abstract, intro), determine: Is this document a research report or publication authored/published by Verité Research?

Consider: author attribution, publisher name, logos, "Verité Research", "Verite Research", institutional affiliation, or clear branding. If it is from another think-tank, university, or publisher, say NO.

Reply with exactly one word: YES or NO."""
    try:
        msg = HumanMessage(content=f"{prompt}\n\n---\n\nExcerpt:\n\n{sample}")
        response = llm.invoke([msg])
        answer = (response.content or "").strip().upper()
        return answer.startswith("YES")
    except Exception:
        return False


def infer_publication_title_from_docs(docs) -> str:
    """
    Heuristically infer a publication title from the first few pages of the PDF.
    This is deliberately simple to avoid extra LLM calls.
    """
    lines: list[str] = []
    for d in docs[:3]:
        for line in d.page_content.splitlines():
            line = line.strip()
            if not line:
                continue
            lines.append(line)

    # Candidate lines: reasonably long, not obvious boilerplate.
    candidates = [l for l in lines if len(l) > 10]
    if not candidates:
        return ""

    lowered = [l.lower() for l in candidates]

    def is_bad(idx: int) -> bool:
        l = lowered[idx]
        return any(
            key in l
            for key in [
                "verité research",
                "verite research",
                "www.",
                "copyright",
                "©",
                "page ",
            ]
        )

    filtered_indices = [i for i in range(len(candidates)) if not is_bad(i)]
    if filtered_indices:
        filtered = [candidates[i] for i in filtered_indices]
    else:
        filtered = candidates

    # Choose the shortest remaining line as a rough title guess.
    return min(filtered, key=len) if filtered else ""


def ai_extract_publication_title(text_sample: str) -> str:
    """
    Use Gemini to extract the publication title from an excerpt (typically first pages).
    Returns "" if it can't confidently extract a title.
    """
    from langchain_core.messages import HumanMessage
    from langchain_google_genai import ChatGoogleGenerativeAI

    sample = (text_sample or "")[:18_000].strip()
    if not sample:
        return ""

    api_key = require_api_key()
    llm = ChatGoogleGenerativeAI(model=CHAT_MODEL, temperature=0, google_api_key=api_key)
    prompt = """Extract the publication/report title from the excerpt below.

Rules:
- Output ONLY the title text (no quotes, no markdown).
- Do NOT output publisher/organization names unless they are part of the title.
- If you cannot confidently find a title, output exactly: UNKNOWN
"""
    try:
        msg = HumanMessage(content=f"{prompt}\n\n---\n\nExcerpt:\n\n{sample}")
        resp = llm.invoke([msg])
        title = (resp.content or "").strip()
        if not title or title.upper() == "UNKNOWN":
            return ""
        # Avoid obvious non-titles.
        if len(title) < 6:
            return ""
        return title
    except Exception:
        return ""


def extract_title_from_pdf_bytes(pdf_bytes: bytes) -> str:
    """Parse PDF bytes and extract a publication title (AI-first, heuristic fallback)."""
    from langchain_community.document_loaders import PyPDFLoader

    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
        f.write(pdf_bytes)
        tmp_path = f.name
    try:
        docs = PyPDFLoader(tmp_path).load()
    finally:
        os.unlink(tmp_path)

    if not docs:
        return ""

    first_pages = " \n".join(d.page_content for d in docs[:5])
    return ai_extract_publication_title(first_pages) or infer_publication_title_from_docs(docs)


def build_faiss_from_docs(docs, faiss_dir: pathlib.Path) -> "FAISS":
    """Chunk, embed with Gemini, build and save FAISS. Returns the vector store."""
    from langchain_community.vectorstores import FAISS
    from langchain_google_genai import GoogleGenerativeAIEmbeddings
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    api_key = require_api_key()
    embeddings = GoogleGenerativeAIEmbeddings(model=EMBED_MODEL, google_api_key=api_key)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1200,
        chunk_overlap=150,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    if not docs:
        raise RuntimeError("No text could be extracted from the document.")

    # AI check: ensure this is a Verité Research publication (not hardcoded string match).
    head_pages = " ".join(d.page_content for d in docs[:8])
    if not is_verite_research_report(head_pages):
        raise RuntimeError(
            "This chatbot is restricted to **Verité Research** research reports. "
            "The document does not appear to be a Verité Research publication."
        )

    chunks = splitter.split_documents(docs)
    faiss_dir.mkdir(parents=True, exist_ok=True)
    vectordb = FAISS.from_documents(documents=chunks, embedding=embeddings)
    vectordb.save_local(str(faiss_dir))
    return vectordb


def load_vector_db(faiss_dir: pathlib.Path):
    from langchain_community.vectorstores import FAISS
    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    api_key = require_api_key()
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

    /* Force readable text color in main content, regardless of theme */
    .main, .main * {{
        color: #111111;
    }}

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
        color: #111111;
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
        color: #111111;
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
if "loaded_title" not in st.session_state:
    st.session_state.loaded_title = None
if "loaded_source" not in st.session_state:
    st.session_state.loaded_source = None
if "loaded_url" not in st.session_state:
    st.session_state.loaded_url = None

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

require_api_key()

# ---------- Publication input ----------
st.markdown("#### Provide your publication")
col1, col2 = st.columns([1, 1])
with col1:
    uploaded_file = st.file_uploader(
        "Upload file",
        type=["pdf", "docx", "xlsx", "xls", "png", "jpg", "jpeg", "webp"],
        label_visibility="collapsed",
    )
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
            st.session_state.loaded_title = report_title or "Latest Verité Research report"
            st.session_state.loaded_source = "latest"
            st.session_state.loaded_url = pdf_url_latest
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
                            docs = docs_from_upload_bytes(pdf_bytes, filename="latest.pdf")
                            vectordb = build_faiss_from_docs(docs, faiss_dir)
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
    # URL input is restricted to PDFs hosted on veriteresearch.org (see get_pdf_bytes_from_input).
    file_bytes = get_pdf_bytes_from_input(uploaded_file=uploaded_file, url=pdf_url)
    if file_bytes is None:
        st.warning("Upload a file (PDF/DOCX/XLSX/Image) or enter a PDF URL, then click **Load publication & build index**.")
    else:
        # Store a nice label for the loaded document (shown above the chat).
        if uploaded_file is not None:
            st.session_state.loaded_source = "upload"
            st.session_state.loaded_url = None
        elif pdf_url and pdf_url.strip():
            st.session_state.loaded_source = "url"
            st.session_state.loaded_url = pdf_url.strip()
        else:
            st.session_state.loaded_source = "unknown"
            st.session_state.loaded_url = None

        filename_for_loader = (
            uploaded_file.name
            if uploaded_file is not None
            else (pathlib.Path(pdf_url.strip()).name if pdf_url and pdf_url.strip() else "document.pdf")
        )

        # Extract actual publication title (works even when FAISS is cached).
        with st.spinner("Reading publication title…"):
            docs_for_title = docs_from_upload_bytes(file_bytes, filename=filename_for_loader)
            sample = " \n".join(d.page_content for d in docs_for_title[:5])
            title = ai_extract_publication_title(sample) or infer_publication_title_from_docs(docs_for_title)
            st.session_state.loaded_title = title or "Publication"

        cache_key = hashlib.md5(file_bytes + filename_for_loader.encode("utf-8")).hexdigest()
        faiss_dir = UPLOAD_CACHE / f"{cache_key}_faiss"
        pdf_path = UPLOAD_CACHE / f"{cache_key}{pathlib.Path(filename_for_loader).suffix or '.bin'}"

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
                pdf_path.write_bytes(file_bytes)
            with st.spinner("Building index (this may take a minute)…"):
                try:
                    docs = docs_from_upload_bytes(file_bytes, filename=filename_for_loader)
                    vectordb = build_faiss_from_docs(docs, faiss_dir)
                    st.session_state.qa = make_qa_chain(vectordb)
                    st.session_state.faiss_dir = str(faiss_dir)
                    st.session_state.pub_loaded = True
                    st.session_state.messages = []
                    st.success("Publication loaded. You can ask questions below.")
                    st.rerun()
                except Exception as e:
                    st.error(str(e))

# ---------- Loaded publication (persistent display) ----------
if st.session_state.get("pub_loaded") and st.session_state.get("qa") is not None:
    title = st.session_state.get("loaded_title") or "Publication loaded"
    st.markdown('<p class="verite-card-header">Loaded publication</p>', unsafe_allow_html=True)
    st.markdown(f'<p style="font-weight:600; color:#111111;">{title}</p>', unsafe_allow_html=True)
    if st.session_state.get("loaded_url"):
        st.markdown(
            f'<a href="{st.session_state.loaded_url}" target="_blank" style="color:{MAROON}; text-decoration:underline;">Open source link</a>',
            unsafe_allow_html=True,
        )
    st.markdown("---")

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
