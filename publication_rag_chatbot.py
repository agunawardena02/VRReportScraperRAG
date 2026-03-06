import os
import pathlib

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

DATA_DIR = pathlib.Path("data")
FAISS_DIR = DATA_DIR / "faiss_publication"

# Must match the model used in publication_rag_index.py
EMBED_MODEL = "gemini-embedding-001"
# Use a model that works with your API key; try gemini-2.5-flash or gemini-1.5-flash-latest
CHAT_MODEL = "gemini-2.5-flash"


def load_vector_db() -> FAISS:
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    embeddings = GoogleGenerativeAIEmbeddings(model=EMBED_MODEL, google_api_key=api_key)
    vectordb = FAISS.load_local(
        str(FAISS_DIR),
        embeddings,
        allow_dangerous_deserialization=True,
    )
    return vectordb


def make_chain(vectordb: FAISS):
    retriever = vectordb.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4},
    )

    system_prompt = """
You are an assistant that answers questions strictly based on the given publication.
If the answer is not clearly supported by the context, say you don't know or that the
publication does not specify.

When answering:
- Be concise.
- Cite short quotes or section summaries from the context when helpful.
"""

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            (
                "human",
                "Context from publication:\n{context}\n\n"
                "User question: {question}",
            ),
        ]
    )

    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    llm = ChatGoogleGenerativeAI(model=CHAT_MODEL, temperature=0.1, google_api_key=api_key)

    def run(question: str) -> str:
        docs = retriever.invoke(question)
        context = "\n\n---\n\n".join(d.page_content for d in docs)
        messages = prompt.format_messages(context=context, question=question)
        resp = llm.invoke(messages)
        return resp.content

    return run


def main() -> None:
    if not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
        raise SystemExit("Set GEMINI_API_KEY or GOOGLE_API_KEY in your environment or .env file")

    if not FAISS_DIR.exists():
        raise SystemExit(
            f"Vector DB dir {FAISS_DIR} not found. "
            "Run publication_rag_index.py first."
        )

    vectordb = load_vector_db()
    qa = make_chain(vectordb)

    print("Publication RAG chatbot. Type 'exit' to quit.\n")
    while True:
        try:
            q = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break

        if not q:
            continue
        if q.lower() in {"exit", "quit"}:
            print("Bye.")
            break

        answer = qa(q)
        print(f"\nBot: {answer}\n")


if __name__ == "__main__":
    main()

