"""List Gemini models available for your API key. Run: python list_gemini_models.py"""
import os
from dotenv import load_dotenv
load_dotenv()

api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
if not api_key:
    print("Set GEMINI_API_KEY or GOOGLE_API_KEY in .env")
    exit(1)

from google import genai
from google.genai import types

client = genai.Client(api_key=api_key)
print("Available models (use one as CHAT_MODEL in publication_rag_chatbot.py):\n")
for m in client.models.list():
    name = getattr(m, "name", None) or str(m).split("name=")[1].split(",")[0].strip('"') if "name=" in str(m) else m
    print(name)
