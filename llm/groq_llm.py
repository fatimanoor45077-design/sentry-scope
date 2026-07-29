import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_groq import ChatGroq

# Find the project root
BASE_DIR = Path(__file__).resolve().parent.parent

# Load .env explicitly
load_dotenv(BASE_DIR / ".env")

print("Looking for:", BASE_DIR / ".env")
print("API KEY:", os.getenv("GROQ_API_KEY"))

llm = ChatGroq(
    api_key=os.getenv("GROQ_API_KEY"),
    model="llama-3.3-70b-versatile",
    temperature=0
)
