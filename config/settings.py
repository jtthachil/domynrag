import os
from dotenv import load_dotenv
import streamlit as st

load_dotenv()

#GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
#print(GOOGLE_API_KEY)
GOOGLE_API_KEY = (
    st.secrets.get("GOOGLE_API_KEY") if hasattr(st, "secrets") else os.getenv("GOOGLE_API_KEY")
)
if not GOOGLE_API_KEY:
    print("Warning: GOOGLE_API_KEY not found in environment variables or Streamlit secrets.")

# Get the Gemini Model Name from environment variables, with a default
#GEMINI_MODEL_NAME = os.getenv("GEMINI_MODEL_NAME", "gemini-2.0-flash")
GEMINI_MODEL_NAME = (
    st.secrets.get("GEMINI_MODEL_NAME") if hasattr(st, "secrets") else os.getenv("GEMINI_MODEL_NAME", "gemini-1.5-flash")
)

# Data directory (defaults to provided absolute path; override via env or secrets)
DEFAULT_DATA_DIR = "/Users/josephthomasthachil/Desktop/Joseph/Domyn/DomynRAGKG/SEC-10-K-FILTERED"
DATA_DIR = (
    st.secrets.get("DATA_DIR") if hasattr(st, "secrets") and "DATA_DIR" in st.secrets else os.getenv("DATA_DIR", DEFAULT_DATA_DIR)
)

# Azure OpenAI Configuration
AZURE_OPENAI_ENDPOINT = (
    st.secrets.get("AZURE_OPENAI_ENDPOINT") if hasattr(st, "secrets") and "AZURE_OPENAI_ENDPOINT" in st.secrets else os.getenv("AZURE_OPENAI_ENDPOINT")
)
AZURE_OPENAI_API_KEY = (
    st.secrets.get("AZURE_OPENAI_API_KEY") if hasattr(st, "secrets") and "AZURE_OPENAI_API_KEY" in st.secrets else os.getenv("AZURE_OPENAI_API_KEY")
)
# API Versions - o1 requires preview, others use stable
AZURE_OPENAI_API_VERSION = (
    st.secrets.get("AZURE_OPENAI_API_VERSION") if hasattr(st, "secrets") and "AZURE_OPENAI_API_VERSION" in st.secrets else os.getenv("AZURE_OPENAI_API_VERSION", "2024-02-01")
)
AZURE_OPENAI_API_VERSION_O1 = (
    st.secrets.get("AZURE_OPENAI_API_VERSION_O1") if hasattr(st, "secrets") and "AZURE_OPENAI_API_VERSION_O1" in st.secrets else os.getenv("AZURE_OPENAI_API_VERSION_O1", "2024-12-01-preview")
)

# Model Deployment Names
QA_MODEL = (
    st.secrets.get("QA_MODEL") if hasattr(st, "secrets") and "QA_MODEL" in st.secrets else os.getenv("QA_MODEL", "gpt-4o")
)
EVAL_MODEL = (
    st.secrets.get("EVAL_MODEL") if hasattr(st, "secrets") and "EVAL_MODEL" in st.secrets else os.getenv("EVAL_MODEL", "o1")
)
BULK_MODEL = (
    st.secrets.get("BULK_MODEL") if hasattr(st, "secrets") and "BULK_MODEL" in st.secrets else os.getenv("BULK_MODEL", "gpt-4o-mini")
)
EMBEDDING_MODEL = (
    st.secrets.get("EMBEDDING_MODEL") if hasattr(st, "secrets") and "EMBEDDING_MODEL" in st.secrets else os.getenv("EMBEDDING_MODEL", "text-embedding-3-large")
)

# Optional Neo4j configuration (Community edition is free)
NEO4J_BOLT_URI = (
    st.secrets.get("NEO4J_BOLT_URI") if hasattr(st, "secrets") and "NEO4J_BOLT_URI" in st.secrets else os.getenv("NEO4J_BOLT_URI")
)
NEO4J_USER = (
    st.secrets.get("NEO4J_USER") if hasattr(st, "secrets") and "NEO4J_USER" in st.secrets else os.getenv("NEO4J_USER")
)
NEO4J_PASSWORD = (
    st.secrets.get("NEO4J_PASSWORD") if hasattr(st, "secrets") and "NEO4J_PASSWORD" in st.secrets else os.getenv("NEO4J_PASSWORD")
)
