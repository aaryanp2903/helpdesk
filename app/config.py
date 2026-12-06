import os
from dotenv import load_dotenv

load_dotenv()

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
LLM_MODEL = os.getenv("LLM_MODEL", "claude-haiku-5-5")
STT_MODEL = "whisper-large-v3-turbo"
EMBED_MODEL = "intfloat/multilingual-e5-small"
TTS_VOICE = "hi-IN-SwaraNeural"

TOP_K = 4
# Dense-similarity gate for "I don't know". Tune it with eval/run_eval.py
MIN_SCORE = float(os.getenv("MIN_SCORE", "0.80"))

DOCS_DIR = "docs"
INDEX_DIR = "index"
LOG_FILE = "logs.jsonl"

IDK_TEXT = ("Mujhe college ke documents mein iska jawab nahi mila. "
            "Please office se confirm kar lijiye.")