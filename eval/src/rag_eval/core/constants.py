from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[3] / "data"
MANIFEST_PATH = DATA_DIR / "corpus.json"
PARSED_DIR = DATA_DIR / "parsed"
GOLDEN_PATH = DATA_DIR / "golden.json"
ANSWERS_DIR = DATA_DIR / "answers"
VERDICTS_DIR = DATA_DIR / "verdicts"

# Выбраны по метрикам поиска, на них проверяем ответы.
MAIN_PARSER = "mineru"
MAIN_CHUNKER = "paragraphs"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
MIN_CHUNK_SIZE = 200
MAX_CHUNK_SIZE = 7500  # search принимает до 8000 символов

LLM_GATEWAY_URL = "http://127.0.0.1:8001"
EMBEDDING_MODEL = "routerai/qwen/qwen3-embedding-8b"
EMBEDDING_BATCH_SIZE = 32
EMBEDDING_WORKERS = 32

SEARCH_URL = "http://127.0.0.1:8002"
INDEX_WORKERS = 32
INDEX_ATTEMPTS = 3
SEARCH_WORKERS = 16  # при 32 запросах сразу реранкер просит подождать 10 секунд
SEARCH_TOP_K = 50
SEARCH_VARIANTS = {
    "dense": {"mode": "dense", "rerank": False},
    "bm25": {"mode": "bm25", "rerank": False},
    "hybrid": {"mode": "hybrid", "rerank": False},
    "hybrid+rerank": {"mode": "hybrid", "rerank": True},
}
CONTEXT_CHARS = 5000

BACKEND_URL = "http://127.0.0.1:8000"
ANSWER_WORKERS = 8

JUDGE_MODEL = "openai/gpt-6.1-terra"
JUDGE_WORKERS = 8
