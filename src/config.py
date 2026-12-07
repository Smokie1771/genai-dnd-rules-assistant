"""Shared settings. Every level reads the same values, so a level differs from the
previous one by exactly one change (retrieval, then tools, then reranking)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW_PDF = DATA / "raw" / "SRD_CC_v5.1.pdf"
CHUNKS = DATA / "chunks.jsonl"
INDEX_DIR = DATA / "index"
CHARACTERS = DATA / "characters.json"
TESTSET = DATA / "testset.jsonl"
RUNS = ROOT / "runs"
RESULTS_CSV = ROOT / "results.csv"

# LLM (local, through Ollama). Same model and same sampling at every level.
OLLAMA_URL = "http://localhost:11434"
LLM_MODEL = "qwen2.5:7b"          # Qwen2.5-7B-Instruct, Q4_K_M, Apache 2.0
TEMPERATURE = 0.7          # > 0 so that pass^3 over three trials is meaningful
NUM_CTX = 8192
MAX_TOKENS = 600
TRIAL_SEEDS = [11, 22, 33]  # fixed before any run; one trial per seed

# Retrieval
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
TOP_K = 5                 # passages given to the LLM
CANDIDATES = 20           # candidates fused by RRF (and reranked at level 3)
RRF_K = 60

# Agent
MAX_STEPS = 6             # tool rounds before the agent must answer
