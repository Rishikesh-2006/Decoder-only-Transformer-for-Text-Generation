"""All settings come from environment variables, so nothing is hardcoded."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # repo root (GPT-decoder/)

MODEL_BACKEND = os.getenv("MODEL_BACKEND", "stub")  # "stub" | "gpt"

MODEL_DIR = Path(os.getenv("MODEL_DIR", ROOT / "Model"))
DATASET_PATH = Path(os.getenv("DATASET_PATH", MODEL_DIR / "dataset" / "High Quality Dataset.csv"))
WEIGHTS_PATH = Path(os.getenv("WEIGHTS_PATH", MODEL_DIR / "saved weights" / "llm_weight_epoch25.path"))

# Must match how the checkpoint was trained (the tokenizer rebuilds the vocab from these rows).
TRAIN_ROWS = int(os.getenv("TRAIN_ROWS", "8834"))
MODEL_DIM = int(os.getenv("MODEL_DIM", "96"))
MODEL_HEADS = int(os.getenv("MODEL_HEADS", "16"))
MODEL_BLOCKS = int(os.getenv("MODEL_BLOCKS", "20"))

FRONTEND_DIR = Path(os.getenv("FRONTEND_DIR", ROOT / "Frontend"))
CORS_ORIGINS = os.getenv("CORS_ORIGINS", "*").split(",")
