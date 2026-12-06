import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

OUTPUT_DIR = Path("artifacts/experiments")
VARIANTS = {
    "minilm_text": ("sentence-transformers/all-MiniLM-L6-v2", "text"),
    "minilm_text_clean": ("sentence-transformers/all-MiniLM-L6-v2", "text_clean"),
    "bge_small_text": ("BAAI/bge-small-en-v1.5", "text"),
    "mpnet_text": ("sentence-transformers/all-mpnet-base-v2", "text"),
}


def encode_texts(model_name: str, texts: list[str]) -> np.ndarray:
    model = SentenceTransformer(model_name, device="cpu")
    vectors = model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    return vectors.astype(np.float32)


def embed_variant(products: pd.DataFrame, name: str) -> dict:
    model_name, column = VARIANTS[name]
    started = time.perf_counter()
    vectors = encode_texts(model_name, products[column].tolist())
    seconds = time.perf_counter() - started
    path = OUTPUT_DIR / f"{name}.npy"
    np.save(path, vectors)
    return {"name": name, "seconds": round(seconds, 1), "dim": vectors.shape[1], "mb": round(path.stat().st_size / 1e6, 1)}


def main() -> None:
    products = pd.read_parquet("artifacts/products.parquet")
    for name in sys.argv[1:] or VARIANTS:
        result = embed_variant(products, name)
        print(json.dumps(result), flush=True)
        with open(OUTPUT_DIR / "timings.jsonl", "a") as handle:
            handle.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
