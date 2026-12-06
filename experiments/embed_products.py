import time
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
PRODUCTS_PATH = Path("artifacts/products.parquet")
EMBEDDINGS_PATH = Path("artifacts/text_embeddings.npy")


def encode_texts(texts: list[str]) -> np.ndarray:
    model = SentenceTransformer(MODEL_NAME, device="cpu")
    vectors = model.encode(texts, batch_size=128, normalize_embeddings=True, show_progress_bar=False)
    return vectors.astype(np.float32)


def main() -> None:
    products = pd.read_parquet(PRODUCTS_PATH)
    started = time.perf_counter()
    vectors = encode_texts(products["text"].tolist())
    seconds = time.perf_counter() - started
    np.save(EMBEDDINGS_PATH, vectors)
    print(f"encoded {vectors.shape} in {seconds:.1f} seconds")


if __name__ == "__main__":
    main()
