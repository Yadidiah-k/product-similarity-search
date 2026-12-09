import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from similarity.config import get_settings
from similarity.embeddings import embed_products, save_text_embeddings
from similarity.products import load_and_prepare_products, save_products


def run_step(description: str, step):
    started = time.perf_counter()
    result = step()
    print(f"{description}: {time.perf_counter() - started:.1f} s", flush=True)
    return result


def main() -> None:
    settings = get_settings()
    products = run_step("Prepared products", lambda: load_and_prepare_products(settings=settings))
    run_step(f"Saved {len(products):,} products", lambda: save_products(products, settings))
    vectors, description = run_step("Embedded product text", lambda: embed_products(products, settings))
    run_step(f"Saved {vectors.shape[0]:,} x {vectors.shape[1]} text vectors", lambda: save_text_embeddings(vectors, description, settings))


if __name__ == "__main__":
    main()
