import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from similarity.config import get_settings
from similarity.embeddings import embed_products, save_text_embeddings
from similarity.images import PHOTO_OK, build_image_vectors
from similarity.index import build_text_index, describe_index, save_text_index
from similarity.products import load_and_prepare_products, save_products


def run_step(description: str, step):
    started = time.perf_counter()
    result = step()
    print(f"{description}: {time.perf_counter() - started:.1f} s", flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Build every file the search service needs.")
    parser.add_argument("--with-images", action="store_true", help="also download product photos and embed them with CLIP (slow)")
    arguments = parser.parse_args()
    settings = get_settings()
    products = run_step("Prepared products", lambda: load_and_prepare_products(settings=settings))
    run_step(f"Saved {len(products):,} products", lambda: save_products(products, settings))
    vectors, description = run_step("Embedded product text", lambda: embed_products(products, settings))
    run_step(f"Saved {vectors.shape[0]:,} x {vectors.shape[1]} text vectors", lambda: save_text_embeddings(vectors, description, settings))
    index = run_step("Built HNSW search index", lambda: build_text_index(vectors, settings))
    run_step("Saved search index", lambda: save_text_index(index, describe_index(products, vectors, settings), settings))
    if arguments.with_images:
        manifest = run_step("Downloaded and embedded photos", lambda: build_image_vectors(products, settings))
        print(f"Photos embedded: {int((manifest['status'] == PHOTO_OK).sum()):,} of {len(manifest):,}")


if __name__ == "__main__":
    main()
