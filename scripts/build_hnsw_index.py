import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from similarity.ann_index import build_hnsw_metadata, build_search_hnsw_index, save_hnsw_artifacts
from similarity.config import get_settings
from similarity.embeddings import hash_product_ids, load_text_embeddings

if __name__ == "__main__":
    settings = get_settings()
    products = pd.read_parquet(settings.artifacts_dir / settings.products_table_file)
    vectors = load_text_embeddings(products, settings)
    started = time.perf_counter()
    index = build_search_hnsw_index(vectors, settings)
    seconds = time.perf_counter() - started
    metadata = build_hnsw_metadata(hash_product_ids(products["product_id"]), vectors, settings)
    index_path, metadata_path = save_hnsw_artifacts(index, metadata, settings)
    print(f"built HNSW over {metadata['rows']} products in {seconds:.1f} s -> {index_path} ({index_path.stat().st_size / 1e6:.1f} MB)")
