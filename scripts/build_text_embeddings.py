import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from similarity.config import get_settings
from similarity.embeddings import build_text_embedding_steps, load_text_embeddings
from similarity.pipeline import Pipeline

if __name__ == "__main__":
    settings = get_settings()
    products = pd.read_parquet(settings.artifacts_dir / "products.parquet")
    state = Pipeline(build_text_embedding_steps(), settings).run(products)
    metadata = state.artifacts["text_embedding_metadata"]
    reloaded = load_text_embeddings(products, settings)
    print(f"model: {metadata['model_name']}")
    print(f"text column: {metadata['text_column']}")
    print(f"embedded {metadata['rows']} products, {metadata['dimensions']} dimensions, {state.metrics['text_embedding_seconds']} s")
    print(f"reloaded and verified against the table: {reloaded.shape}")
