import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from similarity.config import get_settings
from similarity.eda import to_markdown
from similarity.label_review import build_label_review_steps
from similarity.pipeline import Pipeline

if __name__ == "__main__":
    settings = get_settings()
    table_path = settings.artifacts_dir / settings.products_table_file
    products = pd.read_parquet(table_path)
    embeddings = np.load(settings.artifacts_dir / "text_embeddings.npy")
    state = Pipeline(build_label_review_steps(), settings).run(products, {"text_embeddings": embeddings})
    state.table.to_parquet(table_path, index=False)

    table = state.table
    reasons = table["label_suspect_reason"].value_counts(dropna=True).rename_axis("reason").reset_index(name="rows")
    summary = pd.DataFrame(
        [
            ("rows", len(table)),
            ("rows flagged as suspect", int(table["label_suspect"].sum())),
            ("share flagged (%)", round(100 * table["label_suspect"].mean(), 2)),
            ("estimated reliability of a flagged row's category label", round(state.metrics["suspect_label_reliability"], 3)),
            ("95% bootstrap interval, low", round(state.metrics["suspect_label_reliability_low"], 3)),
            ("95% bootstrap interval, high", round(state.metrics["suspect_label_reliability_high"], 3)),
        ],
        columns=["metric", "value"],
    )
    examples = table[table["label_suspect"]].sample(15, random_state=0)[["name", "child_category", "browsenode_filled", "label_suspect_reason"]]
    report = "\n\n".join(
        ["# Label review", to_markdown(summary), to_markdown(reasons), "Sample of flagged rows", to_markdown(examples)]
    )
    Path("reports/label_review_report.md").write_text(report, encoding="utf-8")
    print(report)
