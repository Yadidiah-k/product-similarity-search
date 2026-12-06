import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from similarity.pipeline import render_pipeline_report, run_normalization_pipeline, save_pipeline_outputs

if __name__ == "__main__":
    result = run_normalization_pipeline()
    table_path, report_path = save_pipeline_outputs(result)
    print(render_pipeline_report(result))
    print(f"Wrote {table_path} ({len(result.products)} rows, {result.products.shape[1]} columns) and {report_path}")
