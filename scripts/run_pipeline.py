import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from similarity.normalization_steps import run_normalization_pipeline
from similarity.pipeline_report import render_pipeline_report, save_pipeline_outputs

if __name__ == "__main__":
    state = run_normalization_pipeline()
    table_path, report_path = save_pipeline_outputs(state)
    print(render_pipeline_report(state))
    print(f"Wrote {table_path} ({len(state.table)} rows, {state.table.shape[1]} columns) and {report_path}")
