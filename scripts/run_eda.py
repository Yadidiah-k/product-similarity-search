"""Run the EDA and write reports/eda_report.md.  Usage: python scripts/run_eda.py"""

from pathlib import Path

from similarity.data import load_raw
from similarity.eda import write_report

if __name__ == "__main__":
    out = write_report(load_raw(), Path("reports/eda_report.md"))
    print(f"Wrote {out}")
