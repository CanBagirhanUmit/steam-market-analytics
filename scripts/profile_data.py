"""Generate a compact schema & quality summary of raw Steam dataset file(s).

Run locally BEFORE starting Session 1 to summarize raw CSV/JSON schemas cleanly.

Usage:
    python scripts/profile_data.py
"""

from pathlib import Path
import pandas as pd

RAW_DIR = Path("data/raw")
OUT_FILE = Path("outputs/data_schema_summary.txt")


def main() -> None:
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    csv_files = sorted(RAW_DIR.glob("*.csv"))

    if not csv_files:
        print(f"[ERROR] No CSV files found in {RAW_DIR.resolve()}.")
        print("Download a Steam Games dataset CSV from Kaggle (e.g., Fronkon Games / Steam Games Dataset)")
        print("and place it inside data/raw/ before running this script.")
        return

    lines: list[str] = []
    lines.append(f"Steam Raw Data Schema Summary ({len(csv_files)} CSV file(s))")
    lines.append("=" * 72)

    for path in csv_files:
        df = pd.read_csv(path, low_memory=False)
        lines.append(f"\nFILE: {path.name}")
        lines.append(f"Shape: {df.shape[0]:,} rows x {df.shape[1]} cols")
        lines.append("Columns (name | dtype | null% | nunique | sample_non_null):")
        for col in df.columns:
            null_pct = df[col].isna().mean() * 100
            nunique = df[col].nunique(dropna=True)
            non_null = df[col].dropna()
            sample_val = str(non_null.iloc[0])[:60].replace("\n", " ") if len(non_null) else "ALL_NULL"
            lines.append(f"  - {col} | {df[col].dtype} | {null_pct:.2f}% null | {nunique:,} unique | e.g. {sample_val}")

        lines.append("\nDate & Numeric Quick Checks (if present):")
        for candidate in ["release_date", "Release date", "price", "Price", "positive", "Positive", "negative", "Negative"]:
            if candidate in df.columns:
                ser = df[candidate].dropna()
                if pd.api.types.is_numeric_dtype(ser):
                    q = ser.quantile([0.0, 0.25, 0.5, 0.75, 0.95, 1.0]).to_dict()
                    q_str = ", ".join(f"p{int(k*100)}={v:.2f}" for k, v in q.items())
                    lines.append(f"  - {candidate}: {q_str}")
                else:
                    lines.append(f"  - {candidate}: min_raw={ser.astype(str).min()[:30]}, max_raw={ser.astype(str).max()[:30]}")

    report = "\n".join(lines) + "\n"
    OUT_FILE.write_text(report, encoding="utf-8")
    print(f"[OK] Wrote schema summary ({len(lines)} lines) to {OUT_FILE}")


if __name__ == "__main__":
    main()
