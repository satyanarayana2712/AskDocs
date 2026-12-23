#!/usr/bin/env python
"""Generate a broken.csv from a clean CSV for demo/testing purposes."""
import sys
import pandas as pd
import numpy as np
from pathlib import Path


def break_csv(input_path: str, output_path: str):
    """Create a 'broken' version of a clean CSV."""
    df = pd.read_csv(input_path, dtype=str)

    # Make a copy to break
    df_broken = df.copy()

    # 1. Introduce typos in string columns
    for col in df_broken.columns:
        if df_broken[col].dtype == object:
            # Randomly replace some values with typos
            mask = np.random.choice([True, False], size=len(df_broken), p=[0.1, 0.9])
            df_broken.loc[mask, col] = df_broken.loc[mask, col].astype(str) + " typo"

    # 2. Introduce bad dates
    date_cols = [c for c in df_broken.columns if "date" in c.lower()]
    for col in date_cols:
        mask = np.random.choice([True, False], size=len(df_broken), p=[0.15, 0.85])
        df_broken.loc[mask, col] = "not-a-date"

    # 3. Introduce bad numbers (strings in numeric columns)
    num_cols = [c for c in df_broken.columns if c.lower() in ("sales", "quantity")]
    for col in num_cols:
        mask = np.random.choice([True, False], size=len(df_broken), p=[0.1, 0.9])
        df_broken.loc[mask, col] = "N/A"

    # 4. Add duplicate rows
    if len(df_broken) > 5:
        dup_rows = df_broken.sample(n=3, random_state=42)
        df_broken = pd.concat([df_broken, dup_rows], ignore_index=True)

    # 5. Add extreme outliers (anomalies)
    for col in num_cols:
        if len(df_broken) > 0:
            max_val = df_broken[col].max()
            df_broken.loc[len(df_broken)] = {c: (max_val * 100 if c == col else np.nan) for c in df_broken.columns}

    df_broken.to_csv(output_path, index=False)
    print(f"Broken CSV saved to {output_path} ({len(df_broken)} rows)")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python broken_generator.py <input_csv> <output_csv>")
        sys.exit(1)
    break_csv(sys.argv[1], sys.argv[2])