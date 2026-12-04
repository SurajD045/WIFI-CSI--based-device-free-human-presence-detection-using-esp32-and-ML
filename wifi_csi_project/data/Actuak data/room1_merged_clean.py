
import pandas as pd
from pathlib import Path

# Find the folder containing this Python script
folder = Path(__file__).resolve().parent

input_file = folder / "room1_merged.csv"
output_file = folder / "room1_merged_clean.csv"

if not input_file.exists():
    raise FileNotFoundError(
        f"Cannot find: {input_file}\n"
        "Check that room1_merged.csv exists in this folder."
    )

df = pd.read_csv(input_file)

print("Original rows:", len(df))
print("Original columns:", df.columns.tolist())

# Drop len only if every value is zero
if "len" in df.columns:
    lengths = pd.to_numeric(df["len"], errors="coerce")
    if lengths.notna().all() and (lengths == 0).all():
        df = df.drop(columns=["len"])
        print("Removed the all-zero len column.")
    else:
        print("Kept len because its values are not all zero.")

df.to_csv(output_file, index=False)

print("\nCleaned dataset created successfully!")
print("Rows:", len(df))
print("Columns:", len(df.columns))
print("Saved to:", output_file)
