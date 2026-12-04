
import pandas as pd
from pathlib import Path

# Use the folder where this script is located
data_folder = Path(__file__).resolve().parent

# Find CSV files in the current folder
csv_files = sorted(
    f for f in data_folder.glob("*.csv")
    if f.name != "room1_merged.csv"
)

if not csv_files:
    print("No CSV files found!")
    print("Files present in this folder:")
    for f in data_folder.iterdir():
        print(f.name)
    raise FileNotFoundError("Check the file extensions above.")

dataframes = []

for file in csv_files:
    df = pd.read_csv(file)
    print(f"{file.name}: {len(df)} rows")
    dataframes.append(df)

merged_df = pd.concat(dataframes, ignore_index=True, sort=False)

output_file = data_folder / "room1_merged.csv"
merged_df.to_csv(output_file, index=False)

print("\nMerge completed successfully!")
print(f"Files merged: {len(csv_files)}")
print(f"Total rows: {len(merged_df)}")
print(f"Total columns: {len(merged_df.columns)}")
print(f"Saved to: {output_file}")
