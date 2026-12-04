"""
Merge the two single-receiver CSV files into one dataset.
Copy both session CSV files into the same folder as this script first.

Example:
  session1_room1.csv
  session1_room2.csv

Run:
  python merge_csi_csv.py

Output:
  combined_csi_dataset.csv
"""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
INPUTS = [
    ROOT / "session1_room1.csv",
    ROOT / "session1_room2.csv",
]
OUTPUT = ROOT / "combined_csi_dataset.csv"

def main():
    all_rows = []
    fieldnames = None
    for path in INPUTS:
        if not path.exists():
            print(f"Missing input: {path}")
            print("Copy both room CSV files beside this script, or edit INPUTS in merge_csi_csv.py.")
            return
        with path.open("r", newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames:
                print(f"No CSV header in {path}")
                return
            if fieldnames is None:
                fieldnames = reader.fieldnames
            elif reader.fieldnames != fieldnames:
                print(f"Headers do not match: {path}")
                print("Make sure both files were collected using the same version of collect_one_receiver.py.")
                return
            all_rows.extend(reader)

    # Keep the two streams as packet rows; sort by local capture time.
    # Since laptops have independent clocks, this is only a rough chronological ordering.
    all_rows.sort(key=lambda row: row.get("capture_time", ""))
    with OUTPUT.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"Merged {len(all_rows)} packet rows into {OUTPUT}")
    print("Rows retain receiver_id, room_label, session_id and interval_id.")
    print("Warning: laptop clocks may differ; use interval_id and interval_start/end for session alignment.")

if __name__ == "__main__":
    main()
