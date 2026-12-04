# ESP-CSI data collection on two laptops

## Files
- `collect_one_receiver.py`: run separately on each laptop, connected to its local S3.
- `merge_csi_csv.py`: run on Laptop 1 after copying both CSVs into this folder.

## On BOTH laptops
1. Close `idf.py monitor` and any other serial terminal.
2. Install Python serial support:
   `python -m pip install pyserial`
3. Copy `collect_one_receiver.py` to the laptop.
4. Run:
   `python collect_one_receiver.py`
5. Enter that laptop's actual COM port.
6. Laptop 1: receiver ID `room1`. Laptop 2: receiver ID `room2`.
7. Use the same session ID on both, e.g. `session1`.
8. Coordinate each interval by phone/video call. Use the same interval ID and duration on both laptops. Set the label based on the occupancy of that laptop's room.
9. Press Enter to start each interval at approximately the same time. Record actual room state accurately.

## Output on each laptop
`data/processed/session1_room1.csv` or `session1_room2.csv`
`data/raw/session1_room1_raw.txt` or `session1_room2_raw.txt`

Copy both CSVs into the folder containing `merge_csi_csv.py` on Laptop 1 and make sure their names are exactly:
- `session1_room1.csv`
- `session1_room2.csv`

Then run:
`python merge_csi_csv.py`

It writes `combined_csi_dataset.csv`.

## Suggested first test
Record 120 seconds for each coordinated interval:
1. both rooms empty: label `empty` on each laptop
2. person in Room 1 only: Room 1 `present`, Room 2 `empty`
3. person in Room 2 only: Room 1 `empty`, Room 2 `present`
4. both rooms occupied: `present` on both
5. Room 1 person moving, Room 2 empty: Room 1 `moving`, Room 2 `empty`
6. Room 2 person moving, Room 1 empty: Room 1 `empty`, Room 2 `moving`

Important: labels are per receiver's room. Don't use `room1_present` as the label for Room 1 in the single receiver CSV; use `present` with `receiver_id=room1`. The pair of receiver ID and room label provides the room context.

The initial 12 minutes is only a smoke test. Collect multiple sessions and vary occupants/conditions before evaluating ML.
