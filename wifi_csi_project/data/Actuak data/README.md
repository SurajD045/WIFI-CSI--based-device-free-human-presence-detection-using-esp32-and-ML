# Wi-Fi CSI Dataset for Person Presence Detection Using ESP32

## Overview
This dataset contains Wi-Fi Channel State Information (CSI) recordings collected using ESP32 hardware for research into room-level person-presence detection.

## Dataset Scope
The dataset covers one room (Room 1). It contains recordings labelled as `empty`, `present`, `moving`, and `unlabeled`.

## Data Format
The dataset is provided in CSV format. Each row represents a recorded CSI packet and includes timestamp information, receiver identification, label, RSSI, Wi-Fi channel, local timestamp, and CSI data.

## Labels
- `empty`: No person in the room.
- `present`: A person is present and relatively stationary.
- `moving`: A person is moving in the room.
- `unlabeled`: No reliable class label was assigned.

## Data Processing
The cleaned CSV omits the `len` column because it contained zero values throughout the original recording. The original merged CSV should be retained separately for traceability. No replacement values have been invented.

## Limitations
The dataset covers only one room and should not be interpreted as demonstrating generalization across different rooms, hardware placements, or environments. Label accuracy and measurement consistency should be independently validated before drawing research conclusions.

## Intended Use
The dataset is intended for exploratory machine-learning research on Wi-Fi CSI-based person-presence detection, feature extraction, and occupancy classification.

## Hardware and Collection Details
ESP32 hardware was used to collect CSI data. Additional details about the hardware configuration, placement, firmware, and collection environment should be supplied where available.
