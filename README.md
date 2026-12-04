# WiFi CSI-Based Device-Free Human Presence Detection Using ESP32 and Machine Learning

## Overview

This project focuses on device-free human presence detection using WiFi Channel State Information (CSI) and Machine Learning.

The system uses WiFi signal variations to identify human presence without requiring individuals to carry or wear any electronic devices. An ESP32-based platform is used for CSI data acquisition, while machine learning algorithms are employed to analyze signal patterns and classify human activity or presence conditions.

The primary objective is to explore a cost-effective, non-intrusive, and practical approach to human presence detection using existing wireless communication signals.

## Objectives

- Implement WiFi CSI-based device-free human presence detection.
- Acquire and analyze CSI data using ESP32.
- Extract meaningful patterns from wireless channel variations.
- Develop and evaluate machine learning classification models.
- Investigate both three-class and binary classification tasks.
- Evaluate model generalization using grouped cross-validation and session-held-out testing.

## System Architecture

The project follows this general workflow:

1. **CSI Data Acquisition:** Collect WiFi Channel State Information using ESP32.
2. **Data Processing:** Prepare and preprocess the collected CSI measurements.
3. **Feature Extraction:** Identify useful patterns and characteristics from CSI signals.
4. **Machine Learning:** Train classification models using the processed data.
5. **Model Evaluation:** Evaluate performance using appropriate classification metrics and validation strategies.

## Technologies Used

- **Hardware:** ESP32
- **Programming Language:** Python
- **Signal Data:** WiFi Channel State Information (CSI)
- **Domain:** Machine Learning and Wireless Sensing
- **Application:** Device-Free Human Presence Detection

## Machine Learning Methodology

The project investigates machine learning-based classification for identifying human presence conditions from WiFi CSI measurements.

Two classification settings are considered:

- **Three-Class Classification:** Classification across three target classes.
- **Binary Classification:** Classification into two target categories.

Model evaluation incorporates grouped cross-validation and session-held-out evaluation to investigate generalization across different data groups and recording sessions.

## Model Evaluation

The evaluation considers relevant classification metrics, including:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

The use of grouped validation and session-held-out testing helps assess whether the models can generalize beyond the data samples used during training.

## Key Contributions

- Development of an ESP32-based WiFi CSI sensing approach.
- Application of machine learning for device-free human presence detection.
- Evaluation across binary and three-class classification settings.
- Investigation of model generalization using group-aware and session-held-out validation.
- A practical approach towards non-intrusive wireless human presence monitoring.

## Applications

- Smart home automation
- Occupancy detection
- Intelligent building systems
- Privacy-conscious indoor monitoring
- Wireless sensing and human activity analysis

## Repository Structure

The `wifi_csi_project` directory contains the project implementation, datasets, scripts, and other associated resources.

Refer to the individual project directories and files for implementation details.

## Future Scope

- Improving detection accuracy across different environments.
- Evaluating robustness under changing environmental conditions.
- Exploring lightweight models for edge deployment.
- Investigating real-time inference on embedded hardware.
- Extending the system towards multi-person detection.

## Conclusion

This project explores the potential of WiFi Channel State Information as a sensing mechanism for device-free human presence detection. By combining ESP32-based CSI acquisition with machine learning and robust evaluation strategies, the work investigates a practical approach to wireless sensing without requiring dedicated wearable devices.

---

**Project Domain:** Wireless Sensing | Machine Learning | Embedded Systems | ESP32

**Author:** Suraj Dubal , Ayush Deshmane , Ganesh Ghumare , Dr.Shushma Vispute
