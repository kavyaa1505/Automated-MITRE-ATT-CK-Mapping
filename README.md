# MITRE ATT&CK Classifier

A comprehensive cybersecurity intelligence layer that automatically maps network intrusion log entries to MITRE ATT&CK tactics using a trained XGBoost multi-class classifier. This project provides end-to-end machine learning capabilities for network intrusion detection with MITRE framework integration.

## Project Overview

The MITRE ATT&CK Classifier processes NSL-KDD dataset network intrusion data and maps attack types to MITRE ATT&CK tactics through the following pipeline:

1. **Data Loading**: Automatically downloads and loads NSL-KDD dataset
2. **Attack Mapping**: Maps NSL-KDD attack types to MITRE ATT&CK tactics
3. **Preprocessing**: Feature engineering, encoding, and SMOTE for class balance
4. **Model Training**: Trains Random Forest and XGBoost models with comparison
5. **Evaluation**: Comprehensive metrics and performance analysis
6. **Visualization**: 7 cybersecurity-themed plots and analysis charts
7. **CLI Inference**: Command-line tool for real-time prediction

## MITRE ATT&CK Tactic Mapping

| NSL-KDD Attack Type | MITRE ATT&CK Tactic | Tactic ID | Description |
|-------------------|-------------------|-----------|-------------|
| normal | Benign | N/A | Normal network traffic |
| neptune, smurf, pod, teardrop, land, back, apache2, udpstorm, processtable, mailbomb | Impact | TA0040 | Denial of Service attacks |
| ipsweep, nmap, portsweep, satan, mscan, saint | Discovery | TA0007 | Network reconnaissance and probing |
| guess_passwd, ftp_write, imap, phf, multihop, warezmaster, warezclient, spy, sendmail, named, snmpgetattack, snmpguess, xlock, xsnoop, worm | Initial Access | TA0001 | Remote-to-Local attacks |
| buffer_overflow, loadmodule, perl, rootkit, httptunnel, ps, sqlattack, xterm | Privilege Escalation | TA0004 | User-to-Root attacks |
| *Unmapped attacks* | Other | N/A | Unknown or uncategorized attacks |

## Installation

### Prerequisites

- Python 3.8 or higher
- Git (for cloning)

### Setup Instructions

1. **Clone the repository**:
```bash
git clone <repository-url>
cd mitre-attack-classifier
```

2. **Install dependencies**:
```bash
pip install -r requirements.txt
```

3. **Verify installation**:
```bash
python --version
pip list | grep -E "(pandas|numpy|scikit-learn|xgboost|imbalanced-learn|matplotlib|seaborn|joblib|requests)"
```

## Usage

### Complete Pipeline

Run the complete training and evaluation pipeline:

```bash
# Step 1: Train models
python src/trainer.py

# Step 2: Evaluate models
python src/evaluator.py

# Step 3: Generate visualizations
python src/visualizer.py
```

### CLI Inference Tool

Use the command-line interface for predictions:

```bash
# Demo mode with synthetic samples
python app.py --demo

# Demo mode with custom number of samples
python app.py --demo --samples 10

# Predict on CSV file
python app.py --input network_logs.csv

# Predict with custom output path
python app.py --input logs.csv --output results.csv
```

### Individual Module Usage

Each module can be run independently:

```bash
# Data loading and dataset information
python src/data_loader.py

# Attack mapping demonstration
python src/attack_mapper.py

# Data preprocessing pipeline
python src/preprocessor.py

# Model training and comparison
python src/trainer.py

# Model evaluation and metrics
python src/evaluator.py

# Visualization generation
python src/visualizer.py
```

## Project Structure

```
mitre-attack-classifier/
|
|--- data/                    # Dataset files (auto-downloaded)
|--- src/                     # Source code modules
|    |--- data_loader.py      # NSL-KDD dataset download and loading
|    |--- attack_mapper.py    # MITRE ATT&CK tactic mapping
|    |--- preprocessor.py     # Data preprocessing and SMOTE
|    |--- trainer.py          # Model training (RF + XGBoost)
|    |--- evaluator.py        # Model evaluation and metrics
|    |--- visualizer.py       # Visualization generation
|
|--- models/                  # Saved model files
|    |--- xgboost_mitre_classifier.pkl
|    |--- random_forest_mitre_classifier.pkl
|    |--- training_results.pkl
|    |--- preprocessing_encoders.pkl
|    |--- feature_scaler.pkl
|
|--- outputs/                 # Generated reports and visualizations
|    |--- evaluation_report.txt
|    |--- mitre_tactic_distribution.png
|    |--- confusion_matrix_xgboost.png
|    |--- confusion_matrix_rf.png
|    |--- feature_importance.png
|    |--- model_comparison.png
|    |--- roc_curves.png
|    |--- mitre_attack_heatmap.png
|    |--- predictions.csv
|
|--- app.py                   # CLI inference tool
|--- requirements.txt         # Python dependencies
|--- README.md               # This file
```

## Dataset

### NSL-KDD Dataset

This project uses the NSL-KDD dataset, a refined version of the KDD'99 dataset for network intrusion detection evaluation.

**Source**: https://github.com/jmnwong/NSL-KDD-Dataset

**Files**: 
- `KDDTrain+.txt` - Training dataset
- `KDDTest+.txt` - Testing dataset

**Features**: 41 network features + 1 attack label + 1 difficulty level (43 columns total)

**Features include**:
- Basic network features (duration, protocol type, service, flag)
- Content features (hot, failed logins, compromised, root shell)
- Traffic features (count, error rates, same service rates)
- Host-based features (destination host statistics)

The dataset is automatically downloaded during the first run.

## Model Performance

### Trained Models

1. **Random Forest**: 200 trees, max depth 20, balanced class weights
2. **XGBoost** (Primary): 300 estimators, max depth 8, learning rate 0.1

### Performance Metrics

*Note: Actual metrics will be available after training the models*

**Expected Performance**:
- XGBoost: XX% accuracy, XX% macro F1, XX% weighted F1
- Random Forest: XX% accuracy, XX% macro F1, XX% weighted F1

### Feature Importance

The XGBoost model identifies the most important network features for MITRE tactic classification, including:
- Network traffic statistics (src_bytes, dst_bytes)
- Connection counts and error rates
- Protocol and service characteristics
- Host-based traffic patterns

## Visualizations

The project generates 7 comprehensive visualizations:

1. **MITRE Tactic Distribution**: Class distribution before and after SMOTE
2. **Confusion Matrices**: Normalized confusion matrices for both models
3. **Feature Importance**: Top 20 features from XGBoost model
4. **Model Comparison**: Performance comparison between RF and XGBoost
5. **ROC Curves**: One-vs-rest ROC curves for each MITRE tactic
6. **ATT&CK Navigator Heatmap**: Feature-tactic relationship visualization
7. **Evaluation Report**: Comprehensive text report with all metrics

All visualizations are saved in high-resolution PNG format (150 DPI) with cybersecurity-themed color schemes.

## CLI Tool Features

### Input Formats

- **CSV files**: Network intrusion data with NSL-KDD feature columns
- **Demo mode**: Synthetic samples for testing without data

### Output

- **CSV predictions**: Original data + predicted tactic + confidence score
- **Terminal summary**: Tactic distribution and confidence statistics
- **Error handling**: Graceful handling of unknown categories and missing data

### Demo Samples

The demo mode generates 5 realistic synthetic samples representing:
1. Normal network traffic
2. Port scanning (Discovery)
3. DoS attack (Impact)
4. Password guessing (Initial Access)
5. Privilege escalation attempt

## Configuration

All modules use consistent configuration dictionaries for easy tuning:

- `random_state: 42` for reproducibility
- Configurable model hyperparameters
- Adjustable preprocessing settings
- Customizable visualization parameters

## Dependencies

### Core Dependencies
- `pandas>=2.0.0` - Data manipulation
- `numpy>=1.24.0` - Numerical operations
- `scikit-learn>=1.3.0` - Machine learning utilities

### Machine Learning
- `xgboost>=2.0.0` - Gradient boosting model
- `imbalanced-learn>=0.11.0` - SMOTE for class imbalance

### Visualization
- `matplotlib>=3.7.0` - Plotting library
- `seaborn>=0.12.0` - Statistical visualizations

### Utilities
- `joblib>=1.3.0` - Model serialization
- `requests>=2.31.0` - HTTP requests for dataset download

## Troubleshooting

### Common Issues

1. **Dataset Download Failure**:
   - Check internet connection
   - Manual download from GitHub repository
   - Place files in `data/` directory

2. **Memory Issues**:
   - Reduce dataset size for testing
   - Close unnecessary applications
   - Use cloud environment with more RAM

3. **Model Loading Errors**:
   - Ensure training pipeline completed successfully
   - Check model files exist in `models/` directory
   - Verify all preprocessing artifacts are available

4. **CSV Input Errors**:
   - Ensure correct column names (NSL-KDD format)
   - Check for missing values
   - Verify data types are appropriate

### Performance Optimization

- Use `n_jobs=-1` for parallel processing
- Enable GPU acceleration for XGBoost (if available)
- Consider feature selection for large datasets
- Use subset for initial testing

## Contributing

### Development Guidelines

1. Follow PEP 8 style guidelines
2. Add comprehensive docstrings
3. Include inline comments for cybersecurity context
4. Use consistent random_state values
5. Handle errors gracefully with informative messages

### Testing

```bash
# Test individual modules
python -m pytest tests/

# Test complete pipeline
python src/trainer.py && python src/evaluator.py && python src/visualizer.py

# Test CLI tool
python app.py --demo --samples 1
```

## Citation

If you use this project in your research, please cite:

**Dataset**: 
- Tavallaee, M., Bagheri, E., Lu, W., & Ghorbani, A. A. (2009). A detailed analysis of the KDD CUP 99 data set. 2009 IEEE Symposium on Computational Intelligence for Security and Defense Applications.

**MITRE ATT&CK Framework**:
- MITRE Corporation. MITRE ATT&CK® Framework. https://attack.mitre.org/

## License

This project is provided for educational and research purposes. Please refer to the individual licenses of the dependencies used.

## Contact

For questions, issues, or contributions, please create an issue in the project repository.

---

**Note**: This is a cybersecurity intelligence layer designed for research and educational purposes. For production use, additional security considerations and validation are recommended.
