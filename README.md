# Real-Time Payment Fraud Detection with Sequential Deep Learning

## Project Overview

This project implements a production-ready Deep Learning pipeline designed to detect fraudulent payment transactions in real-time. Unlike traditional machine learning approaches that treat transactions as isolated events, this system utilizes sequential modeling to analyze user behavior over time. By leveraging user transaction history, the model identifies temporal anomalies such as velocity attacks, account takeovers, and sudden behavioral shifts.

The system is tailored specifically for the Indian Fintech ecosystem, accounting for local geography, specific merchant categories (e.g., UPI, Zomato, IRCTC), and spending patterns. It includes a synthetic data generator, a training pipeline using Bi-Directional LSTMs with Attention, and a Streamlit-based web interface for real-time inference.

## Key Features

* **Sequential Modeling:** Uses Bi-Directional LSTM (Long Short-Term Memory) networks to capture temporal dependencies in transaction history.
* **Attention Mechanism:** Implements an attention layer to interpret which specific past transactions contributed most to the fraud score (explainability).
* **Indian Fintech Context:** Dataset generation logic is customized for Indian users, cities, and specific fraud scenarios like UPI phishing and card testing.
* **Imbalance Handling:** Utilizes Focal Loss during training to effectively handle the severe class imbalance inherent in fraud datasets (approx. 2-3% fraud rate).
* **Real-Time Inference:** Optimized for low-latency predictions (<100ms) suitable for live payment gateways.
* **Interactive Dashboard:** A Streamlit application to visualize risk scores, decision logic, and attention weights.

## Project Structure

```text
Real-Time-Payment-Fraud-Detection-with-Sequential-Deep-Learning
├── README.md                     # Project documentation
├── app.py                        # Streamlit web application for real-time demo
├── code
│   ├── data.ipynb                # Synthetic data generation pipeline
│   ├── inference.ipynb           # Notebook for loading models and running predictions
│   └── train.ipynb               # Model training, evaluation, and saving artifacts
├── data                          # Directory for storage of JSON datasets
│   ├── fraud_test_indian.json
│   ├── fraud_train_indian.json
│   └── fraud_val_indian.json
├── example.json                  # Sample transaction history for testing the API/UI
├── output                        # directory for saved model artifacts
│   ├── fraud_detection_bilstm.pt # PyTorch model state dictionary
│   └── preprocessor.pkl          # Pickled preprocessing object (scalers/vocabs)
└── project.md                    # Project requirements and specifications

```

## Technical Architecture

### 1. Data Processing

Raw transaction logs are converted into sequences. Each input consists of:

* **Current Transaction:** The transaction being evaluated.
* **History Window:** The preceding  transactions (default sequence length: 20).

Features include categorical data (Merchant ID, Category, Device ID) which are passed through embedding layers, and numerical data (Amount, Time of Day, Location Lat/Lon) which are normalized.

### 2. Deep Learning Model

The core model is a **Bi-LSTM with Attention**:

1. **Embeddings:** Learned vector representations for merchants and devices.
2. **Bi-LSTM Layers:** Two layers process the sequence forward and backward to understand context.
3. **Attention Layer:** Calculates a context vector by weighting the LSTM hidden states, allowing the model to focus on specific suspicious historical events.
4. **Classifier:** Dense layers with Dropout and ReLU activation, ending in a Sigmoid output for fraud probability.

### 3. Training Strategy

* **Loss Function:** Focal Loss is used to penalize hard-to-classify examples and address class imbalance.
* **Optimizer:** AdamW with learning rate scheduling.
* **Metrics:** PR-AUC (Precision-Recall Area Under Curve) and ROC-AUC are prioritized over accuracy.

## Setup and Installation

### Prerequisites

* Python 3.8+
* CUDA-enabled GPU (recommended for training, optional for inference)

### Installation

1. Clone the repository.
2. Install the required Python packages. Key dependencies include:
* pytorch
* streamlit
* pandas
* numpy
* scikit-learn
* matplotlib



## Usage Guide

### Step 1: Data Generation

Before training, you must generate the synthetic dataset. This ensures you have training, validation, and test sets that mimic realistic fraud patterns.

1. Navigate to the `code/` directory.
2. Open and run all cells in `data.ipynb`.
3. This will create `fraud_train_indian.json`, `fraud_val_indian.json`, and `fraud_test_indian.json` in the `data/` directory.

### Step 2: Model Training

Once data is generated, train the model.

1. Open and run `code/train.ipynb`.
2. This notebook performs the following:
* Loads JSON data and builds vocabulary maps.
* Trains the Bi-LSTM model.
* Evaluates performance using PR-AUC and Confusion Matrices.
* Saves the trained model (`fraud_detection_bilstm.pt`) and the preprocessor (`preprocessor.pkl`) to the `output/` directory.



### Step 3: Inference and Testing

To test the model programmatically:

1. Open `code/inference.ipynb`.
2. This notebook loads the saved artifacts from `output/` and runs predictions on specific transaction examples from the test set.

### Step 4: Web Application Demo

To interact with the model via a user interface:

1. Run the Streamlit app from the root directory:
```bash
streamlit run app.py

```


2. The web interface allows you to:
* Upload a transaction history JSON file (e.g., `example.json`).
* Manually input details for a "Current Transaction" (Merchant, Amount, Location).
* View the fraud probability, risk decision (Block/Review/Approve), and latency.



## Dataset Details

The data generator (`data.ipynb`) creates user profiles based on archetypes (Student, IT Professional, Homemaker, etc.) and injects specific fraud scenarios:

* **Card Testing:** Small, rapid transactions at online merchants.
* **Account Takeover (ATO):** Sudden geographic shifts (e.g., Mumbai to New York in 1 hour) or device changes.
* **Bust-out Fraud:** Gradual trust-building followed by a sudden spike in spending.

## Performance Benchmarks

The system aims for the following production benchmarks:

* **Latency:** p99 < 100ms
* **Fraud Catch Rate:** > 85%
* **False Positive Rate:** < 2%

*Note: Actual performance depends on the hardware used and the duration of training.*

## License

This project is open-source and available for educational and research purposes.