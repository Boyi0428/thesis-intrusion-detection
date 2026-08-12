## Intrusion Detection Using CNN-LSTM and RNN-LSTM

This repository contains the source code for my master's thesis research on Intrusion Detection Systems (IDS) using deep learning models.

The study compares CNN-LSTM and RNN-LSTM models for network intrusion detection and investigates the effect of Recursive Feature Elimination (RFE) on model performance and computational efficiency.

## 📖 Research Overview

The main objectives of this research are:

Compare CNN-LSTM and RNN-LSTM for intrusion detection.
Evaluate both binary and multi-class classification tasks.
Compare models with and without Recursive Feature Elimination (RFE).
Analyze the effect of feature selection on classification performance.
Evaluate the models using the NSL-KDD dataset.

## 🧪 Classification Tasks
Binary Classification

The network traffic is classified into two categories:

Normal
Attack
Multi-Class Classification

The network traffic is classified into five categories:

Normal
DoS
Probe
R2L
U2R

## 📂 Project Structure

```text
thesis-intrusion-detection/
│
├── README.md
├── requirements.txt
│
├── dataset/
│   ├── KDDTrain+.txt
│   └── KDDTest+.txt
│
└── src/
    │
    ├── CNN-LSTM/
    │   ├── Binary/
    │   │   ├── cnn_lstm_binary.py
    │   │   └── cnn_lstm_binary_rfe.py
    │   │
    │   └── Multi-Class/
    │       ├── cnn_lstm_multi.py
    │       └── cnn_lstm_multi_rfe.py
    │
    └── RNN-LSTM/
        ├── Binary/
        │   ├── rnn_lstm_binary.py
        │   └── rnn_lstm_binary_rfe.py
        │
        └── Multi-Class/
            ├── rnn_lstm_multi.py
            └── rnn_lstm_multi_rfe.py
```

The source code is organized according to:

Model architecture
Classification task
Whether Recursive Feature Elimination (RFE) is applied

## 📊 Dataset

This research uses the NSL-KDD dataset, an improved version of the KDD Cup 99 dataset for network intrusion detection research.

The main dataset files used in this project are:

KDDTrain+.txt
KDDTest+.txt
KDDTrain+.arff
KDDTest+.arff



The dataset contains 41 input features, including network connection characteristics such as:

Basic features
Content features
Time-based traffic features
Host-based traffic features

Categorical features include:

protocol_type
service
flag

## ⚙️ Training Settings

The main training parameters used in this research are:

Parameter	Setting
Optimizer	Adam
Batch Size	64
Epochs	10
Random State	42
Cross-Validation	Stratified 10-Fold
Binary Classification
Output Activation : Sigmoid
Loss Function     : Binary Cross-Entropy
Multi-Class Classification
Output Activation : Softmax
Loss Function     : Categorical Cross-Entropy

## Experimental Results

Experimental result files are not included in this repository.

The complete experimental results, model comparisons, confusion matrices, performance analysis, and discussion are presented in the master's thesis.

## 📚 Dataset Reference

This project uses the NSL-KDD dataset.

Recommended reference:

M. Tavallaee, E. Bagheri, W. Lu, and A. A. Ghorbani,
“A Detailed Analysis of the KDD CUP 99 Data Set,”
2009 IEEE Symposium on Computational Intelligence for Security and Defense Applications, 2009.

## 🎓 About This Project

This repository was created as part of my master's thesis research in the field of cybersecurity and intrusion detection.

The research focuses on comparing CNN-LSTM and RNN-LSTM models and investigating the effect of Recursive Feature Elimination on intrusion detection performance.

## ⚠️ Note

This repository is intended for academic and research purposes.

If you use the NSL-KDD dataset or related methodology, please cite the original dataset and corresponding research publications.
