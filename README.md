# Bidirectional LSTM Sentiment Analysis

## Overview
This project implements a Bidirectional LSTM network for movie review sentiment classification using TensorFlow's built-in IMDB dataset.

## Dataset
- Source: tensorflow.keras.datasets.imdb
- Number of words considered: 10,000
- Sequence length: 200

## Model Architecture

Embedding Layer
        ↓
Bidirectional LSTM (64)
        ↓
Dropout
        ↓
Bidirectional LSTM (32)
        ↓
Dense (32, ReLU)
        ↓
Dropout
        ↓
Dense (1, Sigmoid)

## Installation

```bash
pip install -r requirements.txt
```

## Train Model

```bash
python main.py
```

## Launch Streamlit App

```bash
streamlit run app.py
```

## Technologies Used

- Python
- TensorFlow / Keras
- Bidirectional LSTM
- Streamlit
- NumPy