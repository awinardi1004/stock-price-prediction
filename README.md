# Stock Price Prediction
This project focuses on predicting stock prices using an LSTM (Long Short-Term Memory) neural network, a deep learning architecture designed for time-series forecasting. The notebook processes historical market data, performs feature scaling, trains an LSTM model, and evaluates prediction performance using RMSE and visualization.

The goal is to understand long-term price movements and build a model capable of predicting future stock trends with low error.

## Project Overview
Stock price prediction is challenging due to high volatility, noise, and non-linear patterns in financial time-series data.
This project demonstrates how deep learning (LSTM) can be applied to historical stock data to capture temporal patterns and generate short-term forecasts.

## Workflow
1. Import Libraries <br>
```
import pandas as pd
import matplotlib.pyplot as plt
import datetime
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
import math
```
2. Load and Prepare Dataset <br>
- Read historical stock price data (Open, High, Low, Close, Volume).
- Convert date column and set as index.
- Sort time-series in chronological order.

3. Data Preprocessing<br>
- Scale features using MinMaxScaler to prepare data for neural networks.
- Create sequences (X) and labels (y) for LSTM input structure.
- Split into train/test sets while maintaining time-series order.
4. Build LSTM Model
- Sequential model containing:<br>
-LSTM layer<br>
-Dense output layer

- Compile model using an appropriate optimizer and loss function.
5. Train the Model
- Fit the LSTM model on training sequences.
- Predict on train and test datasets.
6. Model Evaluation
- Calculate RMSE for train and test splits.
- Visualize: <br>
-True vs Predicted stock prices<br>
-Trend comparison

## Key Results
- Stock prices increased overall from 2006 to 2017, with a significant drop around 2008–2009 due to the global financial crisis.
- LSTM was used as the main prediction model because it handles time dependencies effectively.
- Model evaluation using RMSE shows low error values for both train and test data, indicating strong predictive performance.
-The prediction plot also presents a small evaluation error, confirming that the model is capable of capturing stock price trends with good accuracy.
## Technologies Used
- Python
- Pandas, NumPy
- Matplotlib
- Scikit-learn (MinMaxScaler)
-TensorFlow / Keras (LSTM, Dense layers)
## Contact
Created by <br>Winardi</b>
LinkedIn : https://www.linkedin.com/in/winardi-/
