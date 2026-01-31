
# Lithology Classification Using WaveGeoNet

This repository contains the implementation for lithology classification based on well log data using the WaveGeoNet framework. The model utilizes cascaded discrete wavelet transformation for multi-resolution feature extraction and a novel multi-scale convolutional architecture for enhanced performance in identifying different lithologies from well log data.

## Project Overview
This project aims to classify lithology types from well logging data. The primary components of the model include:
- **Wavelet-Embedded Geological Network (WaveGeoNet)**: A deep learning-based architecture using wavelet transformation and multi-scale convolutions for lithology classification.
- **Data Preprocessing**: The data is first cleaned and outliers are handled. Then, the dataset is converted into windows of data sequences for time-series modeling.

## File Structure
- `dataloader.py`: Contains functions for loading and preparing datasets.
- `train_and_model.py`: Script for training and evaluating the model.
- `utils.py`: Utility functions for classification report generation and saving files.
- `prepare_welllog.py`: Script for preparing and preprocessing well logging data.

## How to Use

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Preprocess the data by running:
   ```bash
   python prepare_welllog.py
   ```

3. Train the model:
   ```bash
   python train_and_model.py
   ```

5. After training, the results will be saved in the `lightning_logs` directory.
