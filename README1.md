# Household Electric Power Consumption Forecasting

## Project Overview

This project uses Recurrent Neural Network (RNN) and Long Short-Term Memory (LSTM) models to forecast household electricity consumption. It prepares the time-series data, trains both models, and compares their predictions.

## Dataset

**Household Electric Power Consumption Dataset**  
Source: [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption)

The dataset contains household electricity measurements recorded approximately every minute. This project uses the `Global_active_power` measurement.

## Project Tasks

1. **Data Preparation:** Load the dataset, handle missing values, convert minute-level readings to hourly averages, normalize the data, and prepare sequences for model training.
2. **RNN Model Development:** Build and train a SimpleRNN model for time-series prediction.
3. **LSTM Model Development:** Build and train an LSTM model using the same training and validation data.
4. **Model Evaluation:** Evaluate the models using MAE, RMSE, and R² score, then visualize actual and predicted values.
5. **Performance Analysis:** Compare the results and discuss the vanishing gradient problem.

## Data Preparation

- Date and time columns are combined to create timestamps.
- `Global_active_power` values are converted to numeric values.
- Minute-level readings are resampled into hourly averages.
- Missing hourly values are interpolated.
- Data is split chronologically into training (70%), validation (15%), and test (15%) sets.
- Values are normalized using a scaler fitted on the training data.
- Each input sequence contains the previous 24 hourly values and predicts the next hour.

## Model Performance

| Model | MAE (kW) | RMSE (kW) | R² Score |
|---|---:|---:|---:|
| RNN | 0.341709 | 0.503572 | 0.486550 |
| LSTM | 0.335919 | 0.496200 | 0.501472 |

The LSTM achieved lower MAE and RMSE values and a higher R² score than the RNN on the test data. In this experiment, the LSTM made slightly more accurate predictions.

## Vanishing Gradient

A basic RNN may have difficulty learning long-term patterns because gradients can become very small as they pass backward through many time steps. This is known as the vanishing gradient problem. LSTM uses gates and a cell state to help preserve useful information for longer periods. The LSTM's slightly better results here are consistent with that advantage.

## Conclusion

Both models were able to forecast household power consumption. Based on the test metrics, the LSTM performed slightly better than the RNN. The difference was modest, so the result applies to this dataset, model setup, and test period.

## Requirements

- Python
- TensorFlow
- ucimlrepo
- pandas
- NumPy
- scikit-learn
- Matplotlib

Install the required packages in Google Colab:

```python
!pip install ucimlrepo tensorflow pandas numpy scikit-learn matplotlib