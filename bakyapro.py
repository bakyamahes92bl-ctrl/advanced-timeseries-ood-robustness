#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from gluonts.dataset.repository.datasets import get_dataset
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import scipy.stats as stats
from scipy import signal
import warnings
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')

class MemoryEfficientPreprocessor:
    """Memory-optimized data preprocessing for large datasets"""

    def __init__(self, max_series=50, sample_freq=10):
        self.max_series = max_series  # Limit number of series to process
        self.sample_freq = sample_freq  # Sample every nth data point
        self.scalers = {}

    def load_and_sample_data(self):
        """Load ECL data with sampling to reduce memory usage"""
        try:
            dataset = get_dataset("electricity")
            train_data = list(dataset.train)
            test_data = list(dataset.test)

            print(f"Original: {len(train_data)} training series, {len(test_data)} test series")

            # Sample a subset of series to reduce memory usage
            train_data = train_data[:self.max_series]
            test_data = test_data[:min(self.max_series, len(test_data))]

            print(f"Sampled: {len(train_data)} training series, {len(test_data)} test series")

            return train_data, test_data

        except Exception as e:
            print(f"Error loading ECL dataset: {e}")
            return self._generate_synthetic_data()

    def _generate_synthetic_data(self):
        """Generate smaller synthetic dataset for testing"""
        print("Generating synthetic multivariate time series data...")

        n_series = 20  # Reduced for memory efficiency
        n_timesteps = 2000  # Reduced length
        n_features = 3  # Reduced features

        t = np.linspace(0, 20, n_timesteps)

        train_data = []
        test_data = []

        for i in range(n_series):
            base_signal = np.sin(2 * np.pi * 0.1 * t) + 0.5 * np.sin(2 * np.pi * 0.03 * t)
            trend = 0.01 * t
            seasonal = 0.3 * np.sin(2 * np.pi * 0.02 * t)
            noise = 0.1 * np.random.normal(size=n_timesteps)

            main_signal = base_signal + trend + seasonal + noise

            # Create correlated features
            feature_1 = main_signal + 0.1 * np.random.normal(size=n_timesteps)
            feature_2 = 0.8 * main_signal + 0.2 * np.random.normal(size=n_timesteps)

            series_data = np.column_stack([main_signal, feature_1, feature_2])

            # Sample data points to reduce memory
            sampled_indices = np.arange(0, len(series_data), self.sample_freq)
            series_data = series_data[sampled_indices]

            split_point = int(0.8 * len(series_data))

            train_series = {
                'target': series_data[:split_point].flatten(),
                'start': pd.Timestamp('2020-01-01'),
                'item_id': f'series_{i}'
            }

            test_series = {
                'target': series_data[split_point:].flatten(),
                'start': pd.Timestamp('2020-01-01'),
                'item_id': f'series_{i}'
            }

            train_data.append(train_series)
            test_data.append(test_series)

        return train_data, test_data

    def preprocess_series_batch(self, data, sequence_length=24, prediction_length=12):
        """Process data in batches to avoid memory overload"""
        all_sequences = []
        all_targets = []

        for series_idx, series in enumerate(data):
            if series_idx % 10 == 0:
                print(f"Processing series {series_idx + 1}/{len(data)}")

            if isinstance(series['target'], np.ndarray) and series['target'].ndim > 1:
                series_data = series['target'].flatten()
            else:
                series_data = series['target']

            # Handle missing values
            series_data = pd.Series(series_data).fillna(method='ffill').fillna(method='bfill').values

            # Further downsample if still too long
            if len(series_data) > 5000:
                step = len(series_data) // 2000
                series_data = series_data[::max(step, 1)]

            # Create sequences with larger step to reduce number of windows
            step_size = 3  # Skip some windows to reduce memory
            for i in range(0, len(series_data) - sequence_length - prediction_length, step_size):
                sequence = series_data[i:i + sequence_length] # shape (sequence_length,)
                target = series_data[i + sequence_length:i + sequence_length + prediction_length]

                all_sequences.append(sequence)
                all_targets.append(target)

                # Limit number of sequences per series
                if len(all_sequences) > 50000:  # Overall limit
                    break

            if len(all_sequences) > 50000:  # Overall limit
                break

        print(f"Generated {len(all_sequences)} sequences total")
        return np.array(all_sequences), np.array(all_targets)

class TCNModel(nn.Module):
    def __init__(self, input_size, output_size, num_channels, kernel_size, dropout):
        super(TCNModel, self).__init__()
        self.tcn = nn.Sequential(
            nn.Conv1d(input_size, num_channels, kernel_size, padding=(kernel_size-1)//2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(num_channels, num_channels, kernel_size, padding=(kernel_size-1)//2),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.linear = nn.Linear(num_channels, output_size)

    def forward(self, x):
        # x shape: (batch_size, sequence_length, input_size)
        x = x.transpose(1, 2)  # Convert to (batch_size, input_size, sequence_length)
        x = self.tcn(x)
        x = x[:, :, -1]  # Take the last output
        x = self.linear(x)
        return x

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size, dropout):
        super(LSTMModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=dropout)
        self.linear = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        # Initialize hidden state (num_layers, batch_size, hidden_size)
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)

        # Forward pass
        out, _ = self.lstm(x, (h0, c0))
        out = self.linear(out[:, -1, :])
        return out

class TimeSeriesForecaster:
    def __init__(self, model_type='LSTM'):
        self.model_type = model_type
        self.model = None

    def build_model(self, input_size, output_size, **hyperparams):
        if self.model_type == 'LSTM':
            self.model = LSTMModel(
                input_size=input_size,
                hidden_size=hyperparams.get('hidden_size', 32),
                num_layers=hyperparams.get('num_layers', 2),
                output_size=output_size,
                dropout=hyperparams.get('dropout', 0.2)
            )
        else:
            self.model = TCNModel(
                input_size=input_size,
                output_size=output_size,
                num_channels=hyperparams.get('num_channels', 32),
                kernel_size=hyperparams.get('kernel_size', 3),
                dropout=hyperparams.get('dropout', 0.2)
            )

    def train_model(self, train_loader, val_loader, epochs=50, learning_rate=0.001):
        criterion = nn.MSELoss()
        optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)

        best_val_loss = float('inf')
        patience = 10
        patience_counter = 0

        # Move model to GPU if available
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(device)

        for epoch in range(epochs):
            # Training phase
            self.model.train()
            train_loss = 0
            for batch_X, batch_y in train_loader:
                batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                optimizer.zero_grad()
                outputs = self.model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                train_loss += loss.item()

            # Validation phase
            self.model.eval()
            val_loss = 0
            with torch.no_grad():
                for batch_X, batch_y in val_loader:
                    batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                    outputs = self.model(batch_X)
                    loss = criterion(outputs, batch_y)
                    val_loss += loss.item()

            train_loss /= len(train_loader)
            val_loss /= len(val_loader)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                best_model_state = self.model.state_dict().copy()
            else:
                patience_counter += 1

            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                self.model.load_state_dict(best_model_state)
                break

            if (epoch + 1) % 10 == 0:
                print(f'Epoch [{epoch+1}/{epochs}], Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}')

    def evaluate_model(self, test_loader):
        # Move model to GPU if available
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(device)

        self.model.eval()
        predictions = []
        actuals = []

        with torch.no_grad():
            for batch_X, batch_y in test_loader:
                batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                outputs = self.model(batch_X)
                predictions.extend(outputs.cpu().numpy())
                actuals.extend(batch_y.cpu().numpy())

        predictions = np.array(predictions)
        actuals = np.array(actuals)

        rmse = np.sqrt(mean_squared_error(actuals, predictions))
        mae = mean_absolute_error(actuals, predictions)

        return rmse, mae, predictions, actuals

class OODGenerator:
    @staticmethod
    def generate_variance_shift(data, variance_multiplier=2.0):
        shifted_data = data.copy()
        # Ensure noise shape matches data for element-wise addition
        if data.ndim == 3:
            # If data is (num_samples, seq_len, features), std should be calculated over relevant dims
            std_dev = np.std(data[:, :, 0]) # Assuming first feature for std if multiple exist
            noise = np.random.normal(0, std_dev * (variance_multiplier - 1), data.shape)
        else:
            noise = np.random.normal(0, np.std(data) * (variance_multiplier - 1), data.shape)

        return shifted_data + noise

class AdversarialValidator:
    @staticmethod
    def calculate_kl_divergence(train_data, ood_data, bins=30):  # Reduced bins
        train_flat = train_data.flatten()
        ood_flat = ood_data.flatten()

        train_hist, bin_edges = np.histogram(train_flat, bins=bins, density=True)
        ood_hist, _ = np.histogram(ood_flat, bins=bin_edges, density=True)

        epsilon = 1e-10
        train_hist += epsilon
        ood_hist += epsilon

        kl_divergence = np.sum(train_hist * np.log(train_hist / ood_hist))
        return kl_divergence

def main_optimized():
    """Memory-optimized main function"""
    print("=== Memory-Optimized Time Series Forecasting ===\n")

    # 1. Data loading with sampling
    print("1. Loading and sampling data...")
    preprocessor = MemoryEfficientPreprocessor(max_series=30, sample_freq=5)  # Aggressive sampling
    train_data, test_data = preprocessor.load_and_sample_data()

    # 2. Preprocessing with batching
    print("2. Preprocessing data in memory-efficient manner...")
    sequence_length = 24
    prediction_length = 12

    X_train, y_train = preprocessor.preprocess_series_batch(train_data, sequence_length, prediction_length)
    X_test, y_test = preprocessor.preprocess_series_batch(test_data, sequence_length, prediction_length)

    print(f"Final shapes - X_train: {X_train.shape}, y_train: {y_train.shape}")

    # 3. Scale data
    scaler_X = StandardScaler()
    scaler_y = StandardScaler()

    # Reshape X_train and X_test for scaling: (num_samples * seq_len, 1) if univariate
    X_train_scaled = scaler_X.fit_transform(X_train.reshape(-1, 1)).reshape(X_train.shape)
    y_train_scaled = scaler_y.fit_transform(y_train)

    X_test_scaled = scaler_X.transform(X_test.reshape(-1, 1)).reshape(X_test.shape)
    y_test_scaled = scaler_y.transform(y_test)

    # 4. Convert to tensors and create loaders
    X_train_tensor = torch.FloatTensor(X_train_scaled)
    y_train_tensor = torch.FloatTensor(y_train_scaled)
    X_test_tensor = torch.FloatTensor(X_test_scaled)
    y_test_tensor = torch.FloatTensor(y_test_scaled)

    # Reshape X tensors for LSTM/TCN input (batch, seq_len, features)
    # Each time step has 1 feature, so add a dimension
    X_train_tensor = X_train_tensor.unsqueeze(-1) # From (N, L) to (N, L, 1)
    X_test_tensor = X_test_tensor.unsqueeze(-1)   # From (N, L) to (N, L, 1)

    # Use smaller batch size
    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)  # Reduced batch size

    # 5. Train model
    print("3. Training model...")
    forecaster = TimeSeriesForecaster(model_type='LSTM')
    forecaster.build_model(
        input_size=1, # This should be 1 as each time point has 1 feature
        output_size=prediction_length,
        hidden_size=32,
        num_layers=2,
        dropout=0.2
    )

    # Simple train/val split
    train_size = int(0.8 * len(X_train_tensor))
    val_size = len(X_train_tensor) - train_size
    train_subset, val_subset = torch.utils.data.random_split(
        TensorDataset(X_train_tensor, y_train_tensor), [train_size, val_size]
    )

    train_loader = DataLoader(train_subset, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_subset, batch_size=16)

    forecaster.train_model(train_loader, val_loader, epochs=30, learning_rate=0.001)

    # 6. Generate OOD data and evaluate
    print("4. Generating OOD data and evaluating...")
    test_loader = DataLoader(TensorDataset(X_test_tensor, y_test_tensor), batch_size=16)

    # Evaluate on in-distribution
    rmse_id, mae_id, preds_id, actuals_id = forecaster.evaluate_model(test_loader)

    # Generate OOD and evaluate
    # X_test needs to be 3D before OODGenerator.generate_variance_shift
    X_test_reshaped_for_ood = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)
    X_test_ood = OODGenerator.generate_variance_shift(X_test_reshaped_for_ood, variance_multiplier=2.0)

    # Scale OOD data using the same scaler (needs to be 2D for scaler, then back to 3D)
    X_test_ood_scaled = scaler_X.transform(X_test_ood.reshape(-1, 1)).reshape(X_test_ood.shape)
    X_test_ood_tensor = torch.FloatTensor(X_test_ood_scaled)
    ood_loader = DataLoader(TensorDataset(X_test_ood_tensor, y_test_tensor), batch_size=16)

    rmse_ood, mae_ood, preds_ood, actuals_ood = forecaster.evaluate_model(ood_loader)

    # 7. Adversarial validation
    print("5. Performing adversarial validation...")
    # Ensure X_train and X_test_ood have consistent dimensions for KL divergence
    kl_divergence = AdversarialValidator.calculate_kl_divergence(X_train.reshape(-1,1), X_test_ood.reshape(-1,1))

    # 8. Results
    print("\n" + "="*50)
    print("OPTIMIZED RESULTS")
    print("="*50)
    print(f"In-Distribution - RMSE: {rmse_id:.4f}, MAE: {mae_id:.4f}")
    print(f"Out-of-Distribution - RMSE: {rmse_ood:.4f}, MAE: {mae_ood:.4f}")
    print(f"Performance Degradation: {((rmse_ood - rmse_id) / rmse_id) * 100:.2f}%")
    print(f"KL Divergence: {kl_divergence:.4f}")

    results = {
        'performance_metrics': {
            'in_distribution': {'rmse': rmse_id, 'mae': mae_id},
            'out_of_distribution': {'rmse': rmse_ood, 'mae': mae_ood}
        },
        'adversarial_metrics': {'kl_divergence': kl_divergence},
        'predictions': {
            'in_distribution_preds': preds_id,
            'in_distribution_actuals': actuals_id,
            'ood_preds': preds_ood,
            'ood_actuals': actuals_ood
        }
    }

    # Visualize the results
    plt.figure(figsize=(12, 6))
    plt.subplot(1, 2, 1)
    plt.scatter(actuals_id[:, 0], preds_id[:, 0], alpha=0.3)
    plt.plot([min(actuals_id[:, 0]), max(actuals_id[:, 0])], [min(actuals_id[:, 0]), max(actuals_id[:, 0])], 'r--')
    plt.title('In-Distribution: Actual vs. Predicted (First Step)')
    plt.xlabel('Actual Value')
    plt.ylabel('Predicted Value')
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.scatter(actuals_ood[:, 0], preds_ood[:, 0], alpha=0.3, color='orange')
    plt.plot([min(actuals_ood[:, 0]), max(actuals_ood[:, 0])], [min(actuals_ood[:, 0]), max(actuals_ood[:, 0])], 'r--')
    plt.title('OOD (Variance Shift): Actual vs. Predicted (First Step)')
    plt.xlabel('Actual Value')
    plt.ylabel('Predicted Value')
    plt.grid(True)

    plt.tight_layout()
    plt.show()

    print("Visualizations generated showing actual vs. predicted values for the first prediction step.")
    print("The red dashed line represents a perfect prediction (actual == predicted).")

    # --- Additional Visualizations ---
    print("\n--- Generating Additional Visualizations ---")

    # 1. Example Time Series Plots (Actual vs. Predicted)
    num_examples_to_plot = 3

    plt.figure(figsize=(15, 10))
    for i in range(num_examples_to_plot):
        # In-Distribution Example
        plt.subplot(num_examples_to_plot, 2, 2*i + 1)
        plt.plot(actuals_id[i, :], label='Actual', color='blue')
        plt.plot(preds_id[i, :], label='Predicted', color='red', linestyle='--')
        plt.title(f'In-Distribution Example {i+1}')
        plt.xlabel('Time Step')
        plt.ylabel('Value')
        plt.legend()
        plt.grid(True)

        # OOD Example
        plt.subplot(num_examples_to_plot, 2, 2*i + 2)
        plt.plot(actuals_ood[i, :], label='Actual', color='blue')
        plt.plot(preds_ood[i, :], label='Predicted', color='red', linestyle='--')
        plt.title(f'OOD (Variance Shift) Example {i+1}')
        plt.xlabel('Time Step')
        plt.ylabel('Value')
        plt.legend()
        plt.grid(True)

    plt.tight_layout()
    plt.suptitle('Actual vs. Predicted Time Series Examples', y=1.02, fontsize=16)
    plt.show()

    print("Generated example time series plots for in-distribution and OOD data.")

    # 2. Error Histograms
    errors_id = actuals_id - preds_id
    errors_ood = actuals_ood - preds_ood

    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.hist(errors_id.flatten(), bins=50, alpha=0.7, color='blue', label='In-Distribution Errors')
    plt.title('Distribution of In-Distribution Errors')
    plt.xlabel('Error (Actual - Predicted)')
    plt.ylabel('Frequency')
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.hist(errors_ood.flatten(), bins=50, alpha=0.7, color='orange', label='OOD Errors (Variance Shift)')
    plt.title('Distribution of OOD Errors')
    plt.xlabel('Error (Actual - Predicted)')
    plt.ylabel('Frequency')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.suptitle('Comparison of Error Distributions', y=1.02, fontsize=16)
    plt.show()

    print("Generated histograms comparing error distributions.")

    return results

if __name__ == "__main__":
    # Clear memory first
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    results = main_optimized()


# In[ ]:




