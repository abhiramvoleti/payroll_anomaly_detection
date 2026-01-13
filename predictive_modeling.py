"""
Predictive Modeling Module
Forecasts future payroll costs using PyTorch Neural Network (Supervised Learning)
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from data_preprocessing import load_and_preprocess_data


# Set random seed for reproducibility
torch.manual_seed(42)
np.random.seed(42)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class PayrollPredictor(nn.Module):
    """Neural network for predicting total payroll costs"""
    def __init__(self, input_dim):
        super(PayrollPredictor, self).__init__()

        self.network = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(32, 16),
            nn.ReLU(),

            nn.Linear(16, 1)
        )

    def forward(self, x):
        return self.network(x)


def predict_payroll_costs(df, test_size=0.2, epochs=100, batch_size=128, learning_rate=0.001):
    """
    Build predictive model for forecasting payroll costs

    Args:
        df: DataFrame with payroll data
        test_size: Fraction of data to use for testing
        epochs: Number of training epochs
        batch_size: Batch size for training
        learning_rate: Learning rate for optimizer

    Returns:
        tuple: (model, scaler_X, scaler_y, label_encoders, metrics)
    """
    print("\n" + "="*80)
    print("PREDICTIVE MODELING - Payroll Cost Forecasting")
    print("="*80)

    # Check if we have valid data
    if df['Total Payments'].sum() == 0:
        print("ERROR: All Total Payments are zero! Check data preprocessing.")
        return None, None, None, None, None

    print(f"\nData Summary:")
    print(f"  Total records: {len(df)}")
    print(f"  Total Payments range: ${df['Total Payments'].min():,.2f} to ${df['Total Payments'].max():,.2f}")
    print(f"  Mean Total Payments: ${df['Total Payments'].mean():,.2f}")

    # Encode categorical variables
    le_dept = LabelEncoder()
    le_job = LabelEncoder()
    le_emp_type = LabelEncoder()

    df = df.copy()
    df['dept_encoded'] = le_dept.fit_transform(df['Department Title'])
    df['job_encoded'] = le_job.fit_transform(df['Job Class Title'])
    df['emp_type_encoded'] = le_emp_type.fit_transform(df['Employment Type'])

    # Select features (exclude target and derived features)
    feature_columns = ['Year', 'dept_encoded', 'job_encoded', 'emp_type_encoded',
                      'Projected Annual Salary', 'Base Pay',
                      'Permanent Bonus Pay', 'Longevity Bonus Pay',
                      'Average Health Cost', 'Average Dental Cost',
                      'Average Benefit Cost']

    X = df[feature_columns].values
    y = df['Total Payments'].values.reshape(-1, 1)

    print(f"\nFeatures used: {len(feature_columns)}")
    print(f"  {feature_columns}")

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)

    print(f"\nData split:")
    print(f"  Training samples: {len(X_train)}")
    print(f"  Test samples: {len(X_test)}")

    # Standardize features
    scaler_X = StandardScaler()
    scaler_y = StandardScaler()

    X_train_scaled = scaler_X.fit_transform(X_train)
    X_test_scaled = scaler_X.transform(X_test)
    y_train_scaled = scaler_y.fit_transform(y_train)
    y_test_scaled = scaler_y.transform(y_test)

    # Convert to tensors
    X_train_tensor = torch.FloatTensor(X_train_scaled).to(device)
    y_train_tensor = torch.FloatTensor(y_train_scaled).to(device)
    X_test_tensor = torch.FloatTensor(X_test_scaled).to(device)
    y_test_tensor = torch.FloatTensor(y_test_scaled).to(device)

    # Create DataLoader
    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    # Initialize model
    model = PayrollPredictor(X_train_scaled.shape[1]).to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-5)

    # Train model
    print(f"\nTraining predictive model...")
    print(f"  Device: {device}")
    print(f"  Epochs: {epochs}")
    print(f"  Batch size: {batch_size}")
    print(f"  Learning rate: {learning_rate}")

    best_loss = float('inf')

    for epoch in range(epochs):
        model.train()
        total_loss = 0

        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            predictions = model(batch_X)
            loss = criterion(predictions, batch_y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        # Validation
        model.eval()
        with torch.no_grad():
            val_pred = model(X_test_tensor)
            val_loss = criterion(val_pred, y_test_tensor).item()

        if val_loss < best_loss:
            best_loss = val_loss

        if (epoch + 1) % 20 == 0:
            avg_train_loss = total_loss / len(train_loader)
            print(f"  Epoch [{epoch+1}/{epochs}], Train Loss: {avg_train_loss:.6f}, Val Loss: {val_loss:.6f}")

    # Evaluate model
    model.eval()
    with torch.no_grad():
        y_pred_scaled = model(X_test_tensor).cpu().numpy()

    # Inverse transform predictions
    y_pred = scaler_y.inverse_transform(y_pred_scaled)

    # Calculate metrics
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print(f"\n" + "="*80)
    print("PREDICTIVE MODEL PERFORMANCE")
    print("="*80)
    print(f"  RMSE (Root Mean Squared Error): ${rmse:,.2f}")
    print(f"  MAE (Mean Absolute Error):      ${mae:,.2f}")
    print(f"  R² Score:                       {r2:.4f}")

    # Calculate percentage error
    mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100
    print(f"  MAPE (Mean Absolute % Error):   {mape:.2f}%")

    # Show sample predictions
    print(f"\n" + "="*80)
    print("SAMPLE PREDICTIONS")
    print("="*80)
    comparison_df = pd.DataFrame({
        'Actual': y_test.flatten()[:15],
        'Predicted': y_pred.flatten()[:15],
        'Difference': (y_pred.flatten() - y_test.flatten())[:15],
        'Error %': (np.abs(y_pred.flatten() - y_test.flatten()) / y_test.flatten() * 100)[:15]
    })
    print(comparison_df.to_string(index=False))

    # Forecast future costs (example: if all salaries increase by 3%)
    print(f"\n" + "="*80)
    print("FUTURE PAYROLL COST FORECAST (3% salary increase)")
    print("="*80)

    future_X = X_test.copy()
    future_X[:, feature_columns.index('Projected Annual Salary')] *= 1.03
    future_X[:, feature_columns.index('Base Pay')] *= 1.03

    future_X_scaled = scaler_X.transform(future_X)
    future_X_tensor = torch.FloatTensor(future_X_scaled).to(device)

    with torch.no_grad():
        future_pred_scaled = model(future_X_tensor).cpu().numpy()

    future_pred = scaler_y.inverse_transform(future_pred_scaled)

    current_total = y_test.sum()
    future_total = future_pred.sum()
    increase = future_total - current_total

    print(f"  Current total payroll (test set): ${current_total:,.2f}")
    print(f"  Predicted future total:           ${future_total:,.2f}")
    print(f"  Estimated increase:               ${increase:,.2f} ({100*increase/current_total:.2f}%)")

    # Extrapolate to full dataset
    full_current = df['Total Payments'].sum()
    scale_factor = full_current / current_total if current_total > 0 else 1
    full_future = future_total * scale_factor
    full_increase = full_future - full_current

    print(f"\n  Extrapolated to full dataset:")
    print(f"    Current total payroll:    ${full_current:,.2f}")
    print(f"    Predicted future total:   ${full_future:,.2f}")
    print(f"    Estimated increase:       ${full_increase:,.2f} ({100*full_increase/full_current:.2f}%)")

    metrics = {
        'rmse': rmse,
        'mae': mae,
        'r2': r2,
        'mape': mape
    }

    label_encoders = {
        'dept': le_dept,
        'job': le_job,
        'emp_type': le_emp_type
    }

    return model, scaler_X, scaler_y, label_encoders, metrics


def main():
    """Run predictive modeling standalone"""
    print(f"Using device: {device}\n")

    # Load data
    df = load_and_preprocess_data('data/data.csv')

    # Build predictive model
    model, scaler_X, scaler_y, encoders, metrics = predict_payroll_costs(df)

    if model is not None:
        print("\n" + "="*80)
        print("✓ Predictive modeling completed successfully!")
        print("="*80)

        # Save model
        torch.save({
            'model_state_dict': model.state_dict(),
            'scaler_X': scaler_X,
            'scaler_y': scaler_y,
            'encoders': encoders,
            'metrics': metrics
        }, 'payroll_predictor_model.pth')
        print("✓ Model saved to 'payroll_predictor_model.pth'")


if __name__ == "__main__":
    main()
