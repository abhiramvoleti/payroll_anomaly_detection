"""
Anomaly Detection Module
Detects unusual pay patterns using PyTorch Autoencoder (Unsupervised Learning)
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler
from data_preprocessing import load_and_preprocess_data


# Set random seed for reproducibility
torch.manual_seed(42)
np.random.seed(42)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class PayrollAutoencoder(nn.Module):
    """Autoencoder for detecting anomalous pay patterns"""
    def __init__(self, input_dim, encoding_dim=16):
        super(PayrollAutoencoder, self).__init__()

        # Encoder
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, encoding_dim),
            nn.ReLU()
        )

        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(encoding_dim, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, input_dim)
        )

    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded


def detect_anomalies(df, epochs=50, batch_size=256, encoding_dim=16, anomaly_percentile=95):
    """
    Detect anomalous pay patterns using autoencoder

    Args:
        df: DataFrame with payroll data
        epochs: Number of training epochs
        batch_size: Batch size for training
        encoding_dim: Size of encoding layer
        anomaly_percentile: Percentile threshold for anomalies (default 95)

    Returns:
        tuple: (df with anomaly scores, trained model, threshold)
    """
    print("\n" + "="*80)
    print("ANOMALY DETECTION - Unusual Pay Patterns")
    print("="*80)

    # Select features for anomaly detection
    anomaly_features = ['Total Payments', 'Base Pay', 'Overtime Pay',
                       'Payments Over Base Pay', '% Over Base Pay',
                       'Permanent Bonus Pay', 'Longevity Bonus Pay',
                       'Temporary Bonus Pay', 'Average Benefit Cost']

    X_anomaly = df[anomaly_features].values

    # Check if we have valid data
    if X_anomaly.sum() == 0:
        print("ERROR: All values are zero! Check data preprocessing.")
        return df, None, None

    print(f"\nData Summary:")
    print(f"  Features used: {len(anomaly_features)}")
    print(f"  Samples: {len(X_anomaly)}")
    print(f"  Feature ranges:")
    for i, feat in enumerate(anomaly_features):
        print(f"    {feat}: ${X_anomaly[:, i].min():,.2f} to ${X_anomaly[:, i].max():,.2f}")

    # Standardize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_anomaly)
    X_tensor = torch.FloatTensor(X_scaled).to(device)

    # Create DataLoader
    dataset = TensorDataset(X_tensor, X_tensor)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    # Initialize model
    input_dim = X_scaled.shape[1]
    model = PayrollAutoencoder(input_dim, encoding_dim=encoding_dim).to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # Train autoencoder
    print(f"\nTraining autoencoder...")
    print(f"  Device: {device}")
    print(f"  Epochs: {epochs}")
    print(f"  Batch size: {batch_size}")

    model.train()
    for epoch in range(epochs):
        total_loss = 0
        for batch_X, _ in dataloader:
            optimizer.zero_grad()
            reconstructed = model(batch_X)
            loss = criterion(reconstructed, batch_X)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        if (epoch + 1) % 10 == 0:
            avg_loss = total_loss / len(dataloader)
            print(f"  Epoch [{epoch+1}/{epochs}], Loss: {avg_loss:.6f}")

    # Detect anomalies
    model.eval()
    with torch.no_grad():
        reconstructed = model(X_tensor)
        reconstruction_errors = torch.mean((X_tensor - reconstructed) ** 2, dim=1)
        reconstruction_errors = reconstruction_errors.cpu().numpy()

    # Set threshold at specified percentile
    threshold = np.percentile(reconstruction_errors, anomaly_percentile)
    anomalies = reconstruction_errors > threshold

    print(f"\nAnomaly Detection Results:")
    print(f"  Threshold ({anomaly_percentile}th percentile): {threshold:.6f}")
    print(f"  Number of anomalies detected: {anomalies.sum()} ({100*anomalies.sum()/len(anomalies):.2f}%)")

    # Add anomaly scores to dataframe
    df['anomaly_score'] = reconstruction_errors
    df['is_anomaly'] = anomalies

    # Show top anomalies
    print(f"\nTop 10 Anomalous Pay Patterns:")
    anomaly_df = df[anomalies].sort_values('anomaly_score', ascending=False).head(10)
    display_cols = ['Department Title', 'Job Class Title', 'Base Pay',
                   'Total Payments', 'Overtime Pay', '% Over Base Pay', 'anomaly_score']
    print(anomaly_df[display_cols].to_string())

    # Summary statistics
    print(f"\nAnomaly Statistics:")
    print(f"  Mean anomaly score: {reconstruction_errors.mean():.6f}")
    print(f"  Std anomaly score: {reconstruction_errors.std():.6f}")
    print(f"  Max anomaly score: {reconstruction_errors.max():.6f}")

    return df, model, threshold


def main():
    """Run anomaly detection standalone"""
    print(f"Using device: {device}\n")

    # Load data
    df = load_and_preprocess_data('data/data.csv')

    # Detect anomalies
    df, model, threshold = detect_anomalies(df)

    if model is not None:
        print("\n✓ Anomaly detection completed successfully!")

        # Save results
        anomalies = df[df['is_anomaly'] == True]
        anomalies.to_csv('anomaly_results.csv', index=False)
        print(f"✓ Anomalies saved to 'anomaly_results.csv'")


if __name__ == "__main__":
    main()
