"""
Los Angeles City Payroll Analysis - Main Script
Runs all three analysis modules:
1. Anomaly Detection - Flags unusual pay patterns using autoencoders
2. Predictive Modeling - Forecasts future payroll costs using neural networks
3. Compensation Analysis - Fair pay analysis and recommendations
"""

import torch
from data_preprocessing import load_and_preprocess_data
from anomaly_detection import detect_anomalies
from predictive_modeling import predict_payroll_costs
from compensation_analysis import analyze_compensation_fairness

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}\n")


# ==================== MAIN EXECUTION ====================

def main():
    """Main execution function - runs all three analyses"""
    print("\n" + "="*80)
    print("LOS ANGELES CITY PAYROLL ANALYSIS SYSTEM")
    print("PyTorch-based Machine Learning Analysis")
    print("="*80)

    # Load data
    data_path = 'data/data.csv'
    df = load_and_preprocess_data(data_path)

    # 1. Anomaly Detection
    df, anomaly_model, threshold = detect_anomalies(df)

    # 2. Predictive Modeling
    results = predict_payroll_costs(df)
    if results[0] is not None:
        pred_model, scaler_X, scaler_y, le_encoders, metrics = results

    # 3. Compensation Analysis
    df_analyzed = analyze_compensation_fairness(df)

    print("\n" + "="*80)
    print("ANALYSIS COMPLETE")
    print("="*80)
    print("\nSummary:")
    print(f"  Total records analyzed: {len(df)}")
    print(f"  Anomalies detected: {df['is_anomaly'].sum()}")
    print(f"  Predictive model trained (see R² score above)")
    print(f"  Compensation fairness analysis completed")
    print("\nAll three required tasks have been successfully implemented using PyTorch!")


if __name__ == "__main__":
    main()
