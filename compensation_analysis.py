"""
Compensation Analysis Module
Analyzes fair pay and identifies compensation inequities
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from data_preprocessing import load_and_preprocess_data


# Set random seed for reproducibility
torch.manual_seed(42)
np.random.seed(42)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def analyze_compensation_fairness(df, underpaid_threshold=-20, overpaid_threshold=20, training_epochs=50):
    """
    Analyze compensation fairness across departments and job titles

    Args:
        df: DataFrame with payroll data
        underpaid_threshold: Percentage below expected to flag as underpaid (default -20%)
        overpaid_threshold: Percentage above expected to flag as overpaid (default 20%)
        training_epochs: Number of epochs to train fairness model

    Returns:
        DataFrame with fairness analysis
    """
    print("\n" + "="*80)
    print("COMPENSATION ANALYSIS - Fair Pay Evaluation")
    print("="*80)

    # Filter to full-time employees for fair comparison
    df_full_time = df[df['Employment Type'] == 'Full Time'].copy()

    print(f"\nAnalyzing {len(df_full_time)} full-time employees...")

    if df['Total Payments'].sum() == 0:
        print("ERROR: All Total Payments are zero! Check data preprocessing.")
        return None

    # 1. Pay disparity by department
    print(f"\n" + "="*80)
    print("PAY STATISTICS BY DEPARTMENT (Top 10 by Average Pay)")
    print("="*80)

    dept_stats = df_full_time.groupby('Department Title').agg({
        'Total Payments': ['mean', 'median', 'std', 'count'],
        'Base Pay': 'mean',
        '% Over Base Pay': 'mean'
    }).round(2)
    dept_stats.columns = ['Avg Total Pay', 'Median Total Pay', 'Std Dev', 'Count', 'Avg Base Pay', 'Avg % Over Base']
    dept_stats = dept_stats.sort_values('Avg Total Pay', ascending=False)
    print(dept_stats.head(10).to_string())

    # 2. Pay equity by job title (identify underpaid/overpaid positions)
    print(f"\n" + "="*80)
    print("PAY STATISTICS BY JOB TITLE (Top 10 Most Common)")
    print("="*80)

    job_counts = df_full_time['Job Class Title'].value_counts()
    top_jobs = job_counts.head(10).index

    job_stats = df_full_time[df_full_time['Job Class Title'].isin(top_jobs)].groupby('Job Class Title').agg({
        'Total Payments': ['mean', 'median', 'std', 'count'],
        '% Over Base Pay': 'mean',
        'Overtime Pay': 'mean'
    }).round(2)
    job_stats.columns = ['Avg Total Pay', 'Median Total Pay', 'Std Dev', 'Count', 'Avg % Over Base', 'Avg Overtime']
    job_stats = job_stats.sort_values('Avg Total Pay', ascending=False)
    print(job_stats.to_string())

    # 3. Identify pay inequity using neural network
    print(f"\n" + "="*80)
    print("FAIR PAY PREDICTION MODEL")
    print("="*80)

    # Prepare data for fair pay model
    le_job_fair = LabelEncoder()
    df_full_time['job_encoded_fair'] = le_job_fair.fit_transform(df_full_time['Job Class Title'])

    # Features: job title, years, base pay expectations
    X_fair = df_full_time[['job_encoded_fair', 'Year', 'Projected Annual Salary']].values
    y_fair = df_full_time['Total Payments'].values.reshape(-1, 1)

    # Train simple model to predict expected pay
    scaler_X_fair = StandardScaler()
    scaler_y_fair = StandardScaler()

    X_fair_scaled = scaler_X_fair.fit_transform(X_fair)
    y_fair_scaled = scaler_y_fair.fit_transform(y_fair)

    X_train_f, X_test_f, y_train_f, y_test_f = train_test_split(
        X_fair_scaled, y_fair_scaled, test_size=0.2, random_state=42
    )

    X_train_f_tensor = torch.FloatTensor(X_train_f).to(device)
    y_train_f_tensor = torch.FloatTensor(y_train_f).to(device)
    X_test_f_tensor = torch.FloatTensor(X_test_f).to(device)

    # Simple fairness model
    fairness_model = nn.Sequential(
        nn.Linear(3, 64),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(64, 32),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(32, 16),
        nn.ReLU(),
        nn.Linear(16, 1)
    ).to(device)

    criterion = nn.MSELoss()
    optimizer = optim.Adam(fairness_model.parameters(), lr=0.001)

    # Train
    print(f"Training fairness model...")
    print(f"  Device: {device}")
    print(f"  Epochs: {training_epochs}")

    fairness_model.train()
    for epoch in range(training_epochs):
        optimizer.zero_grad()
        predictions = fairness_model(X_train_f_tensor)
        loss = criterion(predictions, y_train_f_tensor)
        loss.backward()
        optimizer.step()

        if (epoch + 1) % 10 == 0:
            fairness_model.eval()
            with torch.no_grad():
                val_pred = fairness_model(X_test_f_tensor)
                val_loss = criterion(val_pred, torch.FloatTensor(y_test_f).to(device)).item()
            fairness_model.train()
            print(f"  Epoch [{epoch+1}/{training_epochs}], Train Loss: {loss.item():.6f}, Val Loss: {val_loss:.6f}")

    # Predict expected fair pay
    fairness_model.eval()
    with torch.no_grad():
        expected_pay_scaled = fairness_model(
            torch.FloatTensor(scaler_X_fair.transform(X_fair)).to(device)
        ).cpu().numpy()

    expected_pay = scaler_y_fair.inverse_transform(expected_pay_scaled).flatten()
    actual_pay = y_fair.flatten()

    # Calculate pay gap
    pay_gap = actual_pay - expected_pay
    pay_gap_pct = (pay_gap / expected_pay) * 100

    df_full_time['expected_pay'] = expected_pay
    df_full_time['pay_gap'] = pay_gap
    df_full_time['pay_gap_pct'] = pay_gap_pct

    # Identify significantly underpaid and overpaid
    underpaid = df_full_time[df_full_time['pay_gap_pct'] < underpaid_threshold].sort_values('pay_gap_pct')
    overpaid = df_full_time[df_full_time['pay_gap_pct'] > overpaid_threshold].sort_values('pay_gap_pct', ascending=False)

    print(f"\n" + "="*80)
    print(f"POTENTIALLY UNDERPAID EMPLOYEES (>{abs(underpaid_threshold)}% below expected)")
    print("="*80)
    print(f"Total: {len(underpaid)} employees")

    if len(underpaid) > 0:
        print(f"\nTop 10 Most Underpaid:")
        display_cols = ['Department Title', 'Job Class Title', 'Total Payments',
                       'expected_pay', 'pay_gap', 'pay_gap_pct']
        print(underpaid[display_cols].head(10).to_string(index=False))

        # Summary by department
        print(f"\nUnderpaid Employees by Department:")
        underpaid_by_dept = underpaid.groupby('Department Title').agg({
            'pay_gap': ['count', 'mean'],
            'pay_gap_pct': 'mean'
        }).round(2)
        underpaid_by_dept.columns = ['Count', 'Avg Pay Gap ($)', 'Avg Pay Gap (%)']
        underpaid_by_dept = underpaid_by_dept.sort_values('Count', ascending=False)
        print(underpaid_by_dept.head(10).to_string())

    print(f"\n" + "="*80)
    print(f"POTENTIALLY OVERPAID EMPLOYEES (>{overpaid_threshold}% above expected)")
    print("="*80)
    print(f"Total: {len(overpaid)} employees")

    if len(overpaid) > 0:
        print(f"\nTop 10 Most Overpaid:")
        display_cols = ['Department Title', 'Job Class Title', 'Total Payments',
                       'expected_pay', 'pay_gap', 'pay_gap_pct']
        print(overpaid[display_cols].head(10).to_string(index=False))

        # Summary by department
        print(f"\nOverpaid Employees by Department:")
        overpaid_by_dept = overpaid.groupby('Department Title').agg({
            'pay_gap': ['count', 'mean'],
            'pay_gap_pct': 'mean'
        }).round(2)
        overpaid_by_dept.columns = ['Count', 'Avg Pay Gap ($)', 'Avg Pay Gap (%)']
        overpaid_by_dept = overpaid_by_dept.sort_values('Count', ascending=False)
        print(overpaid_by_dept.head(10).to_string())

    # Recommendations
    print(f"\n" + "="*80)
    print("COMPENSATION RECOMMENDATIONS")
    print("="*80)

    recommendations = []
    recommendations.append(f"1. Review {len(underpaid)} positions with pay significantly below expected levels")
    recommendations.append(f"2. Investigate {len(overpaid)} positions with pay significantly above expected levels")

    # Find departments with highest variance
    high_variance_depts = dept_stats.nlargest(3, 'Std Dev').index.tolist()
    recommendations.append(f"3. Standardize compensation in high-variance departments: {', '.join(high_variance_depts)}")

    # Find jobs with high overtime
    high_overtime_jobs = job_stats.nlargest(3, 'Avg Overtime').index.tolist()
    if high_overtime_jobs:
        recommendations.append(f"4. Review overtime policies for: {', '.join(high_overtime_jobs)}")

    # Overall pay equity
    avg_pay_gap_pct = abs(df_full_time['pay_gap_pct']).mean()
    recommendations.append(f"5. Average pay deviation from expected: {avg_pay_gap_pct:.2f}%")

    for rec in recommendations:
        print(f"  {rec}")

    return df_full_time


def main():
    """Run compensation analysis standalone"""
    print(f"Using device: {device}\n")

    # Load data
    df = load_and_preprocess_data('data/data.csv')

    # Analyze compensation
    df_analyzed = analyze_compensation_fairness(df)

    if df_analyzed is not None:
        print("\n" + "="*80)
        print("✓ Compensation analysis completed successfully!")
        print("="*80)

        # Save results
        df_analyzed.to_csv('compensation_analysis_results.csv', index=False)
        print("✓ Results saved to 'compensation_analysis_results.csv'")

        # Save underpaid and overpaid employees
        underpaid = df_analyzed[df_analyzed['pay_gap_pct'] < -20]
        overpaid = df_analyzed[df_analyzed['pay_gap_pct'] > 20]

        if len(underpaid) > 0:
            underpaid.to_csv('underpaid_employees.csv', index=False)
            print(f"✓ Underpaid employees saved to 'underpaid_employees.csv'")

        if len(overpaid) > 0:
            overpaid.to_csv('overpaid_employees.csv', index=False)
            print(f"✓ Overpaid employees saved to 'overpaid_employees.csv'")


if __name__ == "__main__":
    main()
