"""
Data preprocessing module for Los Angeles City Payroll Analysis
Handles loading and cleaning of payroll data
"""

import pandas as pd
import numpy as np


def clean_currency(value):
    """Remove $ and commas from currency strings and convert to float"""
    if pd.isna(value) or value == '':
        return 0.0
    if isinstance(value, (int, float)):
        return float(value)
    # Remove $, commas, and whitespace
    cleaned = str(value).replace('$', '').replace(',', '').strip()
    try:
        return float(cleaned)
    except:
        return 0.0


def clean_percentage(value):
    """Remove % sign and convert to float"""
    if pd.isna(value) or value == '':
        return 0.0
    if isinstance(value, (int, float)):
        return float(value)
    # Remove % and whitespace
    cleaned = str(value).replace('%', '').strip()
    try:
        return float(cleaned)
    except:
        return 0.0


def load_and_preprocess_data(file_path, verbose=True):
    """
    Load and preprocess the payroll dataset

    Args:
        file_path: Path to CSV file
        verbose: Whether to print preprocessing information

    Returns:
        Cleaned pandas DataFrame
    """
    if verbose:
        print("="*80)
        print("LOADING AND PREPROCESSING DATA")
        print("="*80)

    df = pd.read_csv(file_path)

    if verbose:
        print(f"Dataset shape: {df.shape}")
        print(f"\nFirst few rows:")
        print(df.head())

    # Define columns that contain currency values
    currency_columns = [
        'Projected Annual Salary', 'Q1 Payments', 'Q2 Payments',
        'Q3 Payments', 'Q4 Payments', 'Payments Over Base Pay',
        'Total Payments', 'Base Pay', 'Permanent Bonus Pay',
        'Longevity Bonus Pay', 'Temporary Bonus Pay', 'Lump Sum Pay',
        'Overtime Pay', 'Other Pay & Adjustments', 'Other Pay (Payroll Explorer)',
        'Average Health Cost', 'Average Dental Cost',
        'Average Basic Life', 'Average Benefit Cost', 'Hourly or Event Rate'
    ]

    # Clean currency columns
    for col in currency_columns:
        if col in df.columns:
            df[col] = df[col].apply(clean_currency)

    # Clean percentage column
    if '% Over Base Pay' in df.columns:
        df['% Over Base Pay'] = df['% Over Base Pay'].apply(clean_percentage)

    # Fill missing categorical values
    categorical_columns = ['Department Title', 'Job Class Title', 'Employment Type', 'MOU Title']
    for col in categorical_columns:
        if col in df.columns:
            df[col] = df[col].fillna('Unknown')

    if verbose:
        print(f"\nCleaned dataset shape: {df.shape}")
        print(f"\nBasic statistics:")
        stats_cols = ['Total Payments', 'Base Pay', 'Overtime Pay', '% Over Base Pay']
        print(df[stats_cols].describe())

        # Show data quality
        print(f"\nData Quality Check:")
        print(f"  Total Payments > 0: {(df['Total Payments'] > 0).sum()} records")
        print(f"  Mean Total Payments: ${df['Total Payments'].mean():,.2f}")
        print(f"  Median Total Payments: ${df['Total Payments'].median():,.2f}")

    return df


if __name__ == "__main__":
    # Test the preprocessing
    df = load_and_preprocess_data('data/data.csv')
    print(f"\n✓ Data loaded successfully!")
    print(f"✓ Total records: {len(df)}")
    print(f"✓ Records with payments > $0: {(df['Total Payments'] > 0).sum()}")
