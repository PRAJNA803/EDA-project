import pandas as pd
import numpy as np

def clean_data():
    # 1. Load the data
    # Since there are duplicate headers in the middle of the file, we can read the CSV
    # and then clean rows that duplicate the header.
    df = pd.read_csv('sales_data.csv')
    print("=== Data Cleaning & EDA Report ===")
    print(f"Initial Dataset Shape: {df.shape}")

    # Remove rows that duplicate the header line
    df = df[df['Customer_ID'] != 'Customer_ID']

    # Convert numeric columns to their appropriate types
    df['Customer_ID'] = pd.to_numeric(df['Customer_ID'], errors='coerce')
    df['Age'] = pd.to_numeric(df['Age'], errors='coerce')
    df['Spending'] = pd.to_numeric(df['Spending'], errors='coerce')
    df['Visits_Per_Month'] = pd.to_numeric(df['Visits_Per_Month'], errors='coerce')

    # Drop duplicate rows
    initial_len = len(df)
    df = df.drop_duplicates(subset=['Customer_ID'])
    print(f"Dropped {initial_len - len(df)} duplicate rows.")

    # Check for missing values
    print("\nMissing values per column:")
    print(df.isnull().sum())

    # Impute missing values
    # Median is robust to outliers, so we use it for Age and Spending
    median_age = df['Age'].median()
    df['Age'] = df['Age'].fillna(median_age)

    median_spending = df['Spending'].median()
    df['Spending'] = df['Spending'].fillna(median_spending)

    print(f"\nImputed missing 'Age' values with median: {median_age}")
    print(f"Imputed missing 'Spending' values with median: {median_spending}")

    # Outlier detection and treatment
    print("\nSummary Statistics (with outliers):")
    print(df.describe())

    # Age values like 115, 120 and Spending values like 5000, 6000 are extreme outliers.
    # We will cap Age at 100 (replace with median) and Spending at 3000 (replace with median).
    age_outliers = df['Age'] > 100
    spending_outliers = df['Spending'] > 3000
    
    df.loc[age_outliers, 'Age'] = median_age
    df.loc[spending_outliers, 'Spending'] = median_spending

    print(f"\nHandled {age_outliers.sum()} Age outliers and {spending_outliers.sum()} Spending outliers.")

    print("\nSummary Statistics (after cleaning & outlier treatment):")
    print(df.describe())

    # Save cleaned dataset
    cleaned_file = 'cleaned_sales_data.csv'
    df.to_csv(cleaned_file, index=False)
    print(f"\nCleaned dataset successfully saved to '{cleaned_file}'")

if __name__ == '__main__':
    clean_data()
