import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Detect file path dynamically (look in current dir, then parent dir)
def find_data_file(target_name):
    if os.path.exists(target_name):
        return target_name
    parent_path = os.path.join('..', target_name)
    if os.path.exists(parent_path):
        return parent_path
    return None

filename = find_data_file('cleaned_sales_data.csv') or find_data_file('sales_data.csv')

if not filename:
    print("Error: Could not find sales_data.csv or cleaned_sales_data.csv in current or parent directory.")
    exit(1)

print(f"Loading dataset from: {os.path.abspath(filename)}")
df = pd.read_csv(filename)

# Basic EDA
print("\n=== Dataset Overview ===")
print(df.info())

print("\n=== Basic Statistics ===")
print(df.describe())

print("\n=== Average Spending and Visits by City ===")
city_summary = df.groupby('City').agg(
    Average_Spending=('Spending', 'mean'),
    Average_Visits=('Visits_Per_Month', 'mean'),
    Customer_Count=('Customer_ID', 'count')
).reset_index()
print(city_summary)

# Correlation analysis
print("\n=== Correlation Matrix ===")
numeric_cols = df.select_dtypes(include=['number']).columns
correlation = df[numeric_cols].corr()
print(correlation)

# Plotting
plt.figure(figsize=(10, 6))
sns.barplot(data=city_summary, x='City', y='Average_Spending', hue='City', legend=False, palette='viridis')
plt.title('Average Spending by City')
plt.xlabel('City')
plt.ylabel('Average Spending ($)')
plt.tight_layout()

# Save plot in the same directory as the script
script_dir = os.path.dirname(os.path.abspath(__file__))
plot_path = os.path.join(script_dir, 'spending_by_city.png')
plt.savefig(plot_path)
print(f"\nPlot saved successfully to: {plot_path}")
