import pandas as pd
import numpy as np
import sklearn.preprocessing
from sklearn.preprocessing import StandardScaler,MinMaxScaler,PolynomialFeatures

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

print("understanding datasets")

file_name="feature_engineering.csv"
if not os.path.exists(file_name):
    print(f"error:{file_name}is not found")
    exit()
    
df=pd.read_csv(file_name)

df = df[df['Customer_ID'] != 'Customer_ID']

df['Customer_ID'] = pd.to_numeric(df['Customer_ID'], errors='coerce')
df['Age'] = pd.to_numeric(df['Age'], errors='coerce')
df['Spending'] = pd.to_numeric(df['Spending'], errors='coerce')
df['Visits_Per_Month'] = pd.to_numeric(df['Visits_Per_Month'], errors='coerce')

print("successfully loaded")
print(f"shape of the dataset:Rows:{df.shape[0]}.Columns:{df.shape[1]}")

print(df.head())
print(df.tail())
print(df.describe())
print(df.info())
print("handling missing values")

print(df.isnull().sum())

mean_age=df['Age'].mean()
df['Age']=df['Age'].fillna(mean_age)
print(mean_age)

mean_spending=df['Spending'].mean()
df['Spending']=df['Spending'].fillna(mean_spending)
print(mean_spending)

plt.figure(figsize=(7,4))
df['Spending'].hist(bins=10,color='green',edgecolor='black')
plt.title('distribution of spending')
plt.xlabel('spending Amount')
plt.ylabel('Frequency of customers')
plt.show()

#correlation matrix

correlation = df.corr(numeric_only=True)

print(correlation)

print("Plotting Correlation Heatmap")
plt.figure(figsize=(7,4))
sns.heatmap(correlation,annot=True,cmap='coolwarm',fmt=".2f",linewidth=0.5)
plt.title("correlation Heatmap")
plt.tight_layout()
plt.show()

#Remove 
#sns.boxplot(x=df['Age'],color='lightgreen')
print("Removing outlier")
df=df[df['Age']<=100]
print(df.describe())
