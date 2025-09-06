import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import shapiro
from scipy.stats.mstats import winsorize

file_path = 'MSFT Data.xlsx'  
df = pd.read_excel(file_path, sheet_name='WRDS Query Results')

df['Price'] = pd.to_numeric(df['Price - Close - Monthly (prccm)'], errors='coerce')
df = df.dropna(subset=['Price'])

df['Winsor_1pct'] = winsorize(df['Price'], limits=[0.01, 0.01])
df['Winsor_5pct'] = winsorize(df['Price'], limits=[0.05, 0.05])

df['LogRet_1pct'] = np.log(df['Winsor_1pct'] / df['Winsor_1pct'].shift(1))
df['LogRet_5pct'] = np.log(df['Winsor_5pct'] / df['Winsor_5pct'].shift(1))


df['LogPrice_1pct'] = np.log(df['Winsor_1pct'])
df['LogPrice_5pct'] = np.log(df['Winsor_5pct'])

def plot_hist(data, title, xlabel):
    plt.figure(figsize=(8, 4))
    sns.histplot(data.dropna(), bins=20, kde=True, color='Blue', edgecolor='black')
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.show()

plot_hist(df['LogRet_1pct'], "Log Return (Winsorized 1%)", "Return")
plot_hist(df['LogRet_5pct'], "Log Return (Winsorized 5%)", "Return")
plot_hist(df['LogPrice_1pct'], "Log Price (Winsorized 1%)", "Log Price")
plot_hist(df['LogPrice_5pct'], "Log Price (Winsorized 5%)", "Log Price")

print("Descriptive Statistics:\n")
print("Winsorized 1% Price:\n", df['Winsor_1pct'].describe())
print("\nWinsorized 5% Price:\n", df['Winsor_5pct'].describe())
print("\nLog Return (1%):\n", df['LogRet_1pct'].describe())
print("\nLog Return (5%):\n", df['LogRet_5pct'].describe())
print("\nLog Price (1%):\n", df['LogPrice_1pct'].describe())
print("\nLog Price (5%):\n", df['LogPrice_5pct'].describe())

print("\nNormality Test (Shapiro-Wilk):\n")
print("Log Return (1%) ->", shapiro(df['LogRet_1pct'].dropna()))
print("Log Return (5%) ->", shapiro(df['LogRet_5pct'].dropna()))
print("Log Price (1%) ->", shapiro(df['LogPrice_1pct'].dropna()))
print("Log Price (5%) ->", shapiro(df['LogPrice_5pct'].dropna()))
