import os

import matplotlib.pyplot as plt
import pandas as pd

os.makedirs("charts", exist_ok=True)

df = pd.read_csv("data/ai_job_dataset.csv")

print("Shape:", df.shape)
print("\nColumn types:")
print(df.dtypes)
print("\nFirst rows (transposed):")
print(df.head(3).T)
print("\nMissing cells:", df.isna().sum().sum())
print("Duplicate rows:", df.duplicated().sum())

print("\nTarget: salary_usd")
print(df["salary_usd"].describe().round(0))

print("\nExperience levels:")
print(df["experience_level"].value_counts())

df["salary_usd"].plot(kind="hist", bins=40, color="#297a88", edgecolor="black")
plt.title("Salary distribution")
plt.xlabel("Salary (USD)")
plt.tight_layout()
plt.savefig("charts/salary_distribution.png")
plt.close()