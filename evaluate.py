import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

model = joblib.load("models/best_model.joblib")

df = pd.read_csv("data/ai_job_dataset.csv")
X = df.drop(columns=["salary_usd"])
y = df["salary_usd"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

pred = model.predict(X_test)
errors = X_test.copy()
errors["actual"] = y_test
errors["predicted"] = pred
errors["abs_error"] = (errors["actual"] - errors["predicted"]).abs()

print("Error by experience level:")
print(errors.groupby("experience_level")["abs_error"].agg(["count", "mean"]).round(0))

print("\n10 biggest errors:")
cols = ["job_title", "experience_level", "years_experience", "actual", "predicted", "abs_error"]
print(errors.nlargest(10, "abs_error")[cols].round(0))

result = permutation_importance(
    model, X_test, y_test, n_repeats=5, random_state=42,
    scoring="neg_mean_absolute_error",
)
importance = pd.Series(result.importances_mean, index=X_test.columns)
importance = importance.sort_values(ascending=False)
print("\nPermutation importance (MAE increase in USD when the column is shuffled):")
print(importance.round(0).head(12))

importance.head(10).sort_values().plot(kind="barh", color="#297a88")
plt.title("What the model relies on")
plt.xlabel("Increase in MAE (USD) when shuffled")
plt.tight_layout()
plt.savefig("charts/permutation_importance.png")
plt.close()

plt.scatter(y_test, pred, alpha=0.2, s=10)
limits = [y_test.min(), y_test.max()]
plt.plot(limits, limits, "r--")
plt.xlabel("Actual salary (USD)")
plt.ylabel("Predicted salary (USD)")
plt.title("Actual vs predicted")
plt.tight_layout()
plt.savefig("charts/actual_vs_predicted.png")
plt.close()