import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from features import CATEGORICAL, NUMERIC, prepare_features

df = pd.read_csv("data/ai_job_dataset.csv")
X = df.drop(columns=["salary_usd"])
y = df["salary_usd"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


def build_pipeline(model):
    preprocess = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
    ])
    return Pipeline([
        ("features", FunctionTransformer(prepare_features)),
        ("preprocess", preprocess),
        ("model", model),
    ])


models = {
    "Baseline (mean)": DummyRegressor(strategy="mean"),
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(
        n_estimators=100, min_samples_leaf=2, random_state=42, n_jobs=-1
    ),
    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42
    ),
}

cv = KFold(n_splits=5, shuffle=True, random_state=42)
results = {}

for name, model in models.items():
    scores = cross_val_score(
        build_pipeline(model), X_train, y_train,
        cv=cv, scoring="neg_mean_absolute_error",
    )
    results[name] = -scores.mean()
    print(f"{name:20s} CV MAE: ${-scores.mean():,.0f}  (+/- {scores.std():,.0f})")

best_name = min(results, key=results.get)
print("\nBest model by cross-validation:", best_name)

best = build_pipeline(models[best_name])
best.fit(X_train, y_train)
pred = best.predict(X_test)

print(f"Test MAE: ${mean_absolute_error(y_test, pred):,.0f}")
print(f"Test R2:  {r2_score(y_test, pred):.4f}")