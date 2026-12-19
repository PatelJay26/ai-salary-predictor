import os

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from features import CATEGORICAL, NUMERIC, SKILLS, prepare_features, split_skills

df = pd.read_csv("data/ai_job_dataset.csv")
X = df.drop(columns=["salary_usd"])
y = df["salary_usd"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
cv = KFold(n_splits=5, shuffle=True, random_state=42)


def build_pipeline(use_skills, use_log):
    parts = [
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
    ]
    if use_skills:
        skill_encoder = CountVectorizer(
            tokenizer=split_skills, lowercase=False, binary=True, token_pattern=None
        )
        parts.append(("skills", skill_encoder, SKILLS))

    model = HistGradientBoostingRegressor(random_state=42)
    if use_log:
        model = TransformedTargetRegressor(
            regressor=model, func=np.log1p, inverse_func=np.expm1
        )
    return Pipeline([
        ("features", FunctionTransformer(prepare_features)),
        ("preprocess", ColumnTransformer(parts, sparse_threshold=0)),
        ("model", model),
    ])


variants = {
    "A: no skills, raw salary": (False, False),
    "B: + skill features": (True, False),
    "C: + skills + log salary": (True, True),
}

results = {}
for name, (use_skills, use_log) in variants.items():
    scores = cross_val_score(
        build_pipeline(use_skills, use_log), X_train, y_train,
        cv=cv, scoring="neg_mean_absolute_error",
    )
    results[name] = -scores.mean()
    print(f"{name:28s} CV MAE: ${-scores.mean():,.0f}")

best_name = min(results, key=results.get)
use_skills, use_log = variants[best_name]
print("\nBest variant:", best_name)

prefix = "model__regressor__" if use_log else "model__"
grid = {
    prefix + "learning_rate": [0.05, 0.1],
    prefix + "max_iter": [200, 400],
    prefix + "max_depth": [None, 6],
}
search = GridSearchCV(
    build_pipeline(use_skills, use_log), grid,
    cv=cv, scoring="neg_mean_absolute_error", n_jobs=-1,
)
search.fit(X_train, y_train)
print("Best settings:", search.best_params_)
print(f"Tuned CV MAE: ${-search.best_score_:,.0f}")

best = search.best_estimator_
pred = best.predict(X_test)
print(f"\nTest MAE: ${mean_absolute_error(y_test, pred):,.0f}")
print(f"Test R2:  {r2_score(y_test, pred):.4f}")

os.makedirs("models", exist_ok=True)
joblib.dump(best, "models/best_model.joblib")