import json

import pandas as pd

from features import CATEGORICAL, SKILLS, split_skills

df = pd.read_csv("data/ai_job_dataset.csv")

options = {col: sorted(df[col].dropna().unique().tolist()) for col in CATEGORICAL}
options["skills"] = sorted({s for text in df[SKILLS] for s in split_skills(text)})

for col in ["years_experience", "job_description_length", "benefits_score"]:
    options[col] = {
        "min": float(df[col].min()),
        "max": float(df[col].max()),
        "median": float(df[col].median()),
    }

with open("options.json", "w") as f:
    json.dump(options, f, indent=2)
print("Saved options.json")