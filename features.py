import pandas as pd

NUMERIC = [
    "remote_ratio", "years_experience", "job_description_length",
    "benefits_score", "posting_month", "deadline_days", "skill_count",
]
CATEGORICAL = [
    "job_title", "experience_level", "employment_type", "company_location",
    "company_size", "employee_residence", "education_required", "industry",
]
SKILLS = "required_skills"


def prepare_features(df):
    d = df.copy()
    posted = pd.to_datetime(d["posting_date"])
    deadline = pd.to_datetime(d["application_deadline"])
    d["posting_month"] = posted.dt.month
    d["deadline_days"] = (deadline - posted).dt.days
    d["skill_count"] = d[SKILLS].str.split(",").str.len()
    return d[NUMERIC + CATEGORICAL + [SKILLS]]


def split_skills(text):
    return [skill.strip() for skill in text.split(",")]