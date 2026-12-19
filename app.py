import json
from datetime import date, timedelta

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="AI Salary Predictor")


@st.cache_resource
def load_model():
    return joblib.load("models/best_model.joblib")


@st.cache_data
def load_options():
    with open("options.json") as f:
        return json.load(f)


model = load_model()
options = load_options()

st.title("AI Job Salary Predictor")
st.caption(
    "Trained on a synthetic dataset. The estimate is a learning project, "
    "not advice for real salary decisions."
)

left, right = st.columns(2)

with left:
    job_title = st.selectbox("Job title", options["job_title"])
    experience_level = st.selectbox("Experience level", options["experience_level"])
    employment_type = st.selectbox("Employment type", options["employment_type"])
    company_location = st.selectbox("Company location", options["company_location"])
    company_size = st.selectbox("Company size", options["company_size"])
    employee_residence = st.selectbox("Employee residence", options["employee_residence"])
    education_required = st.selectbox("Education required", options["education_required"])
    industry = st.selectbox("Industry", options["industry"])

with right:
    years = options["years_experience"]
    years_experience = st.number_input(
        "Years of experience", min_value=0, max_value=int(years["max"]),
        value=int(years["median"]),
    )
    remote_ratio = st.select_slider("Remote ratio (%)", options=[0, 50, 100], value=50)
    description = options["job_description_length"]
    job_description_length = st.number_input(
        "Job description length", min_value=0, max_value=int(description["max"]),
        value=int(description["median"]),
    )
    benefits = options["benefits_score"]
    benefits_score = st.slider(
        "Benefits score", min_value=benefits["min"], max_value=benefits["max"],
        value=benefits["median"],
    )
    posting_date = st.date_input("Posting date", value=date.today())
    deadline = st.date_input("Application deadline", value=date.today() + timedelta(days=30))
    skills = st.multiselect("Required skills", options["skills"], default=options["skills"][:3])

if st.button("Predict salary"):
    if not skills:
        st.warning("Choose at least one skill.")
    elif deadline < posting_date:
        st.error("The deadline must be after the posting date.")
    else:
        row = {
            "job_title": job_title,
            "experience_level": experience_level,
            "employment_type": employment_type,
            "company_location": company_location,
            "company_size": company_size,
            "employee_residence": employee_residence,
            "education_required": education_required,
            "industry": industry,
            "remote_ratio": remote_ratio,
            "years_experience": years_experience,
            "job_description_length": job_description_length,
            "benefits_score": benefits_score,
            "posting_date": posting_date.isoformat(),
            "application_deadline": deadline.isoformat(),
            "required_skills": ", ".join(skills),
        }
        estimate = model.predict(pd.DataFrame([row]))[0]
        st.metric("Estimated annual salary (USD)", f"${estimate:,.0f}")
        st.caption("On the test data, the model's predictions were off by about $14.7k on average.")