# AI Salary Predictor

Predicting annual AI job salaries (USD) from job attributes with scikit-learn, plus a small Streamlit app.

**Dataset:** [Global AI Job Market & Salary Trends 2025](https://www.kaggle.com/datasets/bismasajjad/global-ai-job-market-and-salary-trends-2025) (CC0). The publisher describes it as **synthetic**, so these results do not show accuracy on real job offers.

## Background
This project started as a team assignment in my Machine Learning Essentials course, where my teammate and I built a salary prediction notebook before I was using GitHub. I created this repository later to rebuild the project as a clean, step-by-step codebase and publish it. The commit history is short because the repository was created when I uploaded the project, not when the original course work was done.

## How this version was built
I rebuilt the code in this repository with the help of an AI assistant (Claude). I ran every script, checked the numbers, and wrote up the findings myself. Compared with the course notebook, I added new experiments (skill features, a log transform of the salary, permutation importance) and a Streamlit app.

## Results
| Model | 5-fold CV MAE |
|-------|---------------|
| Mean baseline | $46,833 |
| Linear Regression | $17,092 |
| Random Forest | $14,953 |
| Gradient Boosting | $14,928 |
| HistGradientBoosting (final) | $14,468 |

The final model reaches a **test MAE of $14,739** and an **R² of 0.886** on a held-out 20% test set. Its error is about 69% lower than the mean baseline.

MAE (mean absolute error) is the average size of the prediction error in dollars. R² is the share of salary variation the model explains compared with always predicting the average. It is not "88% accuracy".

![Actual vs predicted salary](charts/actual_vs_predicted.png)

## What I found
- The model relies mainly on three columns: years of experience, company location and company size (permutation importance).
- Errors are largest for executive roles (MAE about $28k, against $7k to $13k for the other levels). These roles have higher and more spread-out salaries, and their biggest errors go in both directions, so this looks like noise and not a bias.
- **Did not help:** one feature per skill, a log transform of the salary, and hyperparameter tuning. Each changed the CV error by less than $20, which is less than the noise between folds.
- The error stays near $14.5k across three different model families, which suggests the remaining variation is mostly noise in the synthetic data.

![What the model relies on](charts/permutation_importance.png)

## Method
- 80/20 train/test split before any modelling. The test set is used once, for the final model.
- One scikit-learn `Pipeline`: feature engineering, scaling, one-hot encoding, model. Everything is learned from the training data only, so there is no data leakage.
- Models are compared with 5-fold cross-validation (MAE).
- Excluded columns: `job_id`, `salary_currency`, `company_name`.
- Engineered features: posting month, days between posting and deadline, number of listed skills.

## Limitations
- The data is synthetic. Real salaries depend on factors that are not in this dataset.
- One random split and a small tuning grid.
- Permutation importance is shared between correlated columns (for example `experience_level` and `years_experience`), so a low value does not always mean a column is useless.
- The conclusions about which columns matter apply to this dataset only.

## How to run
1. Download `ai_job_dataset.csv` from Kaggle and put it in a `data/` folder.
2. Install the libraries:
   ```
   pip install -r requirements.txt
   ```
3. Compare the models:
   ```
   python train.py
   ```
4. Train and save the final model (creates `models/best_model.joblib`):
   ```
   python improve.py
   ```
5. Error analysis and charts:
   ```
   python evaluate.py
   ```
6. Build the dropdown options and start the app:
   ```
   python make_options.py
   streamlit run app.py
   ```

## Project structure
| File | Purpose |
|------|---------|
| `explore.py` | first look at the data |
| `features.py` | feature engineering |
| `train.py` | baseline and model comparison |
| `improve.py` | skill features, log target, tuning, saves the model |
| `evaluate.py` | error analysis and permutation importance |
| `make_options.py`, `app.py` | Streamlit app |
| `requirements.txt` | Python libraries |

## What I learned
- Splitting the data first and using pipelines to prevent leakage
- Comparing models against a baseline with cross-validation
- Testing ideas honestly, including the ones that did not help
- Analysing errors by group and using permutation importance
- Building a small web app around a saved model
- Working with Git and GitHub