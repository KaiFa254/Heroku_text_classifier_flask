# Heroku Text Classifier (Flask)

A minimal Flask app that serves a trained scikit-learn / imbalanced-learn text classification pipeline.

## 1) Export your trained pipeline

In your notebook or training script (after `multi_best_pipeline_tuned` is fit):

```python
from joblib import dump
dump(multi_best_pipeline_tuned, "model.joblib")
```

Place the resulting file at: `models/model.joblib` in this project.

## 2) Create and activate a virtual environment (local dev)

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py
# open http://127.0.0.1:5000
```

## 3) Heroku prerequisites

- Create a Heroku account and install the Heroku CLI: https://devcenter.heroku.com/articles/heroku-cli
- You need a paid dyno (Eco or higher). There is no free tier.

## 4) Deploy to Heroku (via Git)

```bash
# Login
heroku login

# Create the app (choose a unique app name, e.g., kai-text-clf)
heroku create kai-text-clf

# Confirm Python version detection
# Heroku uses .python-version -> edit to your desired minor version (e.g., 3.13)
# Commit code
git init
git add .
git commit -m "Initial commit: Flask text classifier"

# Set Heroku remote and push
heroku git:remote -a kai-text-clf
git push heroku main  # if your branch is 'main'
# or: git push heroku HEAD:main

# Ensure a dyno is running
heroku ps:scale web=1

# Open the app
heroku open
# Check logs if needed
heroku logs --tail
```

## 5) API usage

- Health check: `GET /health` → `{ "status": "ok" }`
- Predict (JSON): `POST /predict` with body:
```json
{"texts": ["Your message here"]}
```

## Notes

- The joblib file must be created with the **same major/minor library versions** as your server to avoid pickle compatibility issues. For reliability, you can generate your requirements from your training env:

```bash
pip freeze > requirements.txt
```

- Security: Never accept untrusted pickle files. Only load models you created.
- Performance: This simple dyno loads the model once at startup. Scale up if traffic grows: `heroku ps:scale web=2`.
