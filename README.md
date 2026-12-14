# Employee Attrition Analytics & XGBoost Prediction App

A Flask + Plotly + XGBoost web application for exploring HR attrition analytics and running live employee attrition risk predictions.

## Run Locally

```bash
pip install -r requirements.txt
python flask_app.py
```

Open `http://127.0.0.1:5000` in your browser.

## Deploy to a Public Web Link

Because this app runs Python (`scikit-learn` / `xgboost`) on the backend, it cannot run on static GitHub Pages alone. Deploy directly from this GitHub repository using either:

### Option A: Render (`render.yaml` included)
1. Go to [render.com](https://render.com) and sign in with GitHub.
2. Click **New + → Blueprint** (or **Web Service**), connect `Amalbiju27/Employee-Attribution`, and deploy.
3. Render automatically builds from `requirements.txt` and starts `gunicorn flask_app:app`.

### Option B: Hugging Face Spaces (`Dockerfile` included)
1. Go to [huggingface.co/new-space](https://huggingface.co/new-space), choose **Docker** SDK (blank), and link/push this repository.
2. Hugging Face Spaces builds the `Dockerfile` and exposes your live app URL.
