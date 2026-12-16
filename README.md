# JobShield AI — Upgraded College Project

## Features added
- Job description risk analysis using TF-IDF + Logistic Regression and transparent warning-sign rules.
- Preliminary company consistency checks using the company name, website domain and recruiter email domain entered by the user.
- Local SQLite scan history (last 100 scans shown).
- Model evaluation page showing accuracy, precision, recall, F1-score and confusion matrix on a hold-out split.

## Run on Windows
Open this folder in VS Code, then in the terminal run:

```bat
python --version
pip install -r requirements.txt
python app.py
```

If `python` is not recognized but your Python launcher is available, try:

```bat
py -m pip install -r requirements.txt
py app.py
```

If the `python` command worked for installing packages but not for running the app, use the exact Python executable path that worked on your computer, followed by `app.py`.

Open `http://127.0.0.1:5000`.

## New pages
- `/` — analyzer
- `/history` — saved scans
- `/model-report` — hold-out model metrics

The SQLite database `jobshield_history.db` is created automatically in the project folder.

## Important limitations
This is an educational prototype. The included CSV is small and illustrative, so its predictions and evaluation metrics are not evidence of real-world fraud-detection accuracy. Company checks are not live company-registry, domain-ownership, or website-security verification. They only check information entered into the form for basic consistency. Always verify an employer independently. Never pay to get a job or share OTPs, passwords or banking PINs.

Before public deployment, change `app.secret_key`, use a production WSGI server, add input/rate limits, and obtain a larger verified and legally usable dataset.
