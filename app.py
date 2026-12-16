from flask import Flask, render_template, request, redirect, url_for, flash
from pathlib import Path
from urllib.parse import urlparse
import sqlite3
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

app = Flask(__name__)
app.secret_key = "change-this-secret-key-before-deployment"

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "sample_jobs.csv"
DB_PATH = BASE_DIR / "jobshield_history.db"

def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    with get_db() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS scans (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                description TEXT NOT NULL,
                company_name TEXT,
                website TEXT,
                contact_email TEXT,
                score INTEGER NOT NULL,
                verdict TEXT NOT NULL,
                flags TEXT NOT NULL,
                company_checks TEXT NOT NULL,
                model_estimate INTEGER NOT NULL
            )
        """)

def train_demo_model():
    data = pd.read_csv(DATA_PATH)
    required = {"description", "label"}
    if not required.issubset(data.columns):
        raise ValueError("sample_jobs.csv must contain description and label columns")
    model = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), stop_words="english")),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced"))
    ])
    model.fit(data["description"].astype(str), data["label"].astype(int))
    return model

model = train_demo_model()

RISK_RULES = {
    "Upfront registration/training fee": [
        "registration fee", "pay a fee", "training fee", "security deposit",
        "pay first", "payment required", "joining fee", "processing fee"
    ],
    "Unrealistic salary or guaranteed income": [
        "guaranteed income", "earn 5000 per day", "earn 10000 per day",
        "no experience required high salary", "100% placement guaranteed"
    ],
    "Pressure or urgency language": [
        "limited slots", "apply immediately", "today only", "urgent hiring",
        "last chance", "act now"
    ],
    "Sensitive information request": [
        "share your otp", "send otp", "bank password", "card number",
        "upi pin", "aadhaar number"
    ],
    "Unprofessional contact method": [
        "contact on telegram only", "whatsapp only", "message personal number"
    ]
}

FREE_EMAIL_DOMAINS = {
    "gmail.com", "yahoo.com", "outlook.com", "hotmail.com",
    " rediffmail.com", "icloud.com"
}

def domain_from_url(value):
    value = (value or "").strip()
    if not value:
        return ""
    candidate = value if "://" in value else "https://" + value
    try:
        return (urlparse(candidate).hostname or "").lower().removeprefix("www.")
    except ValueError:
        return ""

def check_company(company_name, website, contact_email):
    checks = []
    website_domain = domain_from_url(website)
    email_domain = (contact_email.rsplit("@", 1)[-1].lower().strip()
                    if "@" in (contact_email or "") else "")

    if company_name.strip():
        checks.append(("Company name provided", "Company name was entered. This does not confirm registration.", "info"))
    else:
        checks.append(("Company name missing", "No company name was provided, so independent verification is difficult.", "warning"))

    if website_domain:
        if "." in website_domain and " " not in website_domain:
            checks.append(("Website format looks valid", f"Website domain entered: {website_domain}. The site itself has not been independently verified.", "info"))
        else:
            checks.append(("Website needs review", "The website address does not look like a valid domain.", "warning"))
    else:
        checks.append(("No company website", "No official website was supplied. Search for the employer's official careers page independently.", "warning"))

    if email_domain:
        if email_domain in FREE_EMAIL_DOMAINS:
            checks.append(("Personal email provider", f"The contact email uses {email_domain}, not an organization-specific domain. This is a caution, not proof of fraud.", "warning"))
        elif website_domain and (email_domain == website_domain or email_domain.endswith("." + website_domain)):
            checks.append(("Email and website domains match", "The email domain matches the entered website domain. This is only a consistency check.", "info"))
        elif website_domain:
            checks.append(("Email and website domains differ", f"Email domain ({email_domain}) differs from website domain ({website_domain}); verify using contact details found independently.", "warning"))
        else:
            checks.append(("Organization email supplied", f"Email domain entered: {email_domain}. Ownership has not been verified.", "info"))
    else:
        checks.append(("No contact email", "No recruiter email was supplied for a domain comparison.", "warning"))

    return checks

def analyze_text(description, company_name="", website="", contact_email=""):
    cleaned = description.strip()
    probability_fake = float(model.predict_proba([cleaned])[0][1])
    flags = []
    lower = cleaned.lower()

    for reason, phrases in RISK_RULES.items():
        if any(phrase in lower for phrase in phrases):
            flags.append(reason)

    company_checks = check_company(company_name, website, contact_email)
    company_warnings = sum(1 for _, _, level in company_checks if level == "warning")

    # Demo score combines a small illustrative model with transparent rules.
    score = round((probability_fake * 50) + (min(len(flags), 4) * 10) + min(company_warnings * 5, 15))
    score = max(0, min(100, score))

    if score >= 60:
        verdict, css_class = "High risk", "danger"
    elif score >= 35:
        verdict, css_class = "Needs verification", "warning"
    else:
        verdict, css_class = "Lower risk", "safe"

    if not flags:
        flags = ["No listed red-flag phrase detected. This does not prove the job is genuine."]

    return {
        "score": score,
        "verdict": verdict,
        "css_class": css_class,
        "flags": flags,
        "model_estimate": round(probability_fake * 100),
        "company_checks": company_checks
    }

def save_scan(description, company_name, website, contact_email, result):
    flags_text = "\n".join(result["flags"])
    checks_text = "\n".join(f"{name}: {detail}" for name, detail, _ in result["company_checks"])
    with get_db() as conn:
        conn.execute("""
            INSERT INTO scans
            (description, company_name, website, contact_email, score, verdict, flags, company_checks, model_estimate)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (description, company_name, website, contact_email, result["score"],
              result["verdict"], flags_text, checks_text, result["model_estimate"]))

@app.route("/", methods=["GET", "POST"])
def home():
    result = None
    description = ""
    company_name = website = contact_email = ""
    if request.method == "POST":
        description = request.form.get("description", "").strip()
        company_name = request.form.get("company_name", "").strip()
        website = request.form.get("website", "").strip()
        contact_email = request.form.get("contact_email", "").strip()
        if len(description) >= 30:
            result = analyze_text(description, company_name, website, contact_email)
            save_scan(description, company_name, website, contact_email, result)
        else:
            result = {"error": "Please enter at least 30 characters so the text can be analyzed."}
    return render_template("index.html", result=result, description=description,
                           company_name=company_name, website=website, contact_email=contact_email)

@app.route("/history")
def history():
    with get_db() as conn:
        scans = conn.execute("SELECT * FROM scans ORDER BY id DESC LIMIT 100").fetchall()
    return render_template("history.html", scans=scans)

@app.route("/history/clear", methods=["POST"])
def clear_history():
    with get_db() as conn:
        conn.execute("DELETE FROM scans")
    flash("Scan history cleared.")
    return redirect(url_for("history"))

@app.route("/model-report")
def model_report():
    data = pd.read_csv(DATA_PATH)
    X = data["description"].astype(str)
    y = data["label"].astype(int)
    if len(data) < 10 or y.nunique() < 2:
        return render_template("model_report.html", metrics=None, message="Not enough labelled examples to create a useful hold-out report.")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    evaluation_model = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), stop_words="english")),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced"))
    ])
    evaluation_model.fit(X_train, y_train)
    predictions = evaluation_model.predict(X_test)
    metrics = {
        "accuracy": round(accuracy_score(y_test, predictions) * 100, 1),
        "precision": round(precision_score(y_test, predictions, zero_division=0) * 100, 1),
        "recall": round(recall_score(y_test, predictions, zero_division=0) * 100, 1),
        "f1": round(f1_score(y_test, predictions, zero_division=0) * 100, 1),
        "matrix": confusion_matrix(y_test, predictions).tolist(),
        "test_count": len(y_test),
        "dataset_count": len(data)
    }
    return render_template("model_report.html", metrics=metrics, message=None)

init_db()

if __name__ == "__main__":
    app.run(debug=True)
