"""Train the password strength model.
Uses data/data.csv (columns: password, strength with 0=weak,1=medium,2=strong)
if present (e.g. the Kaggle 'Password Strength Classifier' dataset),
otherwise generates a synthetic dataset so the project runs out of the box."""
import os, random, string, joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from features import extract

random.seed(42)
CSV = os.path.join(os.path.dirname(__file__), "..", "data", "data.csv")

def synthetic(n=6000):
    words = ["password", "qwerty", "admin", "welcome", "football", "lahore", "pakistan",
             "monkey", "dragon", "sunshine", "iloveyou", "letmein", "cricket", "karachi"]
    rows = []
    for _ in range(n):
        t = random.choice(["weak", "medium", "strong"])
        if t == "weak":
            p = random.choice([
                random.choice(words),
                random.choice(words) + str(random.randint(0, 99)),
                "".join(random.choices(string.digits, k=random.randint(4, 8))),
                "".join(random.choices(string.ascii_lowercase, k=random.randint(4, 7))),
                "123456789"[: random.randint(4, 9)]])
            y = 0
        elif t == "medium":
            p = (random.choice(words).capitalize() + str(random.randint(100, 9999))
                 if random.random() < .5 else
                 "".join(random.choices(string.ascii_letters + string.digits, k=random.randint(8, 10))))
            y = 1
        else:
            pool = string.ascii_letters + string.digits + "!@#$%^&*()-_=+"
            p = "".join(random.choices(pool, k=random.randint(12, 20)))
            y = 2
        rows.append((p, y))
    return pd.DataFrame(rows, columns=["password", "strength"])

if os.path.exists(CSV):
    df = pd.read_csv(CSV, on_bad_lines="skip").dropna()
    print("Using real dataset:", len(df), "rows")
else:
    df = synthetic()
    print("No data/data.csv found -> using synthetic data:", len(df), "rows")

X = [extract(str(p)) for p in df["password"]]
y = df["strength"].astype(int)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

model = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
model.fit(Xtr, ytr)
pred = model.predict(Xte)
print(classification_report(yte, pred, target_names=["weak", "medium", "strong"]))
print(confusion_matrix(yte, pred))
joblib.dump(model, os.path.join(os.path.dirname(__file__), "model.joblib"))
print("Saved model.joblib")
