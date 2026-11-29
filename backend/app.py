import os, joblib
from flask import Flask, request, jsonify
from flask_cors import CORS
from features import extract

app = Flask(__name__)
CORS(app)
model = joblib.load(os.path.join(os.path.dirname(__file__), "model.joblib"))
LABELS = ["weak", "medium", "strong"]

@app.post("/predict")
def predict():
    pw = (request.get_json(silent=True) or {}).get("password", "")
    if not pw:
        return jsonify(error="password is required"), 400
    feats = [extract(pw)]                       # preprocessing
    probs = model.predict_proba(feats)[0]       # model inference
    idx = int(probs.argmax())
    classes = list(model.classes_)
    return jsonify(strength=LABELS[classes[idx]],
                   confidence=round(float(probs[idx]), 3))

if __name__ == "__main__":
    app.run(port=5000, debug=True)
