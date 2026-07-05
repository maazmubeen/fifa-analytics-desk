"""
FIFA Ranking Classifier - Flask backend
Trains a classification model on an uploaded fifa_ranking.csv (or match-level CSV),
auto-detecting the right target (match result / goals bucket / rank tier), then
serves a /predict endpoint for the frontend dashboard.
"""
import io
import traceback

import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

app = Flask(__name__, static_folder="../frontend/static", template_folder="../frontend/templates")
CORS(app)

# ---------------------------------------------------------------------------
# In-memory model store (fine for a workshop demo; swap for persistence in prod)
# ---------------------------------------------------------------------------
STATE = {
    "model": None,
    "scaler": None,
    "uses_scaling": False,
    "label_encoders": {},   # per categorical feature column
    "target_encoder": None,
    "feature_columns": [],
    "numeric_columns": [],
    "categorical_columns": [],
    "target_mode": None,
    "target_names": [],
    "feature_meta": {},     # column -> {type, min, max, options}
}

CANDIDATE_HOME_GOALS = ['home_score', 'home_goals', 'home_team_goals', 'goals_home', 'score_home']
CANDIDATE_AWAY_GOALS = ['away_score', 'away_goals', 'away_team_goals', 'goals_away', 'score_away']
CANDIDATE_SINGLE_GOALS = ['goals', 'total_goals', 'goal_count', 'score']
NON_FEATURE_COLS = ['rank_date', 'date', 'country_full', 'country_abbrv', 'home_team', 'away_team',
                     'team', 'country', 'match_id', 'id', 'name']


def detect_target_mode(df):
    home_col = next((c for c in CANDIDATE_HOME_GOALS if c in df.columns), None)
    away_col = next((c for c in CANDIDATE_AWAY_GOALS if c in df.columns), None)
    single_col = next((c for c in CANDIDATE_SINGLE_GOALS if c in df.columns), None)

    if home_col and away_col:
        return "match_result", {"home_col": home_col, "away_col": away_col}
    elif single_col:
        return "goals_bucket", {"single_col": single_col}
    else:
        rank_col = next((c for c in ['rank', 'ranking', 'position'] if c in df.columns), df.columns[0])
        return "rank_tier", {"rank_col": rank_col}


def build_target(df, mode, cols):
    df = df.copy()
    if mode == "match_result":
        h, a = cols["home_col"], cols["away_col"]
        df = df.dropna(subset=[h, a])

        def result_label(row):
            if row[h] > row[a]:
                return "Win"
            elif row[h] < row[a]:
                return "Loss"
            return "Draw"

        df["target"] = df.apply(result_label, axis=1)
        drop_cols = [h, a]
    elif mode == "goals_bucket":
        s = cols["single_col"]
        df = df.dropna(subset=[s])
        df["target"] = pd.cut(df[s], bins=[-1, 1, 3, df[s].max() + 1], labels=["Low", "Medium", "High"])
        drop_cols = [s]
    else:
        r = cols["rank_col"]
        df = df.dropna(subset=[r])

        def tier_label(v):
            if v <= 10:
                return "Top10"
            elif v <= 50:
                return "Top50"
            return "Rest"

        df["target"] = df[r].apply(tier_label)
        drop_cols = []

    return df, drop_cols


@app.route("/")
def index():
    return send_from_directory(app.template_folder, "index.html")


@app.route("/api/train", methods=["POST"])
def train():
    try:
        if "file" not in request.files:
            return jsonify({"error": "No file uploaded. Field name must be 'file'."}), 400

        file = request.files["file"]
        raw = file.read()
        df = pd.read_csv(io.BytesIO(raw))

        if df.shape[0] < 20:
            return jsonify({"error": "Dataset too small to train a meaningful model (need 20+ rows)."}), 400

        mode, cols = detect_target_mode(df)
        df_model, drop_cols = build_target(df, mode, cols)

        drop_cols = drop_cols + [c for c in NON_FEATURE_COLS if c in df_model.columns]
        feature_df = df_model.drop(columns=[c for c in drop_cols if c in df_model.columns], errors="ignore")
        feature_df = feature_df.drop(columns=["target"], errors="ignore")

        numeric_cols = feature_df.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = feature_df.select_dtypes(include=["object", "category"]).columns.tolist()

        if not numeric_cols and not categorical_cols:
            return jsonify({"error": "No usable feature columns found after cleaning."}), 400

        feature_df[numeric_cols] = feature_df[numeric_cols].fillna(feature_df[numeric_cols].median())

        label_encoders = {}
        feature_meta = {}
        for col in numeric_cols:
            feature_meta[col] = {
                "type": "numeric",
                "min": float(feature_df[col].min()),
                "max": float(feature_df[col].max()),
                "default": float(feature_df[col].median()),
            }
        for col in categorical_cols:
            feature_df[col] = feature_df[col].fillna("Unknown").astype(str)
            le = LabelEncoder()
            feature_df[col] = le.fit_transform(feature_df[col])
            label_encoders[col] = le
            feature_meta[col] = {"type": "categorical", "options": le.classes_.tolist()}

        X = feature_df[numeric_cols + categorical_cols]
        target_encoder = LabelEncoder()
        y = target_encoder.fit_transform(df_model["target"].astype(str))
        target_names = target_encoder.classes_.tolist()

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y if len(set(y)) > 1 else None
        )

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        candidates = {
            "Logistic Regression": (LogisticRegression(max_iter=1000), True),
            "Random Forest": (RandomForestClassifier(n_estimators=300, random_state=42), False),
        }

        results = {}
        for name, (model, use_scaled) in candidates.items():
            if use_scaled:
                model.fit(X_train_scaled, y_train)
                preds = model.predict(X_test_scaled)
            else:
                model.fit(X_train, y_train)
                preds = model.predict(X_test)
            acc = accuracy_score(y_test, preds)
            report = classification_report(y_test, preds, target_names=target_names, output_dict=True, zero_division=0)
            cm = confusion_matrix(y_test, preds).tolist()
            results[name] = {
                "model": model, "use_scaled": use_scaled, "accuracy": acc,
                "report": report, "confusion_matrix": cm,
            }

        best_name = max(results, key=lambda n: results[n]["accuracy"])
        best = results[best_name]

        STATE.update({
            "model": best["model"],
            "scaler": scaler,
            "uses_scaling": best["use_scaled"],
            "label_encoders": label_encoders,
            "target_encoder": target_encoder,
            "feature_columns": numeric_cols + categorical_cols,
            "numeric_columns": numeric_cols,
            "categorical_columns": categorical_cols,
            "target_mode": mode,
            "target_names": target_names,
            "feature_meta": feature_meta,
        })

        feature_importances = None
        if best_name == "Random Forest":
            feature_importances = sorted(
                zip(STATE["feature_columns"], best["model"].feature_importances_.tolist()),
                key=lambda t: t[1], reverse=True
            )
            feature_importances = [{"feature": f, "importance": i} for f, i in feature_importances]

        response = {
            "target_mode": mode,
            "target_names": target_names,
            "rows_used": int(df_model.shape[0]),
            "best_model": best_name,
            "models": {
                name: {
                    "accuracy": r["accuracy"],
                    "report": r["report"],
                    "confusion_matrix": r["confusion_matrix"],
                } for name, r in results.items()
            },
            "feature_importances": feature_importances,
            "feature_meta": feature_meta,
            "feature_order": STATE["feature_columns"],
        }
        return jsonify(response)

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/api/predict", methods=["POST"])
def predict():
    try:
        if STATE["model"] is None:
            return jsonify({"error": "No model trained yet. Upload a CSV and train first."}), 400

        payload = request.get_json(force=True)
        row = {}
        for col in STATE["feature_columns"]:
            val = payload.get(col)
            if col in STATE["categorical_columns"]:
                le = STATE["label_encoders"][col]
                val = str(val) if val is not None else le.classes_[0]
                if val not in le.classes_:
                    val = le.classes_[0]
                row[col] = le.transform([val])[0]
            else:
                meta = STATE["feature_meta"][col]
                row[col] = float(val) if val is not None else meta["default"]

        X_row = pd.DataFrame([row])[STATE["feature_columns"]]
        if STATE["uses_scaling"]:
            X_row = STATE["scaler"].transform(X_row)

        model = STATE["model"]
        pred_idx = model.predict(X_row)[0]
        pred_label = STATE["target_encoder"].inverse_transform([pred_idx])[0]

        probs = None
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(X_row)[0]
            probs = {STATE["target_names"][i]: float(p) for i, p in enumerate(proba)}

        return jsonify({"prediction": pred_label, "probabilities": probs})

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/api/status")
def status():
    return jsonify({"trained": STATE["model"] is not None, "target_mode": STATE["target_mode"]})


if __name__ == "__main__":
    app.run(debug=True, port=5000)
