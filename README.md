# Match Analytics Desk

A full-stack demo app for your workshop: upload a FIFA ranking / match CSV, it trains
a classifier live, and shows the results in a graphical dashboard — then lets you run
predictions interactively.

**Stack:** Flask (Python) backend + vanilla HTML/CSS/JS frontend (no build step, no Node
required — just run one Python file).

## What it does

1. **Upload** — drop in `fifa_ranking.csv` (or any match-level export) in the browser.
2. **Auto-detects the target** on the backend, same logic as the Colab notebook:
   - Home/away score columns present → classifies **match result** (Win / Draw / Loss)
   - A single goals column present → classifies **goals bucket** (Low / Medium / High)
   - Neither → falls back to **rank tier** (Top10 / Top50 / Rest)
3. **Trains** Logistic Regression + Random Forest, picks the best, and shows:
   - A scoreboard-style accuracy readout
   - A model comparison table
   - A confusion matrix heatmap
   - Feature importances (when Random Forest wins)
4. **Predict** — a form auto-built from your dataset's actual columns lets you enter values
   and get a live prediction with class probabilities.

## Run it

```bash
cd backend
pip install -r requirements.txt
python app.py
```

Then open **http://localhost:5000** in your browser and upload your CSV.

That's it — one process serves both the API and the frontend, so there's nothing extra
to configure for the workshop.

## Project structure

```
fifa_app/
├── backend/
│   ├── app.py            # Flask API: /api/train, /api/predict, /api/status
│   └── requirements.txt
├── frontend/
│   ├── templates/
│   │   └── index.html
│   └── static/
│       ├── style.css
│       └── app.js
└── README.md
```

## Notes for presenting

- The model is retrained fresh from whatever CSV you upload — nothing is persisted to
  disk, so it's safe to demo repeatedly with different files live.
- If your CSV uses non-standard column names for goals/scores, add them to the
  `CANDIDATE_HOME_GOALS` / `CANDIDATE_AWAY_GOALS` / `CANDIDATE_SINGLE_GOALS` lists near
  the top of `backend/app.py`.
- To deploy beyond localhost (e.g. for remote workshop attendees), run behind a proper
  WSGI server (`gunicorn app:app`) and disable Flask's debug mode.
