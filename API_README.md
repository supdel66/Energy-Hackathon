# Smart Meter API (api.py)

This document describes how to run and use the Flask API implemented in `api.py` (Energy-Hackathon/api.py).

**Contents**
- **Overview**
- **Requirements & Setup**
- **Environment**
- **Run server**
- **CSV / Model files**
- **Endpoints** (method, path, input, output examples)
- **Behavior notes (units, intervals, prediction shift)**
- **Notifications & Gemini**
- **Troubleshooting**

**Overview**

The API ingests 30-minute smart-meter readings (timestamp + electricity consumption), stores them in `smart.csv`, computes features, and serves predictions and summaries. A trained model is saved to `model.json` and auto-retraining is supported.


**Requirements & Setup**

1. Create and activate a Python virtualenv (recommended):

```bash
python -m venv venv
source venv/bin/activate
```

2. Install dependencies (there is a `requirements.txt` in the repo):

```bash
pip install -r requirements.txt
```

If you don't have `requirements.txt`, at minimum install: `pandas`, `numpy`, `flask`, `xgboost`, `scikit-learn`, `python-dotenv`, and optionally the Gemini/GenAI client package used in your environment (if you plan to use notifications).


**Environment**

Create a `.env` file or set environment variables in your shell. The important variable is:

- `GEMINI_API_KEY` (optional) — API key for the Gemini/GenAI service used to generate notification text. If missing, the endpoints use a simple fallback notification.

Example `.env`:

```
GEMINI_API_KEY=your_key_here
```


**Run server**

From the `Energy-Hackathon` folder run:

```bash
python api.py
```

The server listens by default on `0.0.0.0:5000` (Flask debug mode enabled in the script).


**CSV / Model files**

- `smart.csv` — CSV data store with columns `Timestamp` and `Electricity_Consumed` (in kWh when appended). The code multiplies the `Electricity_Consumed` values by 1000 on load so internal computations are in Wh.
- `model.json` — saved XGBoost model file (created by retraining).
- `training_state.json` — persisted retraining metadata.

Do not edit these files while the server is running.


**Behavior notes (units, intervals, prediction shift)**

- Input readings are expected at 30-minute granularity. When you POST new readings, you supply `electricity_consumed` in kWh. The code multiplies by 1000 during load, so returned `*_wh` fields are in Watt‑hours (Wh).
- Predictions are for 1 hour ahead. The training target is created with `.shift(-2)` on 30‑minute data (2 steps = 1 hour).
- `get_aggregates()` returns the latest timestamp found in the CSV as `timestamp` (this is the max timestamp from the CSV, not system time).
- The code now calculates exact-timestamp comparisons: `yesterday_same_timestamp` is the reading at the exact same timestamp one day prior (matching the 30-min slot), and `weekly_avg_same_timestamp` is the average of the same timestamp across the past 7 days (falls back to matching hour+minute if exact timestamp is missing).


**Endpoints**

All endpoints are relative to `http://localhost:5000` when running locally.

1) POST /api/add_reading
- Description: Append a single reading to `smart.csv`.
- Request (JSON):
  - `timestamp` (optional) — e.g. `"2024-04-14 04:30:00"`. If omitted the server uses current time rounded to nearest 30min.
  - `electricity_consumed` — float value in kWh (e.g. `0.5`).

Example:
```bash
curl -X POST http://localhost:5000/api/add_reading \
  -H "Content-Type: application/json" \
  -d '{"timestamp":"2024-04-14 04:30:00","electricity_consumed":0.5}'
```

Response (200):
```json
{
  "message": "Reading added successfully",
  "timestamp": "2024-04-14 04:30:00",
  "electricity_consumed": 0.5,
  "total_rows": 123,
  "new_since_last_training": 20,
  "retrain_threshold": 96,
  "progress_to_retrain": "20/96",
  "model_retrained": false,
  "retrain_result": null
}
```

Notes: Values in this response are administrative (counts); the actual stored computations convert `electricity_consumed` to Wh when reading data.


2) POST /api/add_bulk
- Description: Append multiple readings in one request.
- Request (JSON): `{ "readings": [ {"timestamp":"...","electricity_consumed":...}, ... ] }`
- Response: similar to `/api/add_reading` but lists count added.


3) GET /api/stats
- Description: Returns key aggregates and prediction for the latest data.
- No request body.
- Response example:
```json
{
  "current": 500.0,
  "before_1h": 509.7,
  "pred_1h_later": 379.8,
  "hourly_yesterday": {"4": 1043.2},
  "total_yesterday": 12000.0,
  "daily_week": {"2024-04-07": 11000.0, ...},
  "total_week": 80000.0,
  "hourly_week": {"4": 6408.9},
  "timestamp": "2024-04-14 04:30:00",
  "yesterday_same_timestamp": 1043.2,
  "weekly_avg_same_timestamp": 914.7
}
```

Important: `current`, `before_1h`, `pred_1h_later`, and the `*_wh` fields are in Wh.


4) POST /api/predict
- Description: Request a prediction for a specific timestamp.
- Request (JSON): `{ "timestamp": "2024-04-14 05:30:00" }` — optional. If omitted the default is 1 hour after the latest CSV timestamp.
- Response example:
```json
{
  "timestamp": "2024-04-14 05:30:00",
  "predicted_consumption": 380.5,
  "features_used": {"hour": 5, "day_of_week": 0, "is_weekend": false, "month": 4}
}
```

Notes: The prediction uses a timestamp-aware feature generator that forms lags and rolling stats from historical rows up to the target timestamp.


5) GET /api/notification
- Description: Generate a short emoji-rich notification using the Gemini/GenAI client.
- Behavior: The API now sends the full `stats` JSON (including `yesterday_same_timestamp` and `weekly_avg_same_timestamp`) to the language model and asks it not to return percentage numbers. If `GEMINI_API_KEY` is missing or generation fails, a local fallback message is returned.
- Response example:
```json
{
  "notification": "Good morning! Your energy use is low this slot — about 500 Wh, lower than yesterday at this time. Nice work! ⚡",
  "timestamp": "2024-04-14 04:30:00",
  "stats_summary": {
    "current_wh": 500.0,
    "before_1h_wh": 509.7,
    "predicted_wh": 379.8,
    "yesterday_same_timestamp_wh": 1043.2,
    "weekly_avg_same_timestamp_wh": 914.7
  },
  "fallback": false
}
```


6) GET /api/history?hours=24
- Description: Return the last N hours of raw data (default 24).
- Response includes a `data` array of objects `{ "timestamp": ..., "electricity_consumed": <Wh> }`.


7) POST /api/generate_test_data
- Description: Generate fake test readings appended to `smart.csv`. Use `{"hours": 48}` to generate 48 hours of 30-min data.
- Response: tells you how many readings generated and the range.


8) POST /api/retrain
- Description: Manually retrain model on all available data. Optionally send `{"force": true}` to ignore the "not enough new data" check.
- Response: on success returns training metrics `{"rmse": ..., "mae": ..., "trained_on_rows": ...}`.
- Note: Auto-retrain is triggered automatically when the number of new rows since last training reaches `AUTO_RETRAIN_THRESHOLD` (default 96 readings = 48 hours at 30-min). Retraining saves `model.json` and updates `training_state.json`.


9) GET /api/model_status
- Description: Returns whether a model file is present, how many rows were used for last training, and progress toward the next auto-retrain.


10) GET /api/health
- Description: Simple health check (model loaded, csv exists, row counts).


**Examples: curl**

- Notification:
```bash
curl http://localhost:5000/api/notification
```

- Stats:
```bash
curl http://localhost:5000/api/stats
```

- Predict for a specific timestamp:
```bash
curl -X POST http://localhost:5000/api/predict -H "Content-Type: application/json" -d '{"timestamp":"2024-04-14 05:30:00"}'
```


**Notes about exact timestamp handling**

- The code now returns and uses `yesterday_same_timestamp` (reading at the exact same timestamp one day earlier) and `weekly_avg_same_timestamp` (average of the exact timestamp across the previous 7 days). This addresses the requirement to compare and report on the exact 30‑minute slot (e.g., 04:30), not aggregated hourly sums.
- If an exact timestamp is not present for a prior day, the implementation attempts to match the same hour+minute slot for that date as a fallback.


**Troubleshooting**

- If the server fails to start with `ModuleNotFoundError`, install missing libraries listed in `requirements.txt` with `pip install -r requirements.txt`.
- If notification generation returns errors about Gemini/GenAI API keys or quota, set or refresh `GEMINI_API_KEY` in your environment or use the fallback message. You can disable Gemini by leaving `GEMINI_API_KEY` empty.
- If predictions are None or model not loaded, run `POST /api/retrain` to train on existing data (requires at least ~100 valid rows).


**Want me to test it?**

I can start the Flask server and send a test request to `/api/stats` or `/api/notification` now (requires the environment and dependencies). Tell me which endpoint to test and whether you want me to use a real `GEMINI_API_KEY` or rely on fallback responses.
