import pandas as pd
import numpy as np
from flask import Flask, jsonify, request
from datetime import datetime, timedelta
import xgboost as xgb
import os
import json
from dotenv import load_dotenv
from google import genai

# Load environment variables
load_dotenv()

app = Flask(__name__)

CSV_PATH = 'smart.csv'
MODEL_PATH = 'model.json'
TRAINING_STATE_PATH = 'training_state.json'  # Persist training state

# Features used by the model
FEATURES = ['Hour', 'DayOfWeek', 'Month', 'DayOfMonth', 'IsWeekend',
            'Lag_2', 'Lag_48', 'Lag_96', 'Lag_336',
            'Rolling_Mean_6h', 'Rolling_Std_6h', 'Rolling_Mean_24h',
            'Hour_x_DayOfWeek', 'Hour_x_IsWeekend',
            'Hour_Sin', 'Hour_Cos']

# Global variables
model = None
last_training_rows = 0  # Track how many rows model was trained on
AUTO_RETRAIN_THRESHOLD = 96  # Retrain after 96 new readings (48 hours of 30-min data)


def save_training_state():
    """Save training state to file for persistence across restarts"""
    state = {
        "last_training_rows": last_training_rows,
        "last_training_time": datetime.now().isoformat()
    }
    with open(TRAINING_STATE_PATH, 'w') as f:
        json.dump(state, f)


def load_training_state():
    """Load training state from file"""
    global last_training_rows
    if os.path.exists(TRAINING_STATE_PATH):
        with open(TRAINING_STATE_PATH, 'r') as f:
            state = json.load(f)
            last_training_rows = state.get("last_training_rows", 0)
            print(f"Loaded training state: last trained on {last_training_rows} rows")


def load_model():
    """Load or train the model"""
    global model, last_training_rows
    
    # First load persisted training state
    load_training_state()
    
    if os.path.exists(MODEL_PATH):
        model = xgb.XGBRegressor()
        model.load_model(MODEL_PATH)
        print("Model loaded from file")
        
        # If no state file but model exists, estimate from CSV
        if last_training_rows == 0 and os.path.exists(CSV_PATH):
            df = pd.read_csv(CSV_PATH)
            last_training_rows = len(df)
            save_training_state()
    else:
        print("No saved model found. Will train on first data available.")
        model = None


def _parse_genai_response(resp):
    """Best-effort extraction of text from various genai response shapes."""
    try:
        if resp is None:
            return None
        if hasattr(resp, 'text'):
            return resp.text
        if hasattr(resp, 'output_text'):
            return resp.output_text
        # common container
        if hasattr(resp, 'outputs') and len(getattr(resp, 'outputs') or []) > 0:
            out0 = resp.outputs[0]
            if hasattr(out0, 'output_text'):
                return out0.output_text
            # try nested content
            if hasattr(out0, 'content') and len(out0.content) > 0:
                part = out0.content[0]
                if hasattr(part, 'text'):
                    return part.text
        # dict-like fallback
        if isinstance(resp, dict):
            # candidates -> text
            c = resp.get('candidates') or resp.get('outputs') or resp.get('output')
            if isinstance(c, list) and len(c) > 0:
                first = c[0]
                if isinstance(first, dict):
                    # try common keys
                    for k in ('content', 'text', 'output_text'):
                        if k in first:
                            v = first[k]
                            if isinstance(v, list) and len(v) > 0 and isinstance(v[0], dict) and 'text' in v[0]:
                                return v[0]['text']
                            if isinstance(v, str):
                                return v
        # fallback to str
        return str(resp)
    except Exception:
        return None


def generate_with_gemini(prompt, api_key, model_name="gemini-2.5-flash"):
    """Robust wrapper around genai client to handle multiple client versions.

    Returns the generated text or None on failure.
    """
    try:
        client = genai.Client(api_key=api_key)

        # Try the newer/expected API first
        try:
            resp = client.models.generate_content(
                model=model_name,
                contents=[{"role": "user", "parts": [{"text": prompt}]}]
            )
            text = _parse_genai_response(resp)
            if text:
                return text
        except TypeError as te:
            # Signature mismatch — fall through to other attempts
            pass

        # Try alternative client methods if present
        # 1) client.generate
        try:
            if hasattr(client, 'generate'):
                resp = client.generate(model=model_name, prompt=prompt)
                text = _parse_genai_response(resp)
                if text:
                    return text
        except Exception:
            pass

        # 2) client.generate_text
        try:
            if hasattr(client, 'generate_text'):
                resp = client.generate_text(model=model_name, prompt=prompt)
                text = _parse_genai_response(resp)
                if text:
                    return text
        except Exception:
            pass

        # 3) client.responses.generate (some versions)
        try:
            if hasattr(client, 'responses') and hasattr(client.responses, 'generate'):
                resp = client.responses.generate(model=model_name, input=prompt)
                text = _parse_genai_response(resp)
                if text:
                    return text
        except Exception:
            pass

        return None
    except Exception:
        return None


def retrain_model():
    """Retrain the model with all available data"""
    global model, last_training_rows
    
    print("="*50)
    print("Starting model retraining...")
    print(f"Previous training rows: {last_training_rows}")
    
    try:
        df = load_and_process_data()
        current_rows = len(df)
        print(f"Current total rows: {current_rows}")
        print(f"New rows since last training: {current_rows - last_training_rows}")
        
        # Create target (1 hour ahead)
        df['target_1h'] = df['Electricity_Consumed'].shift(-2)
        df_clean = df.dropna()
        
        if len(df_clean) < 100:
            print("Not enough data to train. Need at least 100 rows.")
            return False, "Not enough data"
        
        X = df_clean[FEATURES]
        y = df_clean['target_1h']
        
        # Time-series split (80/20)
        train_size = int(len(df_clean) * 0.8)
        X_train, X_test = X.iloc[:train_size], X.iloc[train_size:]
        y_train, y_test = y.iloc[:train_size], y.iloc[train_size:]
        
        # Train new model
        new_model = xgb.XGBRegressor(
            n_estimators=500,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            early_stopping_rounds=50
        )
        
        new_model.fit(
            X_train, y_train,
            eval_set=[(X_test, y_test)],
            verbose=False
        )
        
        # Save and update global model
        new_model.save_model(MODEL_PATH)
        model = new_model
        
        # Update training state - THIS RESETS THE COUNTER
        last_training_rows = current_rows
        save_training_state()  # Persist for restart
        
        # Calculate metrics
        from sklearn.metrics import mean_squared_error, mean_absolute_error
        preds = model.predict(X_test)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        mae = mean_absolute_error(y_test, preds)
        
        print(f"Model retrained successfully!")
        print(f"  - RMSE: {rmse:.2f}")
        print(f"  - MAE: {mae:.2f}")
        print(f"  - Trained on: {len(df_clean)} rows")
        print(f"  - Next retrain after: {AUTO_RETRAIN_THRESHOLD} more entries")
        print("="*50)
        
        return True, {
            "rmse": float(rmse), 
            "mae": float(mae), 
            "trained_on_rows": len(df_clean),
            "next_retrain_after": AUTO_RETRAIN_THRESHOLD
        }
        
    except Exception as e:
        print(f"Retraining failed: {e}")
        return False, str(e)


def check_and_retrain():
    """Check if retraining is needed based on new data"""
    global last_training_rows
    
    if not os.path.exists(CSV_PATH):
        return False, None
    
    df = pd.read_csv(CSV_PATH)
    current_rows = len(df)
    new_rows = current_rows - last_training_rows
    
    print(f"[Auto-retrain check] Current: {current_rows}, Last trained: {last_training_rows}, New: {new_rows}/{AUTO_RETRAIN_THRESHOLD}")
    
    if new_rows >= AUTO_RETRAIN_THRESHOLD:
        print(f">>> Auto-retraining triggered! {new_rows} new rows since last training")
        return retrain_model()
    
    return False, None

def load_and_process_data():
    """Load CSV and create features"""
    df = pd.read_csv(CSV_PATH, usecols=['Timestamp', 'Electricity_Consumed'])
    df['Electricity_Consumed'] = df['Electricity_Consumed'] * 1000
    df['Timestamp'] = pd.to_datetime(df['Timestamp'])
    df = df.sort_values('Timestamp')
    
    # Feature engineering
    df['Hour'] = df['Timestamp'].dt.hour
    df['DayOfWeek'] = df['Timestamp'].dt.dayofweek
    df['Month'] = df['Timestamp'].dt.month
    df['DayOfMonth'] = df['Timestamp'].dt.day
    df['IsWeekend'] = (df['DayOfWeek'] >= 5).astype(int)
    
    # Lag features
    df['Lag_2'] = df['Electricity_Consumed'].shift(2)
    df['Lag_48'] = df['Electricity_Consumed'].shift(48)
    df['Lag_96'] = df['Electricity_Consumed'].shift(96)
    df['Lag_336'] = df['Electricity_Consumed'].shift(336)
    
    # Rolling statistics
    df['Rolling_Mean_6h'] = df['Electricity_Consumed'].rolling(window=12).mean()
    df['Rolling_Std_6h'] = df['Electricity_Consumed'].rolling(window=12).std()
    df['Rolling_Mean_24h'] = df['Electricity_Consumed'].rolling(window=48).mean()
    
    # Interaction features
    df['Hour_x_DayOfWeek'] = df['Hour'] * df['DayOfWeek']
    df['Hour_x_IsWeekend'] = df['Hour'] * df['IsWeekend']
    
    # Cyclical encoding
    df['Hour_Sin'] = np.sin(2 * np.pi * df['Hour'] / 24)
    df['Hour_Cos'] = np.cos(2 * np.pi * df['Hour'] / 24)
    
    return df

def predict_next_hour(df):
    """Predict consumption for 1 hour later based on last available data"""
    if model is None:
        return None
    
    # Get the last row with all features
    df_clean = df.dropna(subset=FEATURES)
    if len(df_clean) == 0:
        return None
    
    last_row = df_clean.iloc[-1]
    X = last_row[FEATURES].values.reshape(1, -1)
    prediction = model.predict(X)[0]
    return float(prediction)


def predict_for_timestamp(df, target_timestamp):
    """
    Predict consumption for a specific timestamp.
    Creates features based on the target timestamp and recent data.
    """
    if model is None:
        return None
    
    target_ts = pd.to_datetime(target_timestamp)
    df_clean = df.dropna(subset=['Electricity_Consumed'])
    
    if len(df_clean) == 0:
        return None
    
    # Create features for the target timestamp
    hour = int(target_ts.hour)
    day_of_week = int(target_ts.dayofweek)
    month = int(target_ts.month)
    day_of_month = int(target_ts.day)
    is_weekend = 1 if day_of_week >= 5 else 0
    
    # Get lag features from actual data
    # Find the closest data point before target timestamp
    df_before = df_clean[df_clean['Timestamp'] <= target_ts].sort_values('Timestamp')
    
    if len(df_before) < 2:
        # Not enough historical data, use last available
        df_before = df_clean.sort_values('Timestamp')
    
    # Lag features (assuming 30-min intervals) - with safe indexing
    lag_2 = float(df_before.iloc[-1]['Electricity_Consumed']) if len(df_before) >= 1 else 0.0
    lag_48 = float(df_before.iloc[-24]['Electricity_Consumed']) if len(df_before) >= 24 else lag_2
    lag_96 = float(df_before.iloc[-48]['Electricity_Consumed']) if len(df_before) >= 48 else lag_2
    lag_336 = float(df_before.iloc[-168]['Electricity_Consumed']) if len(df_before) >= 168 else lag_2
    
    # Rolling features from recent data
    recent_12 = df_before.tail(12)['Electricity_Consumed']
    recent_48 = df_before.tail(48)['Electricity_Consumed']
    
    rolling_mean_6h = float(recent_12.mean()) if len(recent_12) > 0 else 0.0
    rolling_std_6h = float(recent_12.std()) if len(recent_12) > 1 else 0.0
    rolling_mean_24h = float(recent_48.mean()) if len(recent_48) > 0 else 0.0
    
    # Handle NaN values
    if np.isnan(rolling_std_6h):
        rolling_std_6h = 0.0
    if np.isnan(rolling_mean_6h):
        rolling_mean_6h = 0.0
    if np.isnan(rolling_mean_24h):
        rolling_mean_24h = 0.0
    
    # Interaction features
    hour_x_dayofweek = hour * day_of_week
    hour_x_isweekend = hour * is_weekend
    
    # Cyclical encoding
    hour_sin = float(np.sin(2 * np.pi * hour / 24))
    hour_cos = float(np.cos(2 * np.pi * hour / 24))
    
    # Build feature array in correct order
    features = [
        hour, day_of_week, month, day_of_month, is_weekend,
        lag_2, lag_48, lag_96, lag_336,
        rolling_mean_6h, rolling_std_6h, rolling_mean_24h,
        hour_x_dayofweek, hour_x_isweekend,
        hour_sin, hour_cos
    ]
    
    X = np.array(features, dtype=np.float64).reshape(1, -1)
    prediction = model.predict(X)[0]
    return float(prediction)

def get_aggregates(df):
    """Get all required aggregates"""
    now = df['Timestamp'].max()  # Use latest timestamp in data as "now"
    
    # Current consumption (latest reading)
    current = float(df.iloc[-1]['Electricity_Consumed'])
    
    # 1 hour before (2 rows back for 30-min intervals: current is -1, so -1-2=-3 is 1hr ago)
    # Actually for 30-min data: -1 is now, -2 is 30min ago, -3 is 1hr ago ✓
    before_1h = float(df.iloc[-3]['Electricity_Consumed']) if len(df) >= 3 else None
    
    # Predicted 1 hour later
    pred_1h_later = predict_next_hour(df)
    
    # Yesterday's hour-wise consumption (kept for backward compatibility)
    yesterday_start = (now - timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    yesterday_end = yesterday_start + timedelta(days=1)
    mask_yesterday = (df['Timestamp'] >= yesterday_start) & (df['Timestamp'] < yesterday_end)
    df_yesterday = df[mask_yesterday].copy()

    if len(df_yesterday) > 0:
        hourly_yesterday = df_yesterday.groupby(df_yesterday['Timestamp'].dt.hour)['Electricity_Consumed'].sum().to_dict()
        hourly_yesterday = {int(k): float(v) for k, v in hourly_yesterday.items()}
    else:
        hourly_yesterday = {}

    # Value at the exact same timestamp yesterday (e.g., 2024-04-11 04:30 for now=2024-04-12 04:30)
    yesterday_same_timestamp = None
    try:
        target_yesterday = now - timedelta(days=1)
        mask_same_ts = (df['Timestamp'] == target_yesterday)
        if mask_same_ts.any():
            yesterday_same_timestamp = float(df.loc[mask_same_ts, 'Electricity_Consumed'].iloc[0])
        else:
            # fallback: try matching by time of day (same hour+minute) on yesterday's date
            target_date = target_yesterday.date()
            target_time = target_yesterday.time()
            mask_date = (df['Timestamp'].dt.date == target_date) & (df['Timestamp'].dt.time == target_time)
            if mask_date.any():
                yesterday_same_timestamp = float(df.loc[mask_date, 'Electricity_Consumed'].iloc[0])
    except Exception:
        yesterday_same_timestamp = None
    
    # Last week's day-wise consumption
    week_start = now - timedelta(days=7)
    mask_week = df['Timestamp'] >= week_start
    df_week = df[mask_week].copy()
    
    if len(df_week) > 0:
        daily_week = df_week.groupby(df_week['Timestamp'].dt.date)['Electricity_Consumed'].sum().to_dict()
        daily_week = {str(k): float(v) for k, v in daily_week.items()}
    else:
        daily_week = {}
    
    # Last week's hour-wise consumption
    if len(df_week) > 0:
        hourly_week = df_week.groupby(df_week['Timestamp'].dt.hour)['Electricity_Consumed'].sum().to_dict()
        hourly_week = {int(k): float(v) for k, v in hourly_week.items()}
    else:
        hourly_week = {}

    # Weekly average for the exact same timestamp (same hour+minute) across the past 7 days
    weekly_same_timestamp_values = []
    try:
        for d in range(1, 8):
            ts_day = now - timedelta(days=d)
            # exact timestamp match first
            mask_exact = (df['Timestamp'] == ts_day)
            if mask_exact.any():
                weekly_same_timestamp_values.append(float(df.loc[mask_exact, 'Electricity_Consumed'].iloc[0]))
                continue

            # fallback: match by date and time-of-day
            mask_date_time = (df['Timestamp'].dt.date == ts_day.date()) & (df['Timestamp'].dt.time == ts_day.time())
            if mask_date_time.any():
                weekly_same_timestamp_values.append(float(df.loc[mask_date_time, 'Electricity_Consumed'].iloc[0]))
    except Exception:
        weekly_same_timestamp_values = []

    weekly_avg_same_timestamp = float(np.mean(weekly_same_timestamp_values)) if len(weekly_same_timestamp_values) > 0 else 0
    
    # Calculate total for yesterday and this week
    total_yesterday = sum(hourly_yesterday.values()) if hourly_yesterday else 0
    total_week = sum(daily_week.values()) if daily_week else 0
    
    return {
        "current": current,
        "before_1h": before_1h,
        "pred_1h_later": pred_1h_later,
        "hourly_yesterday": hourly_yesterday,
        "total_yesterday": total_yesterday,
        "daily_week": daily_week,
        "total_week": total_week,
        "hourly_week": hourly_week,
        "timestamp": str(now),
        "yesterday_same_timestamp": yesterday_same_timestamp,
        "weekly_avg_same_timestamp": weekly_avg_same_timestamp
    }


@app.route('/api/add_reading', methods=['POST'])
def add_reading():
    """
    Add a new smart meter reading to the CSV.
    
    POST JSON body:
    {
        "timestamp": "2024-01-15 14:30:00",  # Optional, defaults to now
        "electricity_consumed": 0.5           # In kWh (will be stored as-is, multiplied by 1000 when loading)
    }
    """
    try:
        data = request.get_json()
        
        if not data or 'electricity_consumed' not in data:
            return jsonify({"error": "electricity_consumed is required"}), 400
        
        # Get timestamp (use provided or current time)
        if 'timestamp' in data:
            timestamp = pd.to_datetime(data['timestamp'])
        else:
            timestamp = pd.Timestamp.now().round('30min')
        
        electricity = data['electricity_consumed']
        
        # Check if CSV exists, create with header if not
        csv_exists = os.path.exists(CSV_PATH)
        
        # Append to CSV
        new_row = pd.DataFrame([{
            'Timestamp': timestamp.strftime('%Y-%m-%d %H:%M:%S'),
            'Electricity_Consumed': electricity
        }])
        
        # Append with header only if file doesn't exist
        new_row.to_csv(CSV_PATH, mode='a', header=not csv_exists, index=False)
        
        # Get current progress toward next retrain
        current_rows = len(pd.read_csv(CSV_PATH))
        new_since_training = current_rows - last_training_rows
        
        # Check if auto-retrain needed
        retrained = False
        retrain_result = None
        success, result = check_and_retrain()
        if success:
            retrained = True
            retrain_result = result
            new_since_training = 0  # Reset after training
        
        return jsonify({
            "message": "Reading added successfully",
            "timestamp": str(timestamp),
            "electricity_consumed": electricity,
            "total_rows": current_rows,
            "new_since_last_training": new_since_training,
            "retrain_threshold": AUTO_RETRAIN_THRESHOLD,
            "progress_to_retrain": f"{new_since_training}/{AUTO_RETRAIN_THRESHOLD}",
            "model_retrained": retrained,
            "retrain_result": retrain_result
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/api/add_bulk', methods=['POST'])
def add_bulk():
    """
    Add multiple readings at once.
    
    POST JSON body:
    {
        "readings": [
            {"timestamp": "2024-01-15 14:30:00", "electricity_consumed": 0.5},
            {"timestamp": "2024-01-15 15:00:00", "electricity_consumed": 0.6}
        ]
    }
    """
    try:
        data = request.get_json()
        
        if not data or 'readings' not in data:
            return jsonify({"error": "readings array is required"}), 400
        
        rows = []
        for reading in data['readings']:
            if 'electricity_consumed' not in reading:
                continue
            
            if 'timestamp' in reading:
                timestamp = pd.to_datetime(reading['timestamp'])
            else:
                timestamp = pd.Timestamp.now().round('30min')
            
            rows.append({
                'Timestamp': timestamp.strftime('%Y-%m-%d %H:%M:%S'),
                'Electricity_Consumed': reading['electricity_consumed']
            })
        
        if rows:
            csv_exists = os.path.exists(CSV_PATH)
            new_df = pd.DataFrame(rows)
            new_df.to_csv(CSV_PATH, mode='a', header=not csv_exists, index=False)
        
        # Get current progress toward next retrain
        current_rows = len(pd.read_csv(CSV_PATH))
        new_since_training = current_rows - last_training_rows
        
        # Check if auto-retrain needed
        retrained = False
        retrain_result = None
        success, result = check_and_retrain()
        if success:
            retrained = True
            retrain_result = result
            new_since_training = 0
        
        return jsonify({
            "message": f"Added {len(rows)} readings successfully",
            "total_rows": current_rows,
            "new_since_last_training": new_since_training,
            "progress_to_retrain": f"{new_since_training}/{AUTO_RETRAIN_THRESHOLD}",
            "model_retrained": retrained,
            "retrain_result": retrain_result
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/api/stats', methods=['GET'])
def get_stats():
    """
    Get current stats including prediction.
    
    Returns:
    {
        "current": float,
        "before_1h": float,
        "pred_1h_later": float,
        "hourly_yesterday": {hour: consumption},
        "daily_week": {date: consumption},
        "hourly_week": {hour: consumption},
        "timestamp": string
    }
    """
    try:
        df = load_and_process_data()
        stats = get_aggregates(df)
        return jsonify(stats)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/api/predict', methods=['POST'])
def predict():
    """
    Make a prediction for a specific timestamp.
    
    POST JSON body:
    {
        "timestamp": "2024-01-15 14:30:00"  # Optional, defaults to 1 hour from latest
    }
    """
    try:
        df = load_and_process_data()
        
        data = request.get_json() or {}
        
        if 'timestamp' in data:
            target_time = pd.to_datetime(data['timestamp'])
        else:
            # Default: 1 hour from latest data
            target_time = df['Timestamp'].max() + timedelta(hours=1)
        
        # Check if model is loaded
        if model is None:
            return jsonify({
                "error": "Model not loaded. Please train or load a model first.",
                "hint": "Use POST /api/retrain to train the model"
            }), 400
        
        # Use the timestamp-aware prediction function
        prediction = predict_for_timestamp(df, target_time)
        
        if prediction is None:
            return jsonify({
                "error": "Could not make prediction",
                "hint": "Not enough data or model issue"
            }), 400
        
        # Also get the features used for debugging
        target_ts = pd.to_datetime(target_time)
        
        return jsonify({
            "timestamp": str(target_time),
            "predicted_consumption": prediction,
            "features_used": {
                "hour": int(target_ts.hour),
                "day_of_week": int(target_ts.dayofweek),
                "is_weekend": bool(target_ts.dayofweek >= 5),
                "month": int(target_ts.month)
            }
        })
    except Exception as e:
        import traceback
        return jsonify({
            "error": str(e),
            "traceback": traceback.format_exc()
        }), 500

@app.route('/api/notification', methods=['GET'])
def get_notification():
    """
    Generate a smart energy notification using Gemini AI.
    Returns a concise emoji-rich message.
    """

    try:
        # ------------------------------------------------------------
        # 1. API KEY CHECK
        # ------------------------------------------------------------
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            return jsonify({
                "notification": "⚡ Smart meter active. Check your energy dashboard.",
                "fallback": True,
                "error": "Missing GEMINI_API_KEY"
            }), 200

        # ------------------------------------------------------------
        # 2. LOAD DATA + STATS
        # ------------------------------------------------------------
        df = load_and_process_data()
        stats = get_aggregates(df)

        now = pd.to_datetime(stats["timestamp"])
        current_hour = now.hour

        current = stats["current"]
        before_1h = stats["before_1h"]
        predicted = stats["pred_1h_later"]

        # use exact-timestamp values returned by get_aggregates
        yesterday_same_ts = stats.get("yesterday_same_timestamp")
        weekly_avg_same_ts = stats.get("weekly_avg_same_timestamp", 0)

        # ------------------------------------------------------------
        # 3. PREPARE PROMPT: send raw stats to Gemini (no local percent math)
        # ------------------------------------------------------------
        # Build a compact JSON payload of the stats and pass it to Gemini.
        try:
            stats_payload = json.dumps(stats, default=str)
        except Exception:
            stats_payload = str(stats)

        prompt = f"""
You are an energy usage notification assistant. Use common sense.
Do NOT compute percentage changes locally — do not output any percent numbers.
Generate ONE short mobile notification (max 2 sentences), emoji-rich and friendly.

Data (JSON):
{stats_payload}

Rules:
- Be concise (2 sentences max)
- Use emojis (⚡💡📉📈✅⚠️)
- Prefer plain language and actionable suggestions when helpful
- Do not include percent figures; describe increases/decreases qualitatively
- No labels or markdown

Generate the notification now:
"""

        # ------------------------------------------------------------
        # 4. GEMINI CALL (use wrapper)
        # ------------------------------------------------------------
        notification_text = generate_with_gemini(prompt, api_key, model_name="gemini-2.5-flash")
        if not notification_text:
            raise Exception("Gemini generate returned no content")
        notification_text = notification_text.strip()

        # ------------------------------------------------------------
        # 6. SUCCESS RESPONSE
        # ------------------------------------------------------------
        return jsonify({
            "notification": notification_text,
            "timestamp": str(now),
            "stats_summary": {
                "current_wh": round(current, 1),
                "before_1h_wh": round(before_1h, 1) if before_1h is not None else None,
                "predicted_wh": round(predicted, 1) if predicted is not None else None,
                "yesterday_same_timestamp_wh": round(yesterday_same_ts, 1) if yesterday_same_ts is not None else None,
                "weekly_avg_same_timestamp_wh": round(weekly_avg_same_ts, 1)
            },
            "fallback": False
        }), 200

    # ------------------------------------------------------------
    # 7. FALLBACK (NO GEMINI)
    # ------------------------------------------------------------
    except Exception as e:
        try:
            df = load_and_process_data()
            stats = get_aggregates(df)

            current = stats["current"]
            before = stats["before_1h"]

            if current > before:
                msg = f"⚠️ Usage is rising at {current:.0f} Wh. Consider checking active appliances. 💡"
            else:
                msg = f"✅ Usage looks good at {current:.0f} Wh. Keep it up! ⚡"

            return jsonify({
                "notification": msg,
                "fallback": True,
                "error": str(e)
            }), 200

        except Exception as final_error:
            return jsonify({
                "notification": "⚡ Energy monitoring active. Open dashboard for details.",
                "fallback": True,
                "error": str(final_error)
            }), 200

@app.route('/api/history', methods=['GET'])
def get_history():
    """
    Get historical data.
    
    Query params:
    - hours: number of hours of history (default 24)
    """
    try:
        hours = int(request.args.get('hours', 24))
        
        df = pd.read_csv(CSV_PATH, usecols=['Timestamp', 'Electricity_Consumed'])
        df['Timestamp'] = pd.to_datetime(df['Timestamp'])
        df['Electricity_Consumed'] = df['Electricity_Consumed'] * 1000  # Convert to Wh like other endpoints
        df = df.sort_values('Timestamp')
        
        # Get last N hours
        cutoff = df['Timestamp'].max() - timedelta(hours=hours)
        df_filtered = df[df['Timestamp'] >= cutoff]
        
        history = []
        for _, row in df_filtered.iterrows():
            history.append({
                "timestamp": str(row['Timestamp']),
                "electricity_consumed": float(row['Electricity_Consumed'])
            })
        
        return jsonify({
            "hours": hours,
            "count": len(history),
            "data": history
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/api/health', methods=['GET'])
def health():
    """Health check endpoint"""
    try:
        global last_training_rows
        
        current_rows = 0
        if os.path.exists(CSV_PATH):
            current_rows = len(pd.read_csv(CSV_PATH))
        
        return jsonify({
            "status": "ok",
            "model_loaded": model is not None,
            "csv_exists": os.path.exists(CSV_PATH),
            "total_rows": current_rows,
            "rows_since_last_training": current_rows - last_training_rows,
            "auto_retrain_threshold": AUTO_RETRAIN_THRESHOLD
        })
    except Exception as e:
        return jsonify({"status": "error", "error": str(e)}), 500


@app.route('/api/retrain', methods=['POST'])
def retrain():
    """
    Manually trigger model retraining with all current data.
    
    POST JSON body (optional):
    {
        "force": true  # Force retrain even if not enough new data
    }
    """
    try:
        data = request.get_json() or {}
        force = data.get('force', False)
        
        if not force:
            # Check if we have enough new data
            if os.path.exists(CSV_PATH):
                current_rows = len(pd.read_csv(CSV_PATH))
                new_rows = current_rows - last_training_rows
                if new_rows < 10:
                    return jsonify({
                        "message": "Not enough new data to retrain",
                        "new_rows": new_rows,
                        "hint": "Use force=true to retrain anyway"
                    }), 400
        
        success, result = retrain_model()
        
        if success:
            return jsonify({
                "message": "Model retrained successfully",
                "metrics": result
            })
        else:
            return jsonify({
                "error": "Retraining failed",
                "details": result
            }), 500
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/api/model_status', methods=['GET'])
def model_status():
    """Get current model status and training info"""
    try:
        global last_training_rows
        
        current_rows = 0
        if os.path.exists(CSV_PATH):
            current_rows = len(pd.read_csv(CSV_PATH))
        
        return jsonify({
            "model_loaded": model is not None,
            "model_file_exists": os.path.exists(MODEL_PATH),
            "last_training_rows": last_training_rows,
            "current_data_rows": current_rows,
            "new_rows_since_training": current_rows - last_training_rows,
            "auto_retrain_threshold": AUTO_RETRAIN_THRESHOLD,
            "will_auto_retrain": (current_rows - last_training_rows) >= AUTO_RETRAIN_THRESHOLD
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/api/generate_test_data', methods=['POST'])
def generate_test_data():
    """
    Generate fake test data for testing purposes.
    
    POST JSON body:
    {
        "hours": 48  # Number of hours of data to generate
    }
    """
    data = request.get_json() or {}
    hours = data.get('hours', 48)
    
    # Generate timestamps (30-min intervals)
    end_time = pd.Timestamp.now().round('30min')
    start_time = end_time - timedelta(hours=hours)
    timestamps = pd.date_range(start=start_time, end=end_time, freq='30min')
    
    # Generate realistic consumption pattern with random seed based on time
    np.random.seed(int(pd.Timestamp.now().timestamp()) % 10000)
    consumption = []
    for ts in timestamps:
        hour = ts.hour
        # Base pattern: higher during day, lower at night
        if 6 <= hour <= 9:  # Morning peak
            base = 0.8 + np.random.normal(0, 0.1)
        elif 17 <= hour <= 21:  # Evening peak
            base = 1.0 + np.random.normal(0, 0.15)
        elif 0 <= hour <= 5:  # Night low
            base = 0.3 + np.random.normal(0, 0.05)
        else:  # Normal day
            base = 0.5 + np.random.normal(0, 0.1)
        
        # Weekend adjustment
        if ts.dayofweek >= 5:
            base *= 1.1
        
        consumption.append(max(0.1, base))
    
    # Create DataFrame and save
    test_df = pd.DataFrame({
        'Timestamp': timestamps.strftime('%Y-%m-%d %H:%M:%S'),
        'Electricity_Consumed': consumption
    })
    
    # Append to existing or create new
    test_df.to_csv(CSV_PATH, mode='a', header=not os.path.exists(CSV_PATH), index=False)
    
    return jsonify({
        "message": f"Generated {len(timestamps)} test readings",
        "start": str(start_time),
        "end": str(end_time)
    })


if __name__ == '__main__':
    load_model()
    
    print("="*60)
    print("       SMART METER API SERVER")
    print("="*60)
    print(f"\nAuto-retrain: Every {AUTO_RETRAIN_THRESHOLD} new readings (48 hours of data)")
    print(f"Current training state: {last_training_rows} rows")
    print("\n" + "="*60)
    print("                  API ENDPOINTS")
    print("="*60)
    print("\n📊 DATA ENDPOINTS:")
    print("  POST /api/add_reading       - Add single smart meter reading")
    print("  POST /api/add_bulk          - Add multiple readings at once")
    print("  GET  /api/history?hours=24  - Get historical consumption data")
    print("  POST /api/generate_test_data - Generate fake test data")
    print("\n📈 PREDICTION & STATS:")
    print("  GET  /api/stats             - Current, 1h before/after, daily/weekly stats")
    print("  POST /api/predict           - Make custom prediction")
    print("  GET  /api/notification      - AI-generated smart notification 🤖✨")
    print("\n🤖 MODEL MANAGEMENT:")
    print("  GET  /api/model_status      - Training progress & status")
    print("  POST /api/retrain           - Manually trigger retraining")
    print("  GET  /api/health            - Health check")
    print("\n" + "="*60)
    print("Server running at: http://localhost:5000")
    print("="*60 + "\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)