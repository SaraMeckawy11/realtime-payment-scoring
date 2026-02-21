"""
consumer_scoring_to_mysql.py
----------------------------
Real-Time Payment Scoring Consumer
- Consumes payment transactions from a Kafka topic.
- Scores each transaction for fraud using a pre-trained scikit-learn Pipeline
  (DictVectorizer → LogisticRegression, produced by train_model.py).
- Persists every scored transaction to a MySQL `transactions` table.
- Commits Kafka offsets only AFTER a successful DB write (at-least-once delivery).
- Recovers automatically from transient MySQL and Kafka failures.
"""

import json
import logging
import os
import time
from datetime import datetime

import joblib
import mysql.connector
import pandas as pd
from dotenv import load_dotenv
from kafka import KafkaConsumer
from kafka.errors import KafkaError, NoBrokersAvailable

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
LOG_FORMAT = "%(asctime)s [%(levelname)s] %(message)s"
LOG_DATEFMT = "%Y-%m-%d %H:%M:%S"

logging.basicConfig(
    level=logging.INFO,
    format=LOG_FORMAT,
    datefmt=LOG_DATEFMT,
)

# Also write logs to consumer.log
_file_handler = logging.FileHandler("consumer.log", mode="a", encoding="utf-8")
_file_handler.setLevel(logging.INFO)
_file_handler.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=LOG_DATEFMT))
logging.getLogger().addHandler(_file_handler)

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration (from .env or environment variables)
# ---------------------------------------------------------------------------
load_dotenv()

TOPIC            = os.getenv("KAFKA_TOPIC",      "payment-transactions")
BOOTSTRAP        = os.getenv("KAFKA_BOOTSTRAP",  "localhost:9092")
FRAUD_THRESHOLD  = float(os.getenv("FRAUD_THRESHOLD", "0.70"))
MODEL_PATH       = os.getenv("MODEL_PATH",        "model.joblib")
RETRY_SLEEP      = int(os.getenv("RETRY_SLEEP",   "3"))    # seconds between retries

MYSQL_HOST       = os.getenv("MYSQL_HOST",     "localhost")
MYSQL_PORT       = int(os.getenv("MYSQL_PORT", "3306"))
MYSQL_USER       = os.getenv("MYSQL_USER",     "root")
MYSQL_PASSWORD   = os.getenv("MYSQL_PASSWORD", "")
MYSQL_DB         = os.getenv("MYSQL_DB",       "payments")

# ---------------------------------------------------------------------------
# MySQL helpers
# ---------------------------------------------------------------------------

def get_db() -> mysql.connector.MySQLConnection:
    """Open and return a new MySQL connection with autocommit enabled."""
    conn = mysql.connector.connect(
        host=MYSQL_HOST,
        port=MYSQL_PORT,
        user=MYSQL_USER,
        password=MYSQL_PASSWORD,
        database=MYSQL_DB,
        autocommit=True,
        connection_timeout=10,
    )
    log.info("Connected to MySQL  %s:%s / %s", MYSQL_HOST, MYSQL_PORT, MYSQL_DB)
    return conn


def ensure_table(conn: mysql.connector.MySQLConnection) -> None:
    """Create the transactions table if it does not already exist."""
    ddl = """
    CREATE TABLE IF NOT EXISTS transactions (
        id              BIGINT        AUTO_INCREMENT PRIMARY KEY,
        trans_num       VARCHAR(64)   NOT NULL,
        merchant        VARCHAR(255),
        category        VARCHAR(64),
        amt             DECIMAL(12,2),
        city            VARCHAR(128),
        state           VARCHAR(64),
        lat             DOUBLE,
        `long`          DOUBLE,
        city_pop        INT,
        job             VARCHAR(128),
        merch_lat       DOUBLE,
        merch_long      DOUBLE,
        fraud_score     FLOAT         NOT NULL,
        is_fraud        TINYINT(1)    NOT NULL,
        scored_at       DATETIME      NOT NULL,
        UNIQUE KEY uq_trans_num (trans_num),
        INDEX idx_scored_at (scored_at),
        INDEX idx_is_fraud  (is_fraud)
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
    """
    cur = conn.cursor()
    cur.execute(ddl)
    cur.close()
    log.info("Table `transactions` is ready.")


def insert_row(conn, tx: dict, fraud_score: float, is_fraud: bool, scored_at) -> None:
    """
    Insert a scored transaction row.

    Uses INSERT … ON DUPLICATE KEY UPDATE so that re-processed messages
    (due to at-least-once delivery) update the existing row rather than
    raising a duplicate-key error.
    """
    sql = """
    INSERT INTO transactions
        (trans_num, merchant, category, amt, city, state, lat, `long`,
         city_pop, job, merch_lat, merch_long, fraud_score, is_fraud, scored_at)
    VALUES
        (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
    ON DUPLICATE KEY UPDATE
        fraud_score = VALUES(fraud_score),
        is_fraud    = VALUES(is_fraud),
        scored_at   = VALUES(scored_at);
    """
    cur = conn.cursor()
    cur.execute(sql, (
        str(tx.get("trans_num", "")),
        str(tx.get("merchant", "")),
        str(tx.get("category", "")),
        float(tx.get("amt", 0)),
        str(tx.get("city", "")),
        str(tx.get("state", "")),
        float(tx.get("lat", 0)),
        float(tx.get("long", 0)),
        int(tx.get("city_pop", 0)),
        str(tx.get("job", "")),
        float(tx.get("merch_lat", 0)),
        float(tx.get("merch_long", 0)),
        round(fraud_score, 6),
        int(is_fraud),
        scored_at,
    ))
    cur.close()

# ---------------------------------------------------------------------------
# Kafka helpers
# ---------------------------------------------------------------------------

def build_consumer() -> KafkaConsumer:
    """Create and return a KafkaConsumer, retrying until a broker is reachable."""
    while True:
        try:
            consumer = KafkaConsumer(
                TOPIC,
                bootstrap_servers=BOOTSTRAP,
                auto_offset_reset="earliest",
                enable_auto_commit=False,   # manual commit after DB write
                group_id="payment-scoring-group",
                value_deserializer=lambda v: json.loads(v.decode("utf-8")),
                # Heartbeat / session settings – prevents spurious rebalances
                session_timeout_ms=30_000,
                heartbeat_interval_ms=10_000,
                max_poll_interval_ms=300_000,
            )
            log.info("Kafka consumer connected  bootstrap=%s  topic=%s", BOOTSTRAP, TOPIC)
            return consumer
        except NoBrokersAvailable:
            log.warning("No Kafka brokers available, retrying in %ds …", RETRY_SLEEP)
            time.sleep(RETRY_SLEEP)

# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------

def extract_features(transaction):
    """Extract features from a transaction dictionary for model prediction.
    Must match exactly the 16 features used in train_model.py:
      amt, lat, long, city_pop, merch_lat, merch_long,
      hour, day_of_week, is_weekend, month, time_bin,
      distance_to_merchant,
      log_amt, amt_per_capita,
      age,
      category_freq
    NaN values are passed through — HistGradientBoosting handles them natively.
    """
    import numpy as np

    # Category frequency map (must match training data distribution)
    # Pre-computed from fraud_data.csv  category.value_counts(normalize=True)
    CATEGORY_FREQ = {
        'grocery_pos': 0.1109, 'gas_transport': 0.0990, 'shopping_net': 0.0975,
        'shopping_pos': 0.0937, 'home': 0.0903, 'kids_pets': 0.0790,
        'personal_care': 0.0685, 'entertainment': 0.0660, 'health_fitness': 0.0617,
        'food_dining': 0.0602, 'misc_pos': 0.0570, 'misc_net': 0.0568,
        'grocery_net': 0.0328, 'travel': 0.0267,
    }

    def safe_float(val, default=np.nan):
        try:
            v = float(val)
            return v
        except (TypeError, ValueError):
            return default

    amt        = safe_float(transaction.get('amt'))
    lat        = safe_float(transaction.get('lat'))
    lng        = safe_float(transaction.get('long'))
    city_pop   = safe_float(transaction.get('city_pop'))
    merch_lat  = safe_float(transaction.get('merch_lat'))
    merch_long = safe_float(transaction.get('merch_long'))

    # Parse datetime for temporal features
    ts_str = transaction.get('trans_date_trans_time', '')
    try:
        ts = pd.to_datetime(ts_str, dayfirst=True)
        hour        = float(ts.hour)
        day_of_week = float(ts.dayofweek)
        is_weekend  = 1.0 if day_of_week >= 5 else 0.0
        month       = float(ts.month)
        # time_bin: night(0-5)=0, morning(6-11)=1, afternoon(12-17)=2, evening(18-23)=3
        if hour <= 5:
            time_bin = 0.0
        elif hour <= 11:
            time_bin = 1.0
        elif hour <= 17:
            time_bin = 2.0
        else:
            time_bin = 3.0
    except Exception:
        hour = day_of_week = is_weekend = month = time_bin = np.nan

    # Geographic: distance to merchant (approx km)
    if np.isnan(merch_lat) or np.isnan(lat) or np.isnan(merch_long) or np.isnan(lng):
        distance_to_merchant = np.nan
    else:
        distance_to_merchant = np.sqrt((merch_lat - lat)**2 + (merch_long - lng)**2) * 111

    # Amount features
    log_amt = np.log1p(amt) if not np.isnan(amt) else np.nan
    if not np.isnan(amt) and not np.isnan(city_pop) and city_pop > 0:
        amt_per_capita = amt / city_pop
    else:
        amt_per_capita = np.nan

    # Age at transaction
    dob_str = transaction.get('dob', '')
    try:
        dob = pd.to_datetime(dob_str, dayfirst=True)
        ts_ref = pd.to_datetime(ts_str, dayfirst=True) if ts_str else pd.Timestamp("2019-06-01")
        age = (ts_ref - dob).days / 365.25
    except Exception:
        age = np.nan

    # Category frequency
    cat = transaction.get('category', '')
    category_freq = CATEGORY_FREQ.get(cat, 0.05)  # default to ~median freq

    data = {
        'amt': [amt],
        'lat': [lat],
        'long': [lng],
        'city_pop': [city_pop],
        'merch_lat': [merch_lat],
        'merch_long': [merch_long],
        'hour': [hour],
        'day_of_week': [day_of_week],
        'is_weekend': [is_weekend],
        'month': [month],
        'time_bin': [time_bin],
        'distance_to_merchant': [distance_to_merchant],
        'log_amt': [log_amt],
        'amt_per_capita': [amt_per_capita],
        'age': [age],
        'category_freq': [category_freq],
    }
    return pd.DataFrame(data)

# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def main() -> None:
    # -- Load model -----------------------------------------------------------
    if not os.path.exists(MODEL_PATH):
        log.error("Model file not found: %s  →  run train_model.py first", MODEL_PATH)
        raise FileNotFoundError(f"Model file '{MODEL_PATH}' does not exist.")

    model = joblib.load(MODEL_PATH)
    log.info("Loaded model from %s", MODEL_PATH)

    # -- Build Kafka consumer -------------------------------------------------
    consumer = build_consumer()

    # -- MySQL connection + table bootstrap -----------------------------------
    conn: mysql.connector.MySQLConnection | None = None

    try:
        while True:
            # Re-connect to MySQL if needed
            try:
                if conn is None or not conn.is_connected():
                    conn = get_db()
                    ensure_table(conn)
            except mysql.connector.Error as exc:
                log.error("Cannot connect to MySQL: %s  – retrying in %ds …", exc, RETRY_SLEEP)
                time.sleep(RETRY_SLEEP)
                continue

            # -- Message processing loop --------------------------------------
            try:
                for msg in consumer:
                    tx = msg.value

                    # 1. Extract features
                    try:
                        features = extract_features(tx)
                    except (KeyError, ValueError, TypeError) as exc:
                        log.warning(
                            "Skipping malformed message (offset=%d): %s – %s",
                            msg.offset, tx, exc,
                        )
                        consumer.commit()   # skip bad message
                        continue

                    # 2. Score
                    try:
                        proba    = float(model.predict_proba(features)[0][1])
                    except Exception as exc:       # noqa: BLE001
                        log.error("Model prediction failed: %s", exc)
                        consumer.commit()
                        continue

                    is_fraud  = proba >= FRAUD_THRESHOLD
                    scored_at = datetime.utcnow()

                    # 3. Persist to MySQL
                    try:
                        insert_row(
                            conn,
                            tx         = tx,
                            fraud_score= proba,
                            is_fraud   = bool(is_fraud),
                            scored_at  = scored_at,
                        )
                    except mysql.connector.Error as exc:
                        log.error("MySQL write error: %s  – reconnecting …", exc)
                        conn = None
                        # Do NOT commit offset – message will be re-processed
                        break   # exit inner loop to trigger reconnect

                    # 4. Commit Kafka offset only after successful DB write
                    consumer.commit()

                    log.info(
                        "✔ %s | merchant=%s | amt=%.2f | score=%.4f | fraud=%s",
                        tx.get("trans_num", "?"), tx.get("merchant", "?"),
                        float(tx.get("amt", 0)), proba, is_fraud,
                    )

            except KafkaError as exc:
                log.error("Kafka error: %s  – rebuilding consumer in %ds …", exc, RETRY_SLEEP)
                try:
                    consumer.close()
                except Exception:   # noqa: BLE001
                    pass
                time.sleep(RETRY_SLEEP)
                consumer = build_consumer()

    except KeyboardInterrupt:
        log.info("Shutdown requested – closing consumer and DB connection …")
    finally:
        try:
            consumer.close()
            log.info("Kafka consumer closed.")
        except Exception:   # noqa: BLE001
            pass
        if conn and conn.is_connected():
            conn.close()
            log.info("MySQL connection closed.")


if __name__ == "__main__":
    main()