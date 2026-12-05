import os
import time
import math
import bisect
import json
import asyncio
import tempfile
import threading
import tkinter as tk
from tkinter import ttk, messagebox

import numpy as np
import pandas as pd

try:

    from flask import Flask, jsonify

    FLASK_AVAILABLE = True

except Exception:

    FLASK_AVAILABLE = False

try:

    # OpenStreetMap tile viewer for Tkinter — the map widget on the
    # MAPS tab. If not installed, we fall back to a schematic canvas
    # showing origin/destination as pins with a straight line between,
    # rather than a real tiled map.
    import tkintermapview

    TKINTERMAPVIEW_AVAILABLE = True

except Exception:

    TKINTERMAPVIEW_AVAILABLE = False

try:

    from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageTk

    PIL_AVAILABLE = True

except Exception:

    PIL_AVAILABLE = False

try:

    import edge_tts
    import pygame

    EDGE_TTS_AVAILABLE = True

except Exception:

    EDGE_TTS_AVAILABLE = False

try:

    import pyttsx3

    PYTTSX3_AVAILABLE = True

except Exception:

    PYTTSX3_AVAILABLE = False

try:

    import speech_recognition as sr

    SPEECH_RECOGNITION_AVAILABLE = True

except Exception:

    SPEECH_RECOGNITION_AVAILABLE = False

# Calm, clear neural female voice used for F.R.I.D.A.Y.'s spoken replies
# when edge-tts + an internet connection are available. Other good
# options: "en-US-AriaNeural", "en-AU-NatashaNeural".
FRIDAY_VOICE = "en-GB-SoniaNeural"

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score

from xgboost import XGBClassifier


# ============================================================
# PROJECT SETTINGS
# ============================================================

PROJECT_PATH = r"C:\Users\ASUS\OneDrive\Documents\Documents\MBCET\Main Project\Data_Training"

TEST_SIZE = 0.20
RANDOM_STATE = 42

SENSORS = ["T1", "T2", "T3"]


# ============================================================
# WEB DASHBOARD BRIDGE
#
# The Tkinter app is a separate process from any browser, so a
# webpage can't just "read" self.live_latest directly — it needs
# something to fetch over HTTP. This is that bridge: a tiny Flask
# API, run on a background thread inside this same app, that
# always serves whatever is in WEB_LIVE_STORE / WEB_RESULTS_STORE.
# PRISMApp writes into those two dicts every time it already
# updates its own live monitor / results (see _apply_live_result
# and run_analysis) — nothing about the ML pipeline changes, this
# only mirrors numbers that already exist out to JSON.
#
# A companion static file, live_dashboard.html, polls
# GET /api/live once a second and renders it. Any other website
# on the same network can do the same thing.
# ============================================================

# ============================================================
# OPENROUTESERVICE (optional routing engine for the MAPS tab)
#
# Free key from https://openrouteservice.org/dev/#/signup
# (2,000 route requests/day).
#
# RECOMMENDED: put the key in a file called  ors_api_key.txt
# (just the key, nothing else) next to Prism_app.py OR inside the
# project data folder. That way the key survives when this .py file
# is replaced with a newer version.
#
# Lookup order: ORS_API_KEY environment variable -> the constant
# below -> ors_api_key.txt (script folder) -> ors_api_key.txt
# (PROJECT_PATH). If nothing is found, the MAPS tab uses OSRM,
# which needs no key and gives the same road distance/coordinates.
# ============================================================

ORS_API_KEY_INLINE = ""   # optional: paste the key between these quotes


def _load_ors_api_key():

    key = os.environ.get("ORS_API_KEY", "").strip()

    if key:
        return key, "environment variable"

    if ORS_API_KEY_INLINE.strip():
        return ORS_API_KEY_INLINE.strip(), "Prism_app.py"

    candidates = []

    try:
        candidates.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "ors_api_key.txt"))
    except Exception:
        pass

    candidates.append(os.path.join(PROJECT_PATH, "ors_api_key.txt"))

    for path in candidates:

        try:
            if os.path.exists(path):
                with open(path, "r", encoding="utf-8-sig") as f:
                    key = "".join(f.read().split())   # strip spaces/newlines
                if key and not key.upper().startswith("PASTE"):
                    return key, path
        except Exception:
            continue

    return "", None


ORS_API_KEY, ORS_KEY_SOURCE = _load_ors_api_key()

if ORS_API_KEY:
    print(f"[MAPS] OpenRouteService key loaded from {ORS_KEY_SOURCE}")
else:
    print("[MAPS] No OpenRouteService key found - routing will use OSRM")

WEB_API_PORT = 5050

WEB_LIVE_STORE = {}     # sensor -> latest predicted row (same shape as PRISMApp.live_latest)
WEB_RESULTS_STORE = {}  # sensor -> static accuracy summary, filled once analysis finishes

_web_api_thread = None


def start_web_api():
    """
    Starts the Flask API on a daemon background thread, once. Safe
    to call multiple times — only the first call actually starts
    the server. If Flask isn't installed, this quietly does nothing
    (the desktop app works exactly the same either way) and the
    caller can check FLASK_AVAILABLE to decide whether to mention
    it to the user.
    """

    global _web_api_thread

    if not FLASK_AVAILABLE or _web_api_thread is not None:
        return

    api = Flask("prism_web_bridge")

    @api.after_request
    def _add_cors_headers(response):

        # Allow any webpage (including a plain local .html file) to
        # fetch this API, since it's read-only telemetry, not a
        # sensitive endpoint.
        response.headers["Access-Control-Allow-Origin"] = "*"
        response.headers["Access-Control-Allow-Methods"] = "GET, OPTIONS"

        return response

    @api.route("/api/live")
    def _get_live():

        return jsonify({
            "sensors": WEB_LIVE_STORE,
            "server_time": time.strftime("%Y-%m-%d %H:%M:%S"),
        })

    @api.route("/api/results")
    def _get_results():

        return jsonify(WEB_RESULTS_STORE)

    @api.route("/api/status")
    def _get_status():

        return jsonify({
            "status": "online",
            "sensors_tracked": list(WEB_LIVE_STORE.keys()),
            "has_results": bool(WEB_RESULTS_STORE),
        })

    def _run():

        try:
            api.run(host="0.0.0.0", port=WEB_API_PORT, debug=False, use_reloader=False, threaded=True)
        except Exception as error:
            print(f"[web bridge] could not start on port {WEB_API_PORT}: {error}")

    _web_api_thread = threading.Thread(target=_run, daemon=True)
    _web_api_thread.start()


# ============================================================
# FIND DATA FILES
# ============================================================

def find_data_files():

    files = []

    if not os.path.exists(PROJECT_PATH):
        return files

    for file in os.listdir(PROJECT_PATH):

        if file.lower().endswith((".csv", ".xlsx", ".xls")):

            files.append(file)

    return sorted(files)


# ============================================================
# LOAD DATASET
# ============================================================

def load_dataset(file_path):

    if file_path.lower().endswith(".csv"):

        try:

            df = pd.read_csv(file_path)

        except UnicodeDecodeError:

            df = pd.read_csv(
                file_path,
                encoding="latin1"
            )

    else:

        df = pd.read_excel(file_path)

    df.columns = [

        str(column).strip()

        for column in df.columns
    ]

    return df


# ============================================================
# CHECK IF DATASET IS TRAINING DATASET
# ============================================================

def is_training_dataset(df):

    required_columns = [

        "T1",
        "T1_Status",

        "T2",
        "T2_Status",

        "T3",
        "T3_Status"
    ]

    return all(

        column in df.columns

        for column in required_columns
    )


# ============================================================
# FIND REFERENCE TRAINING DATASET
# ============================================================

def find_training_dataset():

    files = find_data_files()

    for file in files:

        file_path = os.path.join(
            PROJECT_PATH,
            file
        )

        try:

            df = load_dataset(
                file_path
            )

            if is_training_dataset(df):

                return file_path

        except Exception:

            pass

    return None


# ============================================================
# SAFE TRAIN TEST SPLIT
# ============================================================

def split_data(X, y):

    class_counts = pd.Series(
        y
    ).value_counts()

    if (

        len(class_counts) > 1

        and

        class_counts.min() >= 2
    ):

        return train_test_split(

            X,
            y,

            test_size=TEST_SIZE,

            random_state=RANDOM_STATE,

            stratify=y
        )

    return train_test_split(

        X,
        y,

        test_size=TEST_SIZE,

        random_state=RANDOM_STATE
    )


# ============================================================
# TRAIN ONE SENSOR
# ============================================================

def train_sensor(
    df,
    sensor,
    progress_callback
):

    progress_callback(
        f"{sensor}: Preparing machine learning data..."
    )

    status_column = f"{sensor}_Status"

    if sensor not in df.columns:

        raise ValueError(
            f"{sensor} column was not found."
        )

    if status_column not in df.columns:

        raise ValueError(
            f"{status_column} column was not found."
        )

    # --------------------------------------------------------
    # INPUT = SENSOR TEMPERATURE
    # TARGET = SENSOR STATUS
    # --------------------------------------------------------

    X = pd.DataFrame()

    X[sensor] = pd.to_numeric(

        df[sensor],

        errors="coerce"
    )

    y = df[
        status_column
    ]

    valid_rows = (

        X[sensor].notna()

        &

        y.notna()
    )

    X = X.loc[
        valid_rows
    ].reset_index(
        drop=True
    )

    y = y.loc[
        valid_rows
    ].astype(
        str
    ).reset_index(
        drop=True
    )

    if len(X) < 10:

        raise ValueError(
            f"Not enough valid data for {sensor}."
        )

    # --------------------------------------------------------
    # LABEL ENCODING
    # --------------------------------------------------------

    progress_callback(
        f"{sensor}: Encoding status classes..."
    )

    encoder = LabelEncoder()

    y_encoded = encoder.fit_transform(
        y
    )

    number_of_classes = len(
        np.unique(
            y_encoded
        )
    )

    if number_of_classes < 2:

        raise ValueError(
            f"{sensor} requires at least two status classes."
        )

    # --------------------------------------------------------
    # TRAIN TEST SPLIT
    # --------------------------------------------------------

    progress_callback(
        f"{sensor}: Splitting training and testing data..."
    )

    X_train, X_test, y_train, y_test = split_data(

        X,

        y_encoded
    )

    # ========================================================
    # RANDOM FOREST
    # ========================================================

    progress_callback(
        f"{sensor}: Training Random Forest..."
    )

    rf_model = RandomForestClassifier(

        n_estimators=150,

        random_state=RANDOM_STATE,

        n_jobs=1
    )

    rf_training_start = time.perf_counter()

    rf_model.fit(

        X_train,

        y_train
    )

    rf_training_time = (

        time.perf_counter()

        -

        rf_training_start
    )

    rf_test_prediction = rf_model.predict(
        X_test
    )

    rf_accuracy = (

        accuracy_score(

            y_test,

            rf_test_prediction
        )

        * 100
    )

    # ========================================================
    # XGBOOST
    # ========================================================

    progress_callback(
        f"{sensor}: Training XGBoost..."
    )

    if number_of_classes == 2:

        xgb_model = XGBClassifier(

            n_estimators=100,

            max_depth=5,

            learning_rate=0.08,

            subsample=0.9,

            colsample_bytree=0.9,

            random_state=RANDOM_STATE,

            n_jobs=1,

            objective="binary:logistic",

            eval_metric="logloss",

            verbosity=0
        )

    else:

        xgb_model = XGBClassifier(

            n_estimators=100,

            max_depth=5,

            learning_rate=0.08,

            subsample=0.9,

            colsample_bytree=0.9,

            random_state=RANDOM_STATE,

            n_jobs=1,

            objective="multi:softprob",

            num_class=number_of_classes,

            eval_metric="mlogloss",

            verbosity=0
        )

    xgb_training_start = time.perf_counter()

    xgb_model.fit(

        X_train,

        y_train
    )

    xgb_training_time = (

        time.perf_counter()

        -

        xgb_training_start
    )

    xgb_test_prediction = xgb_model.predict(
        X_test
    )

    xgb_test_prediction = np.asarray(
        xgb_test_prediction
    ).astype(
        int
    )

    xgb_accuracy = (

        accuracy_score(

            y_test,

            xgb_test_prediction
        )

        * 100
    )

    progress_callback(
        f"{sensor}: Machine learning model ready \u2713"
    )

    return {

        "sensor": sensor,

        "encoder": encoder,

        "rf_model": rf_model,

        "xgb_model": xgb_model,

        "classes": encoder.classes_,

        "rf_accuracy": rf_accuracy,

        "xgb_accuracy": xgb_accuracy,

        "rf_training_time": rf_training_time,

        "xgb_training_time": xgb_training_time,

        "X_train": X_train,

        "y_train": y_train,
    }


# ============================================================
# EVALUATE ONE SENSOR
# ============================================================

def evaluate_sensor(
    evaluation_df,
    sensor,
    model_data
):

    if sensor not in evaluation_df.columns:

        raise ValueError(
            f"{sensor} was not found in evaluation dataset."
        )

    temperatures = pd.to_numeric(

        evaluation_df[sensor],

        errors="coerce"
    )

    temperatures = temperatures.dropna().reset_index(
        drop=True
    )

    X_eval = pd.DataFrame()

    X_eval[sensor] = temperatures

    # ========================================================
    # RANDOM FOREST PREDICTION
    # ========================================================

    rf_prediction_start = time.perf_counter()

    rf_prediction = model_data[
        "rf_model"
    ].predict(
        X_eval
    )

    rf_probability = model_data[
        "rf_model"
    ].predict_proba(
        X_eval
    )

    rf_prediction_time = (

        time.perf_counter()

        -

        rf_prediction_start

    ) * 1000

    rf_prediction = np.asarray(
        rf_prediction
    ).astype(
        int
    )

    rf_status = model_data[
        "encoder"
    ].inverse_transform(
        rf_prediction
    )

    rf_confidence = (

        np.max(

            rf_probability,

            axis=1
        )

        * 100
    )

    # ========================================================
    # XGBOOST PREDICTION
    # ========================================================

    xgb_prediction_start = time.perf_counter()

    xgb_prediction = model_data[
        "xgb_model"
    ].predict(
        X_eval
    )

    xgb_probability = model_data[
        "xgb_model"
    ].predict_proba(
        X_eval
    )

    xgb_prediction_time = (

        time.perf_counter()

        -

        xgb_prediction_start

    ) * 1000

    xgb_prediction = np.asarray(
        xgb_prediction
    ).astype(
        int
    )

    xgb_status = model_data[
        "encoder"
    ].inverse_transform(
        xgb_prediction
    )

    xgb_confidence = (

        np.max(

            xgb_probability,

            axis=1
        )

        * 100
    )

    result_table = pd.DataFrame({

        "Temperature": temperatures,

        "RF Status": rf_status,

        "RF Confidence": rf_confidence,

        "XGBoost Status": xgb_status,

        "XGBoost Confidence": xgb_confidence
    })

    return {

        "table": result_table,

        "temperatures": temperatures,

        "rf_prediction_time": rf_prediction_time,

        "xgb_prediction_time": xgb_prediction_time
    }


# ============================================================
# LIVE / DYNAMIC EXCEL MONITORING
#
# Additive only — these functions don't change how a model is
# trained or how a prediction is made. read_live_dataset() just
# gets a fresh copy of the live workbook's rows; the actual
# scoring of those rows still goes through the exact same
# evaluate_sensor() defined above. This is what lets the models
# trained on the static reference dataset also label the live
# thermocouple feed as new rows arrive.
# ============================================================

try:

    import xlwings as xw

    XLWINGS_AVAILABLE = True

except Exception:

    XLWINGS_AVAILABLE = False


def normalize_live_columns(df):
    """
    Tolerates common header variants from a live-generated sheet
    (e.g. 'T1 (°C)', 'T1 °C', 'T1(°C)') and maps them back to the
    plain T1 / T2 / T3 names the rest of the pipeline expects.

    Also recognizes thermocouple-logger 'channel' naming — not just
    a bare 'CH1', but CH1/CH2/CH3 appearing anywhere inside a longer,
    more descriptive header. This matters for real hardware add-ins:
    Microsoft Excel's own Data Streamer add-in, for example, writes
    headers like "Data In (From USB-SERIAL CH1)" rather than a plain
    "CH1", so an exact-match check would never fire on real data.
    """

    rename_map = {}

    for column in df.columns:

        clean = str(column).strip().upper()

        compact = (

            clean

            .replace(" ", "")

            .replace("\u00b0", "")

            .replace("(", "")

            .replace(")", "")

            .replace("C", "")
        )

        if compact in ("T1",):
            rename_map[column] = "T1"

        elif compact in ("T2",):
            rename_map[column] = "T2"

        elif compact in ("T3",):
            rename_map[column] = "T3"

        else:

            for n in (1, 2, 3):

                token = f"CH{n}"

                idx = clean.find(token)

                if idx == -1:
                    continue

                # guard against matching inside a larger number,
                # e.g. "CH10" would otherwise also match "CH1"
                after_char = clean[idx + len(token):idx + len(token) + 1]

                if after_char.isdigit():
                    continue

                rename_map[column] = f"T{n}"
                break

    df = df.rename(columns=rename_map)

    df.columns = [str(column).strip() for column in df.columns]

    return df


def read_live_dataset(path):
    """
    Reads the current contents of a live/dynamic Excel file.

    If xlwings is available and the workbook happens to be open
    in Excel at the same time (e.g. a generator script is writing
    to it live), reads straight from the open workbook so there's
    no file-lock conflict. Otherwise falls back to a normal
    load_dataset() call with a few short retries, since the
    generator may briefly hold the file while saving.
    """

    if XLWINGS_AVAILABLE:

        try:

            target = os.path.abspath(path).lower()

            for app in xw.apps:

                for book in app.books:

                    try:

                        current = os.path.abspath(book.fullname).lower()

                        if current != target:
                            continue

                        sheet = book.sheets.active

                        values = sheet.used_range.value

                        if values and len(values) >= 2:

                            headers = values[0]
                            rows = values[1:]

                            df = pd.DataFrame(rows, columns=headers)
                            df = df.dropna(how="all")

                            return normalize_live_columns(df)

                    except Exception:

                        continue

        except Exception:

            pass

    last_error = None

    for attempt in range(5):

        try:

            df = load_dataset(path)

            return normalize_live_columns(df)

        except Exception as error:

            last_error = error

            time.sleep(0.2)

    if last_error:

        raise last_error


# ============================================================
# UI THEME / DESIGN TOKENS
# (visual-only constants — nothing below this line touches
#  data loading, training, or prediction logic)
# ============================================================

THEME = {

    "bg":            "#05090f",
    "bg_panel":      "#0d1626",
    "bg_card":       "#111e33",
    "bg_card_alt":   "#0b1729",

    "accent":        "#38d6f0",
    "accent_dim":    "#1e5a68",
    "accent2":       "#c084fc",
    "accent2_dim":   "#5b3a78",

    "good":          "#4ade80",
    "warn":          "#facc15",
    "bad":           "#f87171",

    "text":          "#eaf4fb",
    "text_dim":      "#7e93ab",

    "border":        "#1c2c44",
}


# Brighter, blue-forward palette used on the Overview/Home page only
# — the rest of the app keeps the original THEME so this is scoped
# rather than a global (riskier) re-theme.
EV_BLUE_BRIGHT = "#5fc4ff"
EV_BLUE        = "#2f8fff"
EV_BLUE_DIM    = "#1c4a78"
EV_BG          = "#0a1524"
EV_PANEL       = "#102037"
EV_CARD        = "#16294a"
EV_CARD_ALT    = "#122036"


def status_color(status_text):
    """
    Purely cosmetic helper: maps a predicted status label to a
    dashboard color. Does not change / re-interpret the
    prediction itself, only how it is displayed.
    """

    text = str(status_text).strip().lower()

    bad_words = ["fault", "fail", "critical", "danger", "over", "high", "hot"]
    warn_words = ["warn", "caution", "moderate", "medium", "check"]
    good_words = ["normal", "safe", "ok", "good", "stable", "healthy", "low"]

    for word in bad_words:
        if word in text:
            return THEME["bad"]

    for word in warn_words:
        if word in text:
            return THEME["warn"]

    for word in good_words:
        if word in text:
            return THEME["good"]

    return THEME["accent"]


# ============================================================
# HIGH-END RENDERING HELPERS
# (gradient backdrops, glass/rounded panels, glow buttons)
#
# These are pure presentation utilities. If Pillow is not
# installed, every helper below degrades to a flat, sharp-
# cornered tkinter drawing instead of crashing.
# ============================================================

_IMAGE_REFS = []  # keeps PhotoImage objects alive (tkinter needs a ref)
_GLASS_IMAGE_CACHE = {}  # avoids re-rendering identically-sized cards/chips


def _hex_to_rgb(hex_color):

    hex_color = hex_color.lstrip("#")

    return tuple(int(hex_color[i:i + 2], 16) for i in (0, 2, 4))


def _shade(rgb, amount):

    return tuple(max(0, min(255, c + amount)) for c in rgb)


_GRADIENT_IMAGE_CACHE = {}


def build_gradient_image(width, height, top_hex, bottom_hex, glow=True):
    """
    Smooth vertical gradient with two soft neon 'bloom' spots.

    Cached by (size, colors) — the dashboard builds several tabs
    that all share the same content-area size and theme colors, so
    without this cache every tab would redo an expensive full-size
    Gaussian blur on startup (this is what was causing the app to
    freeze for a few seconds before becoming responsive). The blur
    itself also runs on a small downscaled copy and is scaled back
    up, since a blur that size is visually identical at a fraction
    of the cost.
    """

    width, height = max(2, int(width)), max(2, int(height))

    if not PIL_AVAILABLE:
        return None

    cache_key = (width, height, top_hex, bottom_hex, glow)

    cached = _GRADIENT_IMAGE_CACHE.get(cache_key)

    if cached is not None:
        return cached

    top = _hex_to_rgb(top_hex)
    bottom = _hex_to_rgb(bottom_hex)

    img = Image.new("RGB", (width, height), top)
    draw = ImageDraw.Draw(img)

    for y in range(height):

        t = y / max(1, height - 1)

        r = int(top[0] * (1 - t) + bottom[0] * t)
        g = int(top[1] * (1 - t) + bottom[1] * t)
        b = int(top[2] * (1 - t) + bottom[2] * t)

        draw.line([(0, y), (width, y)], fill=(r, g, b))

    if glow:

        img = img.convert("RGBA")

        # render the glow at a fraction of the real size, blur that
        # small copy (cheap), then scale it back up — a blurred
        # gradient has no fine detail, so this looks identical to a
        # full-resolution blur but is dramatically faster
        scale = 4
        sw, sh = max(1, width // scale), max(1, height // scale)

        glow_layer = Image.new("RGBA", (sw, sh), (0, 0, 0, 0))
        gd = ImageDraw.Draw(glow_layer)

        cyan = _hex_to_rgb(THEME["accent"])
        purple = _hex_to_rgb(THEME["accent2"])

        gd.ellipse(
            [sw * 0.55, -sh * 0.40, sw * 1.3, sh * 0.62],
            fill=cyan + (60,)
        )

        gd.ellipse(
            [-sw * 0.32, sh * 0.48, sw * 0.42, sh * 1.45],
            fill=purple + (52,)
        )

        blur_radius = min(28, max(6, int(min(sw, sh) * 0.16)))

        glow_layer = glow_layer.filter(ImageFilter.GaussianBlur(blur_radius))
        glow_layer = glow_layer.resize((width, height), Image.BILINEAR)

        img = Image.alpha_composite(img, glow_layer)

    photo = ImageTk.PhotoImage(img)

    _IMAGE_REFS.append(photo)

    _GRADIENT_IMAGE_CACHE[cache_key] = photo

    return photo


_NEON_FONT_CANDIDATES = [
    "arialbd.ttf", "Arial Bold.ttf", "ArialBd.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/Library/Fonts/Arial Bold.ttf",
]


def _load_bold_font(size):

    for name in _NEON_FONT_CANDIDATES:

        try:
            return ImageFont.truetype(name, size)
        except Exception:
            continue

    return None


def build_neon_text_image(text, font_size=40, glow_hex=THEME["accent"], text_hex="#f4faff",
                           glow_strength=14, padding=44):
    """
    Renders `text` onto a transparent image with a soft colored glow
    halo behind it — a crisp white letterform sitting on a blurred
    bloom of `glow_hex`, the way a lit cockpit display reads, rather
    than flat tkinter text. Returns None (caller falls back to a
    plain tk.Label) if Pillow or a usable bold font isn't available,
    so this never crashes the app over a missing font file.
    """

    if not PIL_AVAILABLE:
        return None

    font = _load_bold_font(font_size)

    if font is None:
        return None

    dummy = Image.new("RGBA", (10, 10))
    bbox = ImageDraw.Draw(dummy).textbbox((0, 0), text, font=font)

    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]

    w = max(10, text_w + padding * 2)
    h = max(10, text_h + padding * 2)

    origin = (padding - bbox[0], padding - bbox[1])

    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))

    # glow halo: the same text, drawn solid, then heavily blurred,
    # composited a couple of times for a brighter core bloom
    glow_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(glow_layer).text(origin, text, font=font, fill=_hex_to_rgb(glow_hex) + (255,))
    glow_layer = glow_layer.filter(ImageFilter.GaussianBlur(glow_strength))

    img = Image.alpha_composite(img, glow_layer)
    img = Image.alpha_composite(img, glow_layer)  # double up for a hotter bloom

    # crisp foreground letterforms on top of the glow
    ImageDraw.Draw(img).text(origin, text, font=font, fill=_hex_to_rgb(text_hex) + (255,))

    photo = ImageTk.PhotoImage(img)

    _IMAGE_REFS.append(photo)

    return photo


def build_two_tone_disc(diameter, color1, color2):
    """
    Small circular badge filled with a diagonal two-color gradient
    (color1 top-left -> color2 bottom-right) — a genuine gradient
    fill rather than a flat color, used for active-state badges.
    Returns None if Pillow isn't available.
    """

    if not PIL_AVAILABLE:
        return None

    d = max(10, int(diameter))

    rgb1 = _hex_to_rgb(color1)
    rgb2 = _hex_to_rgb(color2)

    img = Image.new("RGBA", (d, d), (0, 0, 0, 0))
    px = img.load()

    cx = cy = d / 2
    radius = d / 2

    for y in range(d):

        for x in range(d):

            dx, dy = x - cx, y - cy

            if dx * dx + dy * dy > radius * radius:
                continue

            t = (x + y) / (2 * d)

            r = int(rgb1[0] + (rgb2[0] - rgb1[0]) * t)
            g = int(rgb1[1] + (rgb2[1] - rgb1[1]) * t)
            b = int(rgb1[2] + (rgb2[2] - rgb1[2]) * t)

            px[x, y] = (r, g, b, 255)

    photo = ImageTk.PhotoImage(img)

    _IMAGE_REFS.append(photo)

    return photo


def build_gradient_line(width, height, color1, color2):
    """Thin horizontal two-color gradient strip — used for header accent bars."""

    if not PIL_AVAILABLE:
        return None

    w, h = max(2, int(width)), max(1, int(height))

    rgb1 = _hex_to_rgb(color1)
    rgb2 = _hex_to_rgb(color2)

    img = Image.new("RGB", (w, h), rgb1)
    draw = ImageDraw.Draw(img)

    for x in range(w):

        t = x / max(1, w - 1)

        r = int(rgb1[0] + (rgb2[0] - rgb1[0]) * t)
        g = int(rgb1[1] + (rgb2[1] - rgb1[1]) * t)
        b = int(rgb1[2] + (rgb2[2] - rgb1[2]) * t)

        draw.line([(x, 0), (x, h)], fill=(r, g, b))

    photo = ImageTk.PhotoImage(img)

    _IMAGE_REFS.append(photo)

    return photo


def make_gradient_bar(parent, color1, color2, height=3):
    """
    Packs a thin horizontal two-color gradient bar into `parent`,
    replacing what used to be a flat single-color accent Frame.
    Regenerates on resize so it always spans the actual width.
    """

    canvas = tk.Canvas(parent, height=height, bg=parent["bg"], highlightthickness=0)
    canvas.pack(fill="x", side="top")

    def _draw(event=None):

        w = canvas.winfo_width()

        if w < 4:
            return

        img = build_gradient_line(w, height, color1, color2)

        canvas.delete("all")

        if img is not None:
            canvas.create_image(0, 0, anchor="nw", image=img)
        else:
            canvas.create_rectangle(0, 0, w, height, fill=color1, outline="")

    canvas.bind("<Configure>", _draw)

    return canvas


def build_glass_image(width, height, radius, fill_hex, border_hex=None, shadow=True):
    """Rounded, softly-gradiented 'glass' card with a blurred drop shadow.
    Cached by (size, radius, colors, shadow) since many identically
    sized cards/chips get built across the app's tabs."""

    width, height = max(10, int(width)), max(10, int(height))

    margin = 14 if shadow else 4

    if not PIL_AVAILABLE:
        return None, margin

    cache_key = (width, height, radius, fill_hex, border_hex, shadow)

    cached = _GLASS_IMAGE_CACHE.get(cache_key)

    if cached is not None:
        return cached, margin

    canvas_img = Image.new("RGBA", (width, height), (0, 0, 0, 0))

    if shadow:

        shadow_layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        sd = ImageDraw.Draw(shadow_layer)

        sd.rounded_rectangle(
            [margin, margin + 5, width - margin, height - margin + 5],
            radius=radius,
            fill=(0, 0, 0, 130)
        )

        shadow_layer = shadow_layer.filter(ImageFilter.GaussianBlur(7))

        canvas_img.alpha_composite(shadow_layer)

    cw, ch = width - 2 * margin, height - 2 * margin

    if cw > 0 and ch > 0:

        base = _hex_to_rgb(fill_hex)
        top_c = _shade(base, 16)

        grad = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
        gd2 = ImageDraw.Draw(grad)

        for y in range(ch):

            t = y / max(1, ch - 1)

            r = int(top_c[0] * (1 - t) + base[0] * t)
            g = int(top_c[1] * (1 - t) + base[1] * t)
            b = int(top_c[2] * (1 - t) + base[2] * t)

            gd2.line([(0, y), (cw, y)], fill=(r, g, b, 255))

        mask = Image.new("L", (cw, ch), 0)

        ImageDraw.Draw(mask).rounded_rectangle(
            [0, 0, cw - 1, ch - 1],
            radius=radius,
            fill=255
        )

        grad.putalpha(mask)

        canvas_img.alpha_composite(grad, (margin, margin))

        if border_hex:

            border_layer = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))

            ImageDraw.Draw(border_layer).rounded_rectangle(
                [0, 0, cw - 1, ch - 1],
                radius=radius,
                outline=_hex_to_rgb(border_hex) + (210,),
                width=2
            )

            canvas_img.alpha_composite(border_layer, (margin, margin))

    photo = ImageTk.PhotoImage(canvas_img)

    _IMAGE_REFS.append(photo)

    _GLASS_IMAGE_CACHE[cache_key] = photo

    return photo, margin


def draw_rounded_rect(canvas, x1, y1, x2, y2, radius, **kwargs):
    """Pure-tkinter smooth rounded rectangle (used when Pillow is absent)."""

    points = [
        x1 + radius, y1,
        x2 - radius, y1,
        x2, y1,
        x2, y1 + radius,
        x2, y2 - radius,
        x2, y2,
        x2 - radius, y2,
        x1 + radius, y2,
        x1, y2,
        x1, y2 - radius,
        x1, y1 + radius,
        x1, y1,
    ]

    return canvas.create_polygon(points, smooth=True, **kwargs)


# ============================================================
# ANIMATION HELPER
#
# Purely cosmetic utility used everywhere a widget's displayed
# number, bar, or needle changes — instead of snapping straight to
# the new value, it eases toward it over a few hundred ms so the
# UI feels alive (closer to a phone/EV cluster) rather than a
# static readout. This never changes WHAT value ends up displayed,
# only how the transition to it looks, and it never touches any
# model, prediction, or data-handling logic.
# ============================================================

def ease_out_cubic(t):
    return 1 - (1 - t) ** 3


def tab_is_hidden(widget):
    """
    True when `widget` lives inside a dashboard tab that is NOT the one
    on screen (PRISMApp.show_tab flags every other tab with _prism_hidden).

    All tabs are built up front and stacked on top of each other, so a
    widget in a hidden tab still counts as "mapped" to Tk and used to keep
    redrawing 20-30 times a second for nobody to see. Animation loops
    call this and go to sleep instead.
    """

    w = widget

    while w is not None:

        if getattr(w, "_prism_hidden", False):
            return True

        w = getattr(w, "master", None)

    return False


def animate_value(widget, start, end, apply_fn, duration_ms=380, steps=22, easing=ease_out_cubic):
    """
    Schedules `widget.after()` calls that interpolate from `start`
    to `end`, calling apply_fn(current_value) on every step. Safe
    to call again mid-animation (each call just starts a fresh
    interpolation from wherever `start` is passed in as).
    """

    if not widget.winfo_exists():
        return

    if start == end:
        apply_fn(end)
        return

    step_delay = max(8, int(duration_ms / max(1, steps)))

    def _tick(i=0):

        if not widget.winfo_exists():
            return

        t = min(1.0, i / steps)
        eased = easing(t)
        current = start + (end - start) * eased

        apply_fn(current)

        if i < steps:
            widget.after(step_delay, lambda: _tick(i + 1))

    _tick(0)


def blend_hex(hex1, hex2, t):
    """Linear-interpolate between two hex colors at t in [0, 1]."""

    r1, g1, b1 = _hex_to_rgb(hex1)
    r2, g2, b2 = _hex_to_rgb(hex2)

    r = int(r1 + (r2 - r1) * t)
    g = int(g1 + (g2 - g1) * t)
    b = int(b1 + (b2 - b1) * t)

    return "#%02x%02x%02x" % (r, g, b)


def animate_widget_colors(widget, target_bg, target_fg, duration_ms=220, steps=14):
    """
    Cross-fades a Label/Frame's bg (and fg, if it has one) toward
    target colors instead of snapping instantly — used for things
    like the sidebar's active-tab highlight.
    """

    if not widget.winfo_exists():
        return

    try:
        start_bg = widget.cget("bg")
        start_fg = widget.cget("fg") if "fg" in widget.keys() else None
    except tk.TclError:
        return

    if not str(start_bg).startswith("#"):
        start_bg = THEME["bg_panel"]

    if start_fg is not None and not str(start_fg).startswith("#"):
        start_fg = THEME["text"]

    step_delay = max(8, int(duration_ms / max(1, steps)))

    def _tick(i=0):

        if not widget.winfo_exists():
            return

        t = min(1.0, i / steps)
        eased = ease_out_cubic(t)

        try:

            if start_fg is not None:
                widget.config(bg=blend_hex(start_bg, target_bg, eased), fg=blend_hex(start_fg, target_fg, eased))
            else:
                widget.config(bg=blend_hex(start_bg, target_bg, eased))

        except tk.TclError:
            return

        if i < steps:
            widget.after(step_delay, lambda: _tick(i + 1))

    _tick(0)


class GradientBackground(tk.Frame):
    """
    Flat-color backdrop, used as the base container for every
    screen. This used to render a soft gradient + glow image and
    run a continuous "breathing" bezel animation, but that meant
    every tab (there are 6, all built up front and left running in
    the background even when not visible) had its own perpetual
    redraw loop — a real, ongoing performance cost, not just a
    one-time one. Kept as a flat solid fill instead: same simple
    `.body` container interface everywhere else in the app already
    expects, none of the per-frame cost.
    """

    def __init__(self, parent, top_hex=THEME["bg_panel"], bottom_hex=THEME["bg"],
                 bezel_hex=None, **kwargs):

        super().__init__(parent, bg=bottom_hex, **kwargs)

        self.top_hex = top_hex
        self.bottom_hex = bottom_hex

        self.canvas = tk.Canvas(self, bg=bottom_hex, highlightthickness=0, bd=0)
        self.canvas.pack(fill="both", expand=True)

        self.body = tk.Frame(self.canvas, bg=bottom_hex)

        self._window = self.canvas.create_window(0, 0, window=self.body, anchor="nw")

        self.canvas.bind("<Configure>", self._on_configure)

    def _on_configure(self, event):

        w, h = event.width, event.height

        self.canvas.coords(self._window, 0, 0)
        self.canvas.itemconfig(self._window, width=max(1, w), height=max(1, h))

    def stop_bezel(self):
        """Kept as a no-op for compatibility with existing call sites."""
        pass


class GlassPanel(tk.Frame):
    """
    Reusable rounded 'glass' card: soft shadow, subtle vertical
    gradient fill and optional glowing border. Falls back to a
    clean flat rounded panel (no Pillow) if needed.
    Pack/grid ordinary widgets inside `.content`.
    """

    def __init__(self, parent, fill_hex=THEME["bg_card"], radius=16,
                 border_hex=None, shadow=True, parent_bg=None, **kwargs):

        bg = parent_bg if parent_bg is not None else parent["bg"]

        had_explicit_size = ("width" in kwargs) or ("height" in kwargs)

        super().__init__(parent, bg=bg, **kwargs)

        self.fill_hex = fill_hex
        self.radius = radius
        self.border_hex = border_hex
        self.shadow = shadow

        # If a fixed width/height was requested up front, lock it in
        # immediately — otherwise tkinter's default propagate behaviour
        # will shrink this frame down to its (tiny, unsized) canvas
        # child the moment it's packed, before pack_propagate(False)
        # (set later, on-demand) ever gets a chance to run.
        if had_explicit_size:
            self.pack_propagate(False)
            self.grid_propagate(False)

        self.canvas = tk.Canvas(self, bg=bg, highlightthickness=0, bd=0)
        self.canvas.pack(fill="both", expand=True)

        self.content = tk.Frame(self.canvas, bg=fill_hex)

        self._window = self.canvas.create_window(0, 0, window=self.content, anchor="nw")

        self._last_size = (0, 0)
        self._resize_job = None

        self.canvas.bind("<Configure>", self._on_configure)

    def _on_configure(self, event):

        w, h = event.width, event.height

        if self._resize_job is not None:

            try:
                self.after_cancel(self._resize_job)
            except Exception:
                pass

        self._resize_job = self.after(60, lambda: self._render(w, h))

    def _render(self, w, h):

        if (w, h) == self._last_size or w < 10 or h < 10:
            return

        self._last_size = (w, h)

        self.canvas.delete("panelbg")

        img, margin = build_glass_image(
            w, h, self.radius, self.fill_hex, self.border_hex, self.shadow
        )

        if img is not None:

            self.canvas.create_image(0, 0, anchor="nw", image=img, tags="panelbg")

        else:

            draw_rounded_rect(

                self.canvas,
                margin, margin, w - margin, h - margin,
                self.radius,
                fill=self.fill_hex,
                outline=self.border_hex or "",
                width=2 if self.border_hex else 0,
                tags="panelbg"
            )

        self.canvas.tag_lower("panelbg")

        inset = margin + max(6, self.radius // 2)

        self.canvas.coords(self._window, inset, inset)

        self.canvas.itemconfig(
            self._window,
            width=max(10, w - 2 * inset),
            height=max(10, h - 2 * inset)
        )

    def autosize(self, extra=0):
        """
        Fix the panel's minimum size to whatever its .content widgets
        naturally need (call after populating .content). The panel
        can still grow further if packed with fill/expand and extra
        room is available — it just won't start out at 0x0.
        """

        self.content.update_idletasks()

        w = self.content.winfo_reqwidth() + extra
        h = self.content.winfo_reqheight() + extra

        margin = 14 if self.shadow else 4
        inset = margin + max(6, self.radius // 2)

        self.configure(width=w + 2 * inset, height=h + 2 * inset)
        self.pack_propagate(False)


class GlowButton(tk.Label):
    """Rounded gradient 'pill' button with a hover glow, image-backed."""

    def __init__(self, parent, text, command, width=360, height=56,
                 fill_hex=THEME["accent"], hover_hex=THEME["accent2"],
                 text_color="#031018", font=("Arial", 14, "bold"), **kwargs):

        self._normal_img, _ = build_glass_image(width, height, height // 2, fill_hex, shadow=True)
        self._hover_img, _ = build_glass_image(width, height, height // 2, hover_hex, shadow=True)

        press_hex = "#%02x%02x%02x" % _shade(_hex_to_rgb(fill_hex), -45)
        self._press_img, _ = build_glass_image(width, height, height // 2, press_hex, shadow=False)

        if self._normal_img is not None:

            super().__init__(
                parent,
                image=self._normal_img,
                text=text,
                compound="center",
                fg=text_color,
                font=font,
                bg=parent["bg"],
                cursor="hand2",
                **kwargs
            )

        else:

            super().__init__(
                parent,
                text=text,
                fg=text_color,
                bg=fill_hex,
                font=font,
                padx=30,
                pady=15,
                cursor="hand2",
                **kwargs
            )

        self.command = command

        self.bind("<Button-1>", lambda e: self.command())

        if self._normal_img is not None:

            self.bind("<Enter>", lambda e: self.config(image=self._hover_img))
            self.bind("<Leave>", lambda e: self.config(image=self._normal_img))

            # quick tactile press-flash — cosmetic only, doesn't touch
            # when/whether the command actually fires
            self.bind("<ButtonPress-1>", lambda e: self.config(image=self._press_img), add="+")
            self.bind("<ButtonRelease-1>", lambda e: self.config(image=self._hover_img), add="+")

        else:

            self.bind("<Enter>", lambda e: self.config(bg=hover_hex))
            self.bind("<Leave>", lambda e: self.config(bg=fill_hex))
            self.bind("<ButtonPress-1>", lambda e: self.config(bg=press_hex), add="+")
            self.bind("<ButtonRelease-1>", lambda e: self.config(bg=hover_hex), add="+")


class PulseDot(tk.Canvas):
    """A small 'system online' indicator dot with a smooth breathing
    glow, instead of a hard on/off blink. Sleeps while its tab is hidden."""

    def __init__(self, parent, color=THEME["good"], size=12, **kwargs):

        pad = 5

        super().__init__(
            parent,
            width=size + pad * 2,
            height=size + pad * 2,
            bg=parent["bg"],
            highlightthickness=0,
            **kwargs
        )

        self.color = color
        self.size = size
        self.pad = pad

        self._glow = self.create_oval(0, 0, 0, 0, outline=color, width=1)
        self.oval = self.create_oval(
            pad, pad, pad + size, pad + size,
            fill=color, outline=""
        )

        self._breathe(0)

    def _breathe(self, i):

        try:

            # a dot in a tab that is not on screen does not need to animate
            if tab_is_hidden(self):
                self.after(400, lambda: self._breathe(i))
                return

            t = (math.sin(i / 9.3) + 1) / 2  # 0..1 smooth oscillation

            rgb = _hex_to_rgb(self.color)
            dim_rgb = _shade(rgb, -110)
            blended = tuple(int(dim_rgb[c] + (rgb[c] - dim_rgb[c]) * t) for c in range(3))
            fill = "#%02x%02x%02x" % blended

            glow_r = self.size / 2 + 1 + t * (self.pad - 1)
            cx = cy = self.size / 2 + self.pad

            self.coords(self._glow, cx - glow_r, cy - glow_r, cx + glow_r, cy + glow_r)
            self.itemconfig(self._glow, outline=fill)
            self.itemconfig(self.oval, fill=fill)

            self.after(90, lambda: self._breathe(i + 1))

        except tk.TclError:
            pass


class PulseLine(tk.Canvas):
    """
    A continuously scrolling ECG/telemetry-style waveform — flat
    baseline with a periodic heartbeat spike — used under headers
    for a "the system is alive" cockpit feel. Purely decorative,
    no data behind it.

    PERFORMANCE: the line is created once and only its coordinates are
    updated each frame (it used to be deleted and re-created, with a
    heavy smoothing setting, 22 times a second).
    """

    def __init__(self, parent, width=400, height=22, color=THEME["accent"], period=150, **kwargs):

        super().__init__(
            parent, width=width, height=height,
            bg=parent["bg"], highlightthickness=0, **kwargs
        )

        self.w = width
        self.h = height
        self.color = color
        self.period = period
        self._offset = 0
        self._running = True

        self._line = self.create_line(
            0, height / 2, width, height / 2,
            fill=color, width=2, smooth=True, splinesteps=4
        )

        self._animate()

    def _wave_y(self, x):

        mid = self.h / 2
        pos = (x + self._offset) % self.period

        if pos < 8:
            return mid - pos * 2.2
        if pos < 16:
            return mid - (16 - pos) * 2.2
        if pos < 22:
            return mid + (pos - 16) * 3.6
        if pos < 28:
            return mid + (28 - pos) * 3.6

        return mid + math.sin((x + self._offset) / 9.0) * 1.2

    def _animate(self):

        if not self._running or not self.winfo_exists():
            return

        step = 6
        points = []

        for x in range(0, self.w + step, step):
            points.extend([x, self._wave_y(x)])

        if len(points) >= 4:
            self.coords(self._line, *points)

        self._offset = (self._offset + 7) % self.period

        self.after(60, self._animate)

    def stop(self):
        self._running = False


class ArcGauge(tk.Canvas):
    """
    Semi-circular 'speedometer' style gauge used across the
    dashboard to visualise confidence / accuracy as a dial,
    like a car instrument cluster needle.
    """

    def __init__(self, parent, size=170, label="", accent=THEME["accent"], **kwargs):

        super().__init__(
            parent,
            width=size,
            height=int(size * 0.92),
            bg=parent["bg"],
            highlightthickness=0,
            **kwargs
        )

        self.size = size
        self.accent = accent
        self.label = label

        self.set_value(0, "--")

    def set_value(self, percent, status_text="", sub_text=""):

        percent = max(0, min(100, percent))

        self.delete("all")

        size = self.size
        cx, cy = size / 2, size * 0.52
        radius = size * 0.38

        start_angle = 180
        span_angle = 180

        # background track
        self.create_arc(

            cx - radius, cy - radius,
            cx + radius, cy + radius,

            start=start_angle,
            extent=-span_angle,

            style="arc",
            outline=THEME["border"],
            width=12
        )

        # colored progress arc
        color = status_color(status_text) if status_text else self.accent

        progress_extent = span_angle * (percent / 100.0)

        if progress_extent > 0:

            self.create_arc(

                cx - radius, cy - radius,
                cx + radius, cy + radius,

                start=start_angle,
                extent=-progress_extent,

                style="arc",
                outline=color,
                width=12
            )

        # tick marks
        for i in range(0, 11):

            angle = math.radians(180 - (i * 18))

            x1 = cx + (radius - 8) * math.cos(angle)
            y1 = cy - (radius - 8) * math.sin(angle)

            x2 = cx + (radius + 2) * math.cos(angle)
            y2 = cy - (radius + 2) * math.sin(angle)

            self.create_line(x1, y1, x2, y2, fill=THEME["text_dim"], width=1)

        # needle
        needle_angle = math.radians(180 - (180 * (percent / 100.0)))

        nx = cx + (radius - 6) * math.cos(needle_angle)
        ny = cy - (radius - 6) * math.sin(needle_angle)

        self.create_line(
            cx, cy, nx, ny,
            fill=THEME["text"],
            width=3
        )

        self.create_oval(
            cx - 5, cy - 5, cx + 5, cy + 5,
            fill=color,
            outline=""
        )

        # value text
        self.create_text(
            cx, cy - radius * 0.4,
            text=f"{percent:.0f}%",
            fill=THEME["text"],
            font=("Consolas", 15, "bold")
        )

        label_y = cy + radius * 0.42 + 16

        if self.label:

            self.create_text(
                cx, label_y,
                text=self.label,
                fill=THEME["text_dim"],
                font=("Arial", 9, "bold")
            )

        if sub_text:

            self.create_text(
                cx, label_y + 17,
                text=sub_text,
                fill=color,
                font=("Arial", 10, "bold")
            )


class RingGauge(tk.Canvas):
    """
    YouTube-loading style gauge: two concentric faint rings drawn
    with create_oval (bulletproof full circles in Tkinter) with a
    single small colored dot continuously orbiting the outer ring.
    Percentage and label sit in the vertical center stack (icon + %,
    label, status word).

    Same class name, public API (set_value / stop_shimmer) and
    constructor signature as before, so nothing else in the app changes.

    PERFORMANCE: every ring / text item is created ONCE. Each animation
    frame only moves the orbiting dot (one coords call); set_value only
    edits the text items. It used to delete and re-create ALL items
    25 times a second - including the emoji icon - even while its tab
    was hidden. It now also sleeps while its tab is not on screen.
    """

    ROTATION_MS = 50           # 20 fps
    ROTATE_STEP_DEG = 6.5      # keeps the same orbit speed as 5 deg / 40 ms

    def __init__(self, parent, size=190, label="", icon="", accent=THEME["accent"], **kwargs):

        super().__init__(
            parent,
            width=size,
            height=size,
            bg=parent["bg"],
            highlightthickness=0,
            **kwargs
        )

        self.size = size
        self.accent = accent
        self.label = label
        self.icon = icon
        self._current_percent = 0
        self._current_status = ""
        self._current_subtext = ""

        # orbit animation state
        self._rotation_angle_deg = 0.0
        self._rotation_job = None
        self._rotation_running = False

        self._build()
        self._start_rotation()

        # stop the animation cleanly if the widget is destroyed
        self.bind("<Destroy>", lambda e: self._stop_rotation())

    def set_value(self, percent, status_text="", sub_text=""):

        percent = max(0, min(100, percent))

        self._current_percent = percent
        self._current_status = status_text
        self._current_subtext = sub_text

        self._refresh_texts()

    def stop_shimmer(self):
        """Kept for compatibility with existing call sites."""
        self._stop_rotation()

    def _color_for_current(self):

        if self._current_status:
            c = status_color(self._current_status)
            if c and c != THEME["accent"]:
                return c

        return self.accent

    # -------- build once --------

    def _build(self):

        size = self.size
        cx = cy = size / 2

        self._cx = cx
        self._cy = cy
        self._outer_r = size * 0.42
        inner_r = size * 0.32
        self._dot_r = max(4, int(size * 0.03))

        self.delete("all")

        # Two concentric faint rings drawn with create_oval — Tkinter's
        # proper closed-shape primitive, unlike create_arc(0, 360).
        self.create_oval(
            cx - self._outer_r, cy - self._outer_r, cx + self._outer_r, cy + self._outer_r,
            outline=THEME["border"], width=1, fill=""
        )

        self.create_oval(
            cx - inner_r, cy - inner_r, cx + inner_r, cy + inner_r,
            outline=THEME["border"], width=1, fill=""
        )

        # the single orbiting dot (moved each frame, never re-created)
        self._dot = self.create_oval(0, 0, 0, 0, fill=self.accent, outline="")
        self._move_dot()

        icon_size = max(14, int(size * 0.11))
        pct_size = max(16, int(size * 0.16))
        label_size = max(9, int(size * 0.06))
        status_size = max(8, int(size * 0.055))

        if self.icon:
            self.create_text(
                cx, cy - size * 0.16,
                text=self.icon, font=("Segoe UI Emoji", icon_size)
            )

        self._pct_item = self.create_text(
            cx, cy - size * 0.02,
            text="0%", fill=THEME["text"], font=("Arial", pct_size, "bold")
        )

        if self.label:
            self.create_text(
                cx, cy + size * 0.12,
                text=self.label, fill=THEME["text_dim"], font=("Arial", label_size, "bold")
            )

        self._status_item = self.create_text(
            cx, cy + size * 0.20,
            text="", fill=self.accent, font=("Consolas", status_size, "bold")
        )

    def _move_dot(self):

        angle = math.radians(self._rotation_angle_deg - 90)  # start at top

        x = self._cx + self._outer_r * math.cos(angle)
        y = self._cy + self._outer_r * math.sin(angle)

        r = self._dot_r

        self.coords(self._dot, x - r, y - r, x + r, y + r)

    def _refresh_texts(self):

        color = self._color_for_current()

        subtext = self._current_subtext or self._current_status

        self.itemconfig(self._pct_item, text=f"{int(round(self._current_percent))}%")
        self.itemconfig(self._status_item, text=str(subtext).upper() if subtext else "", fill=color)
        self.itemconfig(self._dot, fill=color)

    # -------- orbit animation --------

    def _start_rotation(self):

        if self._rotation_running:
            return

        self._rotation_running = True
        self._tick_rotation()

    def _stop_rotation(self):

        self._rotation_running = False

        if self._rotation_job is not None:
            try:
                self.after_cancel(self._rotation_job)
            except Exception:
                pass
            self._rotation_job = None

    def _tick_rotation(self):

        if not self._rotation_running:
            return

        if not self.winfo_exists():
            self._rotation_running = False
            return

        # a gauge in a tab that is not on screen does not need to animate
        if tab_is_hidden(self):
            self._rotation_job = self.after(300, self._tick_rotation)
            return

        self._rotation_angle_deg = (
            self._rotation_angle_deg + self.ROTATE_STEP_DEG
        ) % 360

        try:
            self._move_dot()
        except tk.TclError:
            self._rotation_running = False
            return

        self._rotation_job = self.after(self.ROTATION_MS, self._tick_rotation)


class SpeedoGauge(tk.Frame):
    """
    Matches the design in the reference image the user shared: two
    concentric faint rings (drawn with create_oval, which is
    bulletproof for full circles in Tkinter), a single small dot
    that orbits the outer ring like YouTube's loading indicator,
    and a stacked center layout of icon + percentage + sensor
    label + status word.

    Uses create_oval instead of create_arc(0, 360) because oval
    reliably draws a full closed circle outline while arc has
    rendering bugs at exactly 360 degrees.
    """

    ROTATION_MS = 40           # ~25 fps
    ROTATE_STEP_DEG = 5        # dot moves 5 degrees per tick

    def __init__(self, parent, size=220, label="", accent=THEME["accent"], **kwargs):

        super().__init__(parent, bg=parent["bg"], **kwargs)

        self.size = size
        self.accent = accent
        self.label = label

        self._canvas = tk.Canvas(
            self,
            width=size,
            height=size,
            bg=parent["bg"],
            highlightthickness=0,
            bd=0,
        )
        self._canvas.pack(side="top")

        # gauge state
        self._current_percent = 0.0
        self._current_status = ""
        self._current_subtext = ""
        self._rotation_angle_deg = 0.0
        self._rotation_job = None
        self._rotation_running = False

        # first paint + start the orbit animation
        self._render()
        self._start_rotation()

        self.bind("<Destroy>", lambda e: self._stop_rotation())

    # -------- public API --------

    def set_value(self, percent, status_text="", sub_text=""):

        percent = max(0.0, min(100.0, float(percent)))

        self._current_percent = percent
        self._current_status = status_text
        self._current_subtext = sub_text

        self._render()

    def stop_shimmer(self):
        self._stop_rotation()

    # -------- helpers --------

    def _color_for_current(self):

        if self._current_status:
            c = status_color(self._current_status)
            if c and c != THEME["accent"]:
                return c

        return self.accent

    # -------- orbit animation --------

    def _start_rotation(self):

        if self._rotation_running:
            return

        self._rotation_running = True
        self._tick_rotation()

    def _stop_rotation(self):

        self._rotation_running = False

        if self._rotation_job is not None:
            try:
                self.after_cancel(self._rotation_job)
            except Exception:
                pass
            self._rotation_job = None

    def _tick_rotation(self):

        if not self._rotation_running:
            return

        if not self.winfo_exists():
            self._rotation_running = False
            return

        self._rotation_angle_deg = (
            self._rotation_angle_deg + self.ROTATE_STEP_DEG
        ) % 360

        try:
            self._render()
        except tk.TclError:
            self._rotation_running = False
            return

        self._rotation_job = self.after(self.ROTATION_MS, self._tick_rotation)

    # -------- rendering --------

    def _render(self):

        self._canvas.delete("all")

        size = self.size
        cx = cy = size / 2

        # Two concentric faint rings, sized proportionally to the
        # gauge. Outer ring is where the orbiting dot lives; inner
        # ring is a subtle secondary detail.
        outer_r = size * 0.42
        inner_r = size * 0.32

        ring_stroke_thin = 1

        # ---- 1) outer faint ring (create_oval = reliable full circle) ----
        self._canvas.create_oval(
            cx - outer_r, cy - outer_r, cx + outer_r, cy + outer_r,
            outline=THEME["border"],
            width=ring_stroke_thin,
            fill="",
        )

        # ---- 2) inner faint ring ----
        self._canvas.create_oval(
            cx - inner_r, cy - inner_r, cx + inner_r, cy + inner_r,
            outline=THEME["border"],
            width=ring_stroke_thin,
            fill="",
        )

        # ---- 3) orbiting dot on the outer ring ----
        # YouTube-loading style: one small colored dot chasing
        # around the outer ring at constant angular velocity.
        dot_angle_rad = math.radians(self._rotation_angle_deg - 90)  # start at top
        dot_x = cx + outer_r * math.cos(dot_angle_rad)
        dot_y = cy + outer_r * math.sin(dot_angle_rad)
        dot_r = max(4, int(size * 0.03))

        color_hex = self._color_for_current()

        self._canvas.create_oval(
            dot_x - dot_r, dot_y - dot_r, dot_x + dot_r, dot_y + dot_r,
            fill=color_hex,
            outline="",
        )

        # ---- 4) center stack: icon, %, sensor label, status ----
        # Stacked vertically with tight spacing, matching the
        # reference image exactly.
        icon_size = max(14, int(size * 0.11))
        pct_size = max(16, int(size * 0.15))
        label_size = max(9, int(size * 0.06))
        status_size = max(8, int(size * 0.055))

        # thermometer icon at the top of the stack
        self._canvas.create_text(
            cx, cy - size * 0.16,
            text="\U0001f321\ufe0f",
            font=("Segoe UI Emoji", icon_size),
        )

        # big percentage in the middle
        percent = self._current_percent

        self._canvas.create_text(
            cx, cy - size * 0.02,
            text=f"{int(round(percent))}%",
            fill=THEME["text"],
            font=("Arial", pct_size, "bold"),
        )

        # sensor label (SENSOR T1 / T2 / T3)
        if self.label:
            self._canvas.create_text(
                cx, cy + size * 0.12,
                text=self.label,
                fill=THEME["text_dim"],
                font=("Arial", label_size, "bold"),
            )

        # status word (NORMAL / CRITICAL / etc)
        subtext = self._current_subtext or self._current_status

        if subtext:
            self._canvas.create_text(
                cx, cy + size * 0.20,
                text=str(subtext).upper(),
                fill=color_hex,
                font=("Consolas", status_size, "bold"),
            )


class SmoothRingGauge(tk.Canvas):
    """
    Web-quality full-circle ring gauge, rendered with PIL for proper
    anti-aliasing so the stroke reads smooth at any size — no more
    jagged Tk arc pixels. A subtle rotating shimmer continuously
    orbits the ring so the widget feels alive without gimmicks.

    Two visual layers:
      1. STATIC layer: track (dim ring) + progress arc (bright,
         color = fault severity) + big centered percentage + label.
         Redrawn whenever set_value() changes something.
      2. ANIMATED layer: a soft glowing dot that slowly orbits
         the full ring at a constant rate, tinted the same color
         as the progress arc. Redrawn ~20 fps.

    Falls back to a plain flat-colored circle if PIL isn't available
    so the app never crashes over rendering.
    """

    def __init__(self, parent, size=200, label="", icon="\U0001f321\ufe0f",
                 accent=THEME["accent"], **kwargs):

        super().__init__(
            parent,
            width=size,
            height=size,
            bg=parent["bg"],
            highlightthickness=0,
            bd=0,
            **kwargs,
        )

        # LOCK the canvas to its declared size — without this, pack
        # geometry can shrink the canvas to half-height when it's
        # placed inside a frame with fill="both", producing the
        # half-arc-facing-up bug where only the top half of the ring
        # is visible.
        self.configure(width=size, height=size)
        self.pack_propagate(False)
        self.grid_propagate(False)

        self.size = size
        self.label = label
        self.icon = icon
        self.accent = accent

        self._current_percent = 0.0
        self._current_status = ""
        self._current_subtext = ""

        # background rendered PhotoImage (kept alive on self)
        self._bg_photo = None
        self._bg_image_id = None

        # foreground shimmer state
        self._shimmer_angle = 0.0
        self._shimmer_job = None
        self._shimmer_running = False

        # first paint with 0% so the widget isn't blank on creation
        self._render_static_layer()
        self._start_shimmer()

        # cancel the animation loop if the widget is destroyed
        self.bind("<Destroy>", lambda e: self._stop_shimmer())

    # --------------------------------------------------------
    # PUBLIC API (mirrors RingGauge for drop-in swapping)
    # --------------------------------------------------------

    def set_value(self, percent, status_text="", sub_text=""):

        percent = max(0.0, min(100.0, float(percent)))

        if (percent == self._current_percent
                and status_text == self._current_status
                and sub_text == self._current_subtext):
            return  # nothing changed, don't repaint

        self._current_percent = percent
        self._current_status = status_text
        self._current_subtext = sub_text

        self._render_static_layer()

    def stop_shimmer(self):
        self._stop_shimmer()

    # --------------------------------------------------------
    # STATIC LAYER  (PIL-rendered image, updated on value change)
    # --------------------------------------------------------

    def _color_for_current(self):

        if self._current_status:
            c = status_color(self._current_status)
            if c and c != THEME["accent"]:
                return c

        return self.accent

    def _render_static_layer(self):

        # -------- PIL path --------
        if PIL_AVAILABLE:

            scale = 3  # supersample for smoothness, then downsample
            size = self.size
            s = size * scale

            img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
            draw = ImageDraw.Draw(img)

            # geometry
            stroke = max(6, int(size * 0.08)) * scale
            margin = stroke // 2 + 6 * scale
            bbox = [margin, margin, s - margin, s - margin]

            color_hex = self._color_for_current()
            color_rgb = _hex_to_rgb(color_hex)
            track_rgb = _hex_to_rgb(THEME["border"])

            # 1) full-circle track (dim). Use ellipse+outline instead
            # of arc(0..360) because PIL's arc has a known rendering
            # bug at exactly 360deg where it draws only the two side
            # strokes and skips the top/bottom, producing the
            # "brackets around the percentage" look. ellipse with
            # outline+width guarantees a proper closed circle.
            draw.ellipse(
                bbox,
                outline=track_rgb + (255,),
                width=stroke,
            )

            # 2) progress arc (bright, starts at top, sweeps clockwise)
            sweep = 360.0 * (self._current_percent / 100.0)

            if sweep >= 359.9:

                # exactly full circle — use ellipse for the same
                # PIL-arc-at-360deg workaround as the track above
                draw.ellipse(
                    bbox,
                    outline=color_rgb + (255,),
                    width=stroke,
                )

            elif sweep > 0.5:

                # PIL angles: 0 = 3 o'clock, 90 = 6 o'clock (clockwise)
                # We want 0% to start at 12 o'clock, so subtract 90.
                start_angle = -90
                end_angle = -90 + sweep

                draw.arc(
                    bbox, start=start_angle, end=end_angle,
                    fill=color_rgb + (255,), width=stroke,
                )

            # 3) small round cap at the tip of the progress arc
            # (skip at 100% because a full circle has no tip)
            if 0.5 < sweep < 359.9:

                tip_angle_rad = math.radians(-90 + sweep)
                cx, cy = s / 2, s / 2
                radius = (s - 2 * margin) / 2
                tip_x = cx + radius * math.cos(tip_angle_rad)
                tip_y = cy + radius * math.sin(tip_angle_rad)
                cap_r = stroke * 0.55

                draw.ellipse(
                    [tip_x - cap_r, tip_y - cap_r, tip_x + cap_r, tip_y + cap_r],
                    fill=(255, 255, 255, 255),
                    outline=color_rgb + (255,),
                    width=max(1, int(stroke * 0.15)),
                )

            # supersample -> downsample = smooth
            img = img.resize((size, size), Image.LANCZOS)

            # composite the text with plain Tk labels drawn on top of
            # this photo, so text stays crisp at any DPI. (Rendering
            # crisp text INSIDE PIL is fiddly cross-platform.)

            self._bg_photo = ImageTk.PhotoImage(img)
            _IMAGE_REFS.append(self._bg_photo)

            # remove the previous image (if any) then re-add
            self.delete("bg")
            self.delete("centered")

            self._bg_image_id = self.create_image(
                size / 2, size / 2, image=self._bg_photo, tags="bg",
            )

        else:

            # -------- pure-Tk fallback (no PIL) --------
            self.delete("bg")
            self.delete("centered")

            size = self.size
            stroke = max(6, int(size * 0.08))
            margin = stroke + 6

            color_hex = self._color_for_current()

            self.create_oval(
                margin, margin, size - margin, size - margin,
                outline=THEME["border"], width=stroke, tags="bg",
            )

            sweep = 360.0 * (self._current_percent / 100.0)

            if sweep > 0.5:
                self.create_arc(
                    margin, margin, size - margin, size - margin,
                    start=90, extent=-sweep,
                    style="arc", outline=color_hex, width=stroke,
                    tags="bg",
                )

        # -------- text overlay (crisp Tk text) --------

        cx = cy = self.size / 2

        color_hex = self._color_for_current()

        # big percentage
        self.create_text(
            cx, cy - self.size * 0.03,
            text=f"{self._current_percent:.0f}%",
            fill=THEME["text"],
            font=("Arial", max(14, int(self.size * 0.20)), "bold"),
            tags="centered",
        )

        # small label under the percentage (sensor name)
        if self.label:
            self.create_text(
                cx, cy + self.size * 0.20,
                text=self.label,
                fill=THEME["text_dim"],
                font=("Arial", max(8, int(self.size * 0.06)), "bold"),
                tags="centered",
            )

        # optional third-line subtext (status word)
        if self._current_subtext:
            self.create_text(
                cx, cy + self.size * 0.34,
                text=self._current_subtext,
                fill=color_hex,
                font=("Consolas", max(8, int(self.size * 0.055)), "bold"),
                tags="centered",
            )

        # make sure animated shimmer draws above the static image
        self.tag_raise("centered")

    # --------------------------------------------------------
    # ANIMATED SHIMMER  (soft dot orbiting the ring)
    # --------------------------------------------------------

    def _start_shimmer(self):

        if self._shimmer_running:
            return

        self._shimmer_running = True
        self._tick_shimmer()

    def _stop_shimmer(self):

        self._shimmer_running = False

        if self._shimmer_job is not None:
            try:
                self.after_cancel(self._shimmer_job)
            except Exception:
                pass
            self._shimmer_job = None

    def _tick_shimmer(self):

        if not self._shimmer_running:
            return

        if not self.winfo_exists():
            self._shimmer_running = False
            return

        try:

            self.delete("shimmer")

            size = self.size
            stroke = max(6, int(size * 0.08))
            margin = stroke + 6
            cx, cy = size / 2, size / 2
            radius = (size - 2 * margin) / 2

            # advance orbit; slow, calm, contemplative
            self._shimmer_angle = (self._shimmer_angle + 3.5) % 360

            color_hex = self._color_for_current()

            # three trailing dots for a soft comet look
            for i in range(3):

                trail = self._shimmer_angle - i * 8
                rad = math.radians(trail - 90)

                x = cx + radius * math.cos(rad)
                y = cy + radius * math.sin(rad)

                dot_r = max(2, (stroke * 0.45) - i * 1.4)

                # brighter at the head, fainter down the trail
                fill = color_hex if i == 0 else THEME["accent_dim"]

                self.create_oval(
                    x - dot_r, y - dot_r, x + dot_r, y + dot_r,
                    fill=fill, outline="", tags="shimmer",
                )

            # keep text on top
            self.tag_raise("centered")

        except tk.TclError:
            self._shimmer_running = False
            return

        # ~20 fps
        self._shimmer_job = self.after(50, self._tick_shimmer)


class TempSpeedoGauge(tk.Frame):
    """
    Full-circle temperature gauge with an ORBITING colored segment,
    styled after modern EV instrument clusters. A short colored arc
    (~90 degrees, colored by fault severity) continuously rotates
    around a dim full-circle track. The center of the ring shows the
    temperature reading, the thermometer icon, sensor label, and a
    status word underneath.

    Uses only Tkinter's create_arc primitive with explicit start /
    extent angles, so no full-circle rendering bugs can occur.

    PERFORMANCE: the track, the orbit arc and all text are created
    ONCE. A frame only changes the orbit arc's start angle (one
    itemconfig call). It used to delete and re-create every item -
    including the emoji icon - 30 times a second, three gauges at a
    time, and kept doing so while another tab was showing. It now also
    sleeps while its tab is not on screen.
    """

    ROTATION_MS = 40           # 25 fps
    ROTATE_STEP_DEG = 5        # same orbit speed as before (4 deg / 33 ms)
    ARC_LENGTH_DEG = 90        # length of the orbiting colored segment

    def __init__(self, parent, size=280, sensor_name="T1", **kwargs):

        super().__init__(parent, bg=parent["bg"], **kwargs)

        self.size = size
        self.sensor_name = sensor_name

        # canvas holds the full circle + a small status label below
        self.canvas_h = size + 40

        self._canvas = tk.Canvas(
            self,
            width=size,
            height=self.canvas_h,
            bg=parent["bg"],
            highlightthickness=0,
            bd=0,
        )
        self._canvas.pack(side="top")

        # status label sits BELOW the canvas as a real Tk widget so
        # it can never be clipped by canvas geometry
        self._status_chip = tk.Label(
            self,
            text="\u2014",
            font=("Arial", 12, "bold"),
            fg=THEME["text_dim"],
            bg=parent["bg"],
        )
        self._status_chip.pack(side="top", pady=(4, 0))

        # gauge state
        self._current_temp = 0.0
        self._current_status = ""

        # orbit animation state
        self._rotation_angle_deg = 0.0
        self._rotation_job = None
        self._rotation_running = False

        self._build()
        self._start_rotation()

        # stop the animation cleanly if destroyed
        self.bind("<Destroy>", lambda e: self._stop_rotation())

    # -------- public API --------

    def set_value(self, temperature, status_text=""):

        self._current_temp = float(temperature)
        self._current_status = status_text

        color = self._color_for_current()

        self._status_chip.config(
            text=str(status_text).upper() if status_text else "\u2014",
            fg=color,
        )

        self._canvas.itemconfig(self._temp_item, text=f"{self._current_temp:.1f}\u00b0C")
        self._canvas.itemconfig(self._orbit, outline=color)

    def stop_shimmer(self):
        self._stop_rotation()

    # -------- helpers --------

    def _color_for_current(self):

        if self._current_status:
            c = status_color(self._current_status)
            if c:
                return c

        return THEME["accent"]

    # -------- build once --------

    def _build(self):

        c = self._canvas

        size = self.size
        stroke = max(10, int(size * 0.09))
        margin = stroke + 8

        cx = cy = size / 2
        radius = (size - 2 * margin) / 2

        bx0, by0, bx1, by1 = cx - radius, cy - radius, cx + radius, cy + radius

        c.delete("all")

        # dim full-circle track (359.9 deg: Tkinter's create_arc has a
        # rendering bug at exactly 360)
        c.create_arc(
            bx0, by0, bx1, by1,
            start=0, extent=359.9,
            style="arc", outline=THEME["border"], width=stroke,
        )

        # the single orbiting colored segment
        self._orbit = c.create_arc(
            bx0, by0, bx1, by1,
            start=90, extent=-self.ARC_LENGTH_DEG,
            style="arc", outline=self._color_for_current(), width=stroke,
        )

        # big temperature number in the middle
        self._temp_item = c.create_text(
            cx, cy - size * 0.05,
            text=f"{self._current_temp:.1f}\u00b0C",
            fill=THEME["text"],
            font=("Arial", max(18, int(size * 0.14)), "bold"),
        )

        # thermometer icon + sensor name beneath the temperature
        icon_font_size = max(11, int(size * 0.06))
        label_font_size = max(11, int(size * 0.06))

        c.create_text(
            cx - int(size * 0.06), cy + size * 0.14,
            text="\U0001f321\ufe0f",
            font=("Segoe UI Emoji", icon_font_size),
        )

        c.create_text(
            cx + int(size * 0.02), cy + size * 0.14,
            text=self.sensor_name,
            fill=THEME["text_dim"],
            font=("Arial", label_font_size, "bold"),
            anchor="w",
        )

    # -------- orbit animation --------

    def _start_rotation(self):

        if self._rotation_running:
            return

        self._rotation_running = True
        self._tick_rotation()

    def _stop_rotation(self):

        self._rotation_running = False

        if self._rotation_job is not None:
            try:
                self.after_cancel(self._rotation_job)
            except Exception:
                pass
            self._rotation_job = None

    def _tick_rotation(self):

        if not self._rotation_running:
            return

        if not self.winfo_exists():
            self._rotation_running = False
            return

        # a gauge in a tab that is not on screen does not need to animate
        if tab_is_hidden(self):
            self._rotation_job = self.after(300, self._tick_rotation)
            return

        self._rotation_angle_deg = (
            self._rotation_angle_deg + self.ROTATE_STEP_DEG
        ) % 360

        try:
            # arc's "head" position driven by the rotation angle
            self._canvas.itemconfig(self._orbit, start=90 - self._rotation_angle_deg)
        except tk.TclError:
            self._rotation_running = False
            return

        self._rotation_job = self.after(self.ROTATION_MS, self._tick_rotation)


class HudReadout(tk.Canvas):
    """
    Compact horizontal "instrument strip" — an angled ID chip, a big
    number, and a segmented fuel-gauge style bar all in one slim row.
    Deliberately NOT another circular gauge: it exists so a model's
    accuracy/confidence can be shown in ~90px of height instead of a
    tall square card, leaving far more room for whatever sits below
    it (like a results table). Purely a display widget.
    """

    SEGMENTS = 24

    def __init__(self, parent, width=560, height=92, icon="", name="", accent=THEME["accent"], **kwargs):

        super().__init__(
            parent, width=width, height=height,
            bg=parent["bg"], highlightthickness=0, **kwargs
        )

        self.w = width
        self.h = height
        self.icon = icon
        self.name = name
        self.accent = accent
        self._current_percent = 0

        self._render(0, "")

    def set_value(self, percent, sub_text=""):

        percent = max(0, min(100, percent))

        animate_value(
            self, self._current_percent, percent,
            lambda v: self._render(v, sub_text)
        )

        self._current_percent = percent

    def _render(self, percent, sub_text=""):

        percent = max(0, min(100, percent))

        self.delete("all")

        w, h = self.w, self.h
        color = self.accent

        # angled ID chip on the left (a parallelogram, not a circle)
        chip_w = 74

        self.create_polygon(
            14, 8, chip_w, 8, chip_w - 14, h - 8, 0, h - 8,
            fill=THEME["bg_card_alt"], outline=color, width=2
        )

        self.create_text(
            chip_w / 2 - 3, h / 2,
            text=self.icon, font=("Arial", 22)
        )

        # big percentage readout
        self.create_text(
            chip_w + 20, h * 0.32,
            text=f"{percent:.0f}%", anchor="w",
            fill=THEME["text"], font=("Consolas", 26, "bold")
        )

        self.create_text(
            chip_w + 20, h * 0.72,
            text=self.name, anchor="w",
            fill=THEME["text_dim"], font=("Arial", 9, "bold")
        )

        # segmented horizontal meter (fuel-gauge style, not a ring)
        meter_x = chip_w + 150
        meter_w = w - meter_x - 14
        seg_gap = 3
        seg_w = (meter_w - (self.SEGMENTS - 1) * seg_gap) / self.SEGMENTS
        filled_count = round(self.SEGMENTS * (percent / 100.0))

        for i in range(self.SEGMENTS):

            x1 = meter_x + i * (seg_w + seg_gap)
            x2 = x1 + seg_w

            fill = color if i < filled_count else THEME["border"]

            self.create_rectangle(
                x1, h * 0.34, x2, h * 0.34 + 12,
                fill=fill, outline=""
            )

        if sub_text:

            self.create_text(
                meter_x, h * 0.72,
                text=sub_text, anchor="w",
                fill=THEME["text_dim"], font=("Consolas", 9)
            )


class BarMeter(tk.Canvas):
    """
    Horizontal animated bar used to visualise a class
    probability / vote share, styled like an EQ / dashboard
    meter rather than a plain progress bar.
    """

    def __init__(self, parent, width=280, height=20, color=THEME["accent"], **kwargs):

        super().__init__(
            parent,
            width=width,
            height=height,
            bg=parent["bg"],
            highlightthickness=0,
            **kwargs
        )

        self.w = width
        self.h = height
        self.color = color
        self._current_percent = 0

        self.create_rectangle(
            0, 0, width, height,
            fill=THEME["bg_card_alt"],
            outline=""
        )

        self.fill_rect = self.create_rectangle(
            0, 0, 0, height,
            fill=color,
            outline=""
        )

        self.text_id = self.create_text(
            width - 6, height / 2,
            text="0%",
            fill=THEME["text"],
            font=("Consolas", 9, "bold"),
            anchor="e"
        )

    def animate_to(self, target_percent, color=None):

        target_percent = max(0, min(100, target_percent))

        if color:
            self.color = color
            self.itemconfig(self.fill_rect, fill=color)

        def _apply(current_percent):

            width = self.w * (current_percent / 100.0)

            self.coords(self.fill_rect, 0, 0, width, self.h)
            self.itemconfig(self.text_id, text=f"{current_percent:.1f}%")
            self.tag_raise(self.text_id)

        animate_value(self, self._current_percent, target_percent, _apply)

        self._current_percent = target_percent


class BootBar(tk.Canvas):
    """Segmented 'boot sequence' progress bar for the loading screen."""

    def __init__(self, parent, segments=24, width=850, height=26, **kwargs):

        super().__init__(
            parent,
            width=width,
            height=height,
            bg=parent["bg"],
            highlightthickness=0,
            **kwargs
        )

        self.segments = segments
        self.w = width
        self.h = height
        self.filled = 0

        self.gap = 4
        self.seg_w = (width - (segments - 1) * self.gap) / segments

        self.rects = []

        for i in range(segments):

            x1 = i * (self.seg_w + self.gap)
            x2 = x1 + self.seg_w

            rect = self.create_rectangle(
                x1, 0, x2, height,
                fill=THEME["bg_card_alt"],
                outline=""
            )

            self.rects.append(rect)

        self._sweep_running = True
        self._sweep_frame = 0
        self._animate_sweep()

    def _animate_sweep(self):
        """
        A bright scanning highlight continuously sweeps left-to-right
        across the bar (KITT/radar style) while the boot sequence
        runs, layered on top of the actual fill so the loading
        screen never looks static even between progress updates.
        """

        if not self._sweep_running or not self.winfo_exists():
            return

        self.delete("sweep")

        self._sweep_frame += 1

        cycle = 40
        t = (self._sweep_frame % cycle) / cycle
        sweep_x = t * self.w

        self.create_rectangle(
            sweep_x - 22, 0, sweep_x + 22, self.h,
            fill=THEME["accent"], outline="", stipple="gray25", tags="sweep"
        )

        self.after(30, self._animate_sweep)

    def stop_sweep(self):

        self._sweep_running = False

    def set_progress(self, fraction):

        fraction = max(0.0, min(1.0, fraction))

        filled_count = int(round(fraction * self.segments))

        for i, rect in enumerate(self.rects):

            if i < filled_count:

                color = THEME["accent"] if i < self.segments - 1 else THEME["good"]
                self.itemconfig(rect, fill=color)

            else:

                self.itemconfig(rect, fill=THEME["bg_card_alt"])

        self.tag_raise("sweep")


class SensorMapPreview(tk.Canvas):
    """
    Small floating "route map" panel, styled after the map inset on
    modern EV dashboards — since this system tracks thermal sensors
    rather than GPS position, it shows a stylised route connecting
    T1 -> T2 -> T3 with numbered stop pins (1, 2, 3), instead of a
    literal map. Purely decorative; call update_status() with
    {"T1": color, ...} to recolor pins from whatever status the
    rest of the UI is already showing.
    """

    POSITIONS = {"T1": (0.14, 0.75), "T2": (0.5, 0.22), "T3": (0.86, 0.75)}
    ORDER = ["T1", "T2", "T3"]

    def __init__(self, parent, width=230, height=170, **kwargs):

        super().__init__(
            parent, width=width, height=height,
            bg=THEME["bg_card_alt"], highlightthickness=0, **kwargs
        )

        self.w = width
        self.h = height
        self.statuses = {"T1": THEME["accent"], "T2": THEME["accent"], "T3": THEME["accent"]}
        self._frame = 0
        self._running = True

        self._animate()

    def update_status(self, statuses):
        self.statuses.update(statuses)

    def stop(self):
        self._running = False

    def _animate(self):

        if not self._running or not self.winfo_exists():
            return

        self.delete("all")

        self._frame += 1

        # faint map-style grid backdrop
        step = 22

        for x in range(0, self.w, step):
            self.create_line(x, 0, x, self.h, fill=THEME["border"])

        for y in range(0, self.h, step):
            self.create_line(0, y, self.w, y, fill=THEME["border"])

        positions = {name: (rx * self.w, ry * self.h) for name, (rx, ry) in self.POSITIONS.items()}

        # smooth curved route line through all three stops, in order
        route_points = []

        for name in self.ORDER:
            route_points.extend(positions[name])

        self.create_line(
            *route_points, fill=THEME["accent_dim"], width=2,
            smooth=True, splinesteps=14
        )

        pulse = (math.sin(self._frame / 12.0) + 1) / 2

        for i, name in enumerate(self.ORDER, start=1):

            x, y = positions[name]

            color = self.statuses.get(name, THEME["accent"])
            r = 9 + pulse * 2

            # outer pulse ring
            self.create_oval(x - r - 5, y - r - 5, x + r + 5, y + r + 5, outline=color, width=1)

            # numbered stop pin
            self.create_oval(x - r, y - r, x + r, y + r, fill=color, outline="#ffffff", width=1.5)
            self.create_text(x, y, text=str(i), fill="#031018", font=("Arial", 9, "bold"))

            # sensor name caption below the pin
            self.create_text(
                x, y + r + 10, text=name, fill=THEME["text_dim"], font=("Consolas", 8, "bold")
            )

        self.after(110, self._animate)


class PowerFlowDiagram(tk.Canvas):
    """
    Animated 'hybrid power-flow' style diagram, modelled on the
    battery <-> motor energy screens in EV/hybrid infotainment
    clusters: glowing nodes connected by curved lines, with small
    particles continuously travelling along the active paths to
    show data moving from a source, through a model, to an
    output/status node.

    This is a pure visualisation layer. It is driven by
    already-computed numbers (accuracy / confidence / status) —
    it never computes or alters a prediction itself.
    """

    def __init__(self, parent, width=760, height=230, bg=None, compact=False, **kwargs):

        bg = bg or parent["bg"]

        super().__init__(
            parent,
            width=width,
            height=height,
            bg=bg,
            highlightthickness=0,
            **kwargs
        )

        self.w = width
        self.h = height
        self.compact = compact

        self.nodes = []   # list of dicts: x_ratio, y_ratio, label, icon, color, sublabel, r
        self.edges = []   # list of dicts: a (node idx), b (node idx), color, flow(0..1), bow

        self.particles = []

        self._running = False
        self._tick_job = None
        self._frame = 0

    # --------------------------------------------------------
    # CONFIGURATION
    # --------------------------------------------------------

    def set_diagram(self, nodes, edges):

        self.nodes = nodes
        self.edges = edges
        self.particles = []

        self._render_static()

    def update_edge(self, index, **fields):

        if 0 <= index < len(self.edges):

            self.edges[index].update(fields)

    def update_node(self, index, **fields):

        if 0 <= index < len(self.nodes):

            self.nodes[index].update(fields)

    # --------------------------------------------------------
    # GEOMETRY
    # --------------------------------------------------------

    def _node_pos(self, node):

        return node["x_ratio"] * self.w, node["y_ratio"] * self.h

    def _edge_point(self, edge, t):

        a = self.nodes[edge["a"]]
        b = self.nodes[edge["b"]]

        x1, y1 = self._node_pos(a)
        x2, y2 = self._node_pos(b)

        mx, my = (x1 + x2) / 2, (y1 + y2) / 2

        bow = edge.get("bow", 0)

        cx, cy = mx, my + bow

        x = (1 - t) ** 2 * x1 + 2 * (1 - t) * t * cx + t ** 2 * x2
        y = (1 - t) ** 2 * y1 + 2 * (1 - t) * t * cy + t ** 2 * y2

        return x, y

    # --------------------------------------------------------
    # DRAWING
    # --------------------------------------------------------

    def _render_static(self):

        self.delete("path")
        self.delete("node")
        self.delete("gridbg")

        # ---- futuristic background grid + scan ring ----

        self._draw_grid()

        # ---- edges (curved power lines) ----

        for edge in self.edges:

            points = []

            steps = 28

            for i in range(steps + 1):

                t = i / steps

                points.extend(self._edge_point(edge, t))

            flow = edge.get("flow", 0)

            color = edge.get("color", THEME["border"])

            base_color = color if flow > 0 else THEME["border"]

            # soft outer glow line (wider, dim) beneath the main line
            if flow > 0:

                self.create_line(
                    *points,
                    fill=base_color,
                    width=10,
                    smooth=True,
                    splinesteps=28,
                    capstyle="round",
                    stipple="gray25",
                    tags="path"
                )

            self.create_line(
                *points,
                fill=base_color,
                width=3 if flow > 0 else 1,
                smooth=True,
                splinesteps=28,
                capstyle="round",
                tags="path"
            )

        # ---- nodes (glowing hexagonal-ring circles) ----

        for node in self.nodes:

            x, y = self._node_pos(node)

            r = node.get("r", 32)

            color = node.get("color", THEME["accent"])

            # outer rotating hex ring (futuristic HUD look) — kept tight
            # to the node itself so neighbouring nodes never touch rings
            self._draw_hex_ring(x, y, r + 9, color)

            self.create_oval(
                x - r - 5, y - r - 5, x + r + 5, y + r + 5,
                outline=color,
                width=1,
                tags="node"
            )

            # tinted glass disc (node color mixed into the card color)
            # instead of a flat dark fill — this is what makes the
            # RF / XGB icons actually readable against the dark theme
            tint_rgb = _shade(_hex_to_rgb(color), -70)
            tint_hex = "#%02x%02x%02x" % tint_rgb

            self.create_oval(
                x - r, y - r, x + r, y + r,
                fill=tint_hex,
                outline=color,
                width=2,
                tags="node"
            )

            # bright icon backing chip so the emoji always has contrast
            self.create_oval(
                x - r * 0.62, y - r * 0.62, x + r * 0.62, y + r * 0.62,
                fill="#f4faff",
                outline="",
                tags="node"
            )

            self.create_text(
                x, y - 1,
                text=node.get("icon", ""),
                font=("Arial", int(r * 0.62)),
                tags="node"
            )

            label_font_size = 9 if self.compact else 11
            label_offset = r + 13 if self.compact else r + 18

            self.create_text(
                x, y + label_offset,
                text=node.get("label", ""),
                fill=THEME["text"],
                font=("Arial", label_font_size, "bold"),
                tags="node"
            )

            if node.get("sublabel"):

                sub_text = str(node["sublabel"])

                sub_font_size = 10 if self.compact else 13
                sub_offset = r + 28 if self.compact else r + 42
                pad_x, pad_y = (8, 4) if self.compact else (12, 6)

                text_id = self.create_text(
                    x, y + sub_offset,
                    text=sub_text,
                    fill="#031018",
                    font=("Consolas", sub_font_size, "bold"),
                    tags="node"
                )

                bbox = self.bbox(text_id)

                if bbox:

                    badge_id = draw_rounded_rect(
                        self,
                        bbox[0] - pad_x, bbox[1] - pad_y,
                        bbox[2] + pad_x, bbox[3] + pad_y,
                        8 if self.compact else 10,
                        fill=color,
                        outline="",
                        tags="node"
                    )

                    self.tag_lower(badge_id, text_id)

        self.tag_raise("node")

    def _draw_grid(self):
        """Faint futuristic HUD grid across the canvas backdrop."""

        step = 34

        for gx in range(0, self.w, step):

            self.create_line(
                gx, 0, gx, self.h,
                fill=THEME["border"],
                width=1,
                tags="gridbg"
            )

        for gy in range(0, self.h, step):

            self.create_line(
                0, gy, self.w, gy,
                fill=THEME["border"],
                width=1,
                tags="gridbg"
            )

        self.tag_lower("gridbg")

    def _draw_hex_ring(self, cx, cy, r, color):
        """A subtle breathing circular ring around a node — kept as a
        plain circle rather than a hexagon for a cleaner, more modern
        look (still called _draw_hex_ring for compatibility with
        existing call sites)."""

        breathe = math.sin(self._frame / 14.0) * 3  # gentle +/-3px pulse

        r = r + breathe

        self.create_oval(
            cx - r, cy - r, cx + r, cy + r,
            outline=color,
            width=1,
            tags="node"
        )

    # --------------------------------------------------------
    # ANIMATION LOOP
    # --------------------------------------------------------

    def start(self):

        if self._running:
            return

        self._running = True

        self._animate()

    def stop(self):

        self._running = False

        if self._tick_job is not None:

            try:
                self.after_cancel(self._tick_job)
            except Exception:
                pass

            self._tick_job = None

    def _animate(self):

        if not self._running or not self.winfo_exists():
            return

        # a diagram in a tab that is not on screen does not need to animate
        if tab_is_hidden(self):
            self._tick_job = self.after(300, self._animate)
            return

        self._frame += 1

        self.delete("particle")

        # (the "breathing ring" full re-render of every node, edge and grid
        # line every 10th frame was removed - it was the single most
        # expensive thing this widget did, for a barely visible effect)

        for idx, edge in enumerate(self.edges):

            flow = edge.get("flow", 0)

            if flow <= 0:
                continue

            spawn_every = max(3, int(16 - flow * 11))

            if self._frame % spawn_every == 0:

                self.particles.append({
                    "edge": idx,
                    "t": 0.0,
                    "speed": 0.018 + flow * 0.03
                })

        alive = []

        for particle in self.particles:

            particle["t"] += particle["speed"]

            if particle["t"] < 1.0:

                edge = self.edges[particle["edge"]]

                x, y = self._edge_point(edge, particle["t"])

                color = edge.get("color", THEME["accent"])

                # comet-style trail
                trail_t = max(0.0, particle["t"] - 0.04)
                tx, ty = self._edge_point(edge, trail_t)

                self.create_line(
                    tx, ty, x, y,
                    fill=color,
                    width=3,
                    capstyle="round",
                    tags="particle"
                )

                self.create_oval(
                    x - 6, y - 6, x + 6, y + 6,
                    fill=color,
                    outline="",
                    tags="particle"
                )

                self.create_oval(
                    x - 2, y - 2, x + 2, y + 2,
                    fill="#ffffff",
                    outline="",
                    tags="particle"
                )

                alive.append(particle)

        self.particles = alive

        self.tag_raise("node")

        self._tick_job = self.after(60, self._animate)


# ============================================================
# SCROLLABLE REGION HELPER
#
# Pure layout utility: wraps content in a mouse-wheel scrollable
# canvas so nothing (like the individual per-reading fault-level
# table) can ever get squeezed off-screen by taller content above
# it, regardless of the window's height. Does not touch any data
# or model logic — purely a container for other widgets.
# ============================================================

def make_scrollable_region(parent, bg, height=None):
    """
    Returns (outer_frame, inner_content_frame).

    Pack/grid ordinary widgets into inner_content_frame. If
    `height` is given, the outer frame is capped to that pixel
    height (useful for a compact scrollable 'hero' strip above a
    table that should keep most of the remaining space). If
    `height` is None, the outer frame expands to fill whatever
    space its parent gives it.
    """

    outer = tk.Frame(parent, bg=bg)

    if height is not None:

        outer.configure(height=height)
        outer.pack_propagate(False)

    canvas = tk.Canvas(outer, bg=bg, highlightthickness=0, bd=0)
    vscroll = ttk.Scrollbar(outer, orient="vertical", command=canvas.yview)

    inner = tk.Frame(canvas, bg=bg)

    inner_window = canvas.create_window((0, 0), window=inner, anchor="nw")

    def _on_inner_configure(event):

        canvas.configure(scrollregion=canvas.bbox("all"))

    inner.bind("<Configure>", _on_inner_configure)

    def _on_canvas_configure(event):

        canvas.itemconfig(inner_window, width=event.width)

    canvas.bind("<Configure>", _on_canvas_configure)

    canvas.configure(yscrollcommand=vscroll.set)

    def _on_mousewheel(event):

        canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

    def _bind_wheel(event):

        canvas.bind_all("<MouseWheel>", _on_mousewheel)

    def _unbind_wheel(event):

        canvas.unbind_all("<MouseWheel>")

    canvas.bind("<Enter>", _bind_wheel)
    canvas.bind("<Leave>", _unbind_wheel)

    canvas.pack(side="left", fill="both", expand=True)
    vscroll.pack(side="right", fill="y")

    return outer, inner


# ============================================================
# EXPLAINABILITY LAYER
#
# Purely descriptive / additive. This does not change what the
# trained models predict — it inspects the SAME trained model
# objects (rf_model, xgb_model) that train_sensor() already
# produced, plus the training data's own temperature ranges per
# class, to build a human-readable "decision path" and a simple
# rule-based baseline used only as a comparison reference point.
# ============================================================

def build_class_temperature_ranges(model_data):
    """
    Data-driven range per status class, taken straight from the
    real training rows used in train_sensor() (X_train / y_train).
    Used only to narrate roughly what temperature band the model
    associates with a class, and to build the simple threshold
    baseline below. Never used to alter what RF/XGB actually
    predict.
    """

    sensor = model_data["sensor"]
    X_train = model_data.get("X_train")
    y_train = model_data.get("y_train")
    encoder = model_data["encoder"]

    ranges = {}

    if X_train is None or y_train is None:
        return ranges

    temps = X_train[sensor].reset_index(drop=True)
    labels = pd.Series(y_train).reset_index(drop=True)

    for class_index, class_name in enumerate(encoder.classes_):

        subset = temps[labels == class_index]

        if len(subset) == 0:
            continue

        ranges[class_name] = {
            "min": float(subset.min()),
            "max": float(subset.max()),
            "mean": float(subset.mean()),
            "count": int(len(subset)),
        }

    return ranges


def build_threshold_baseline(model_data):
    """
    A simple, traditional "if temperature > X then status" rule
    table, built only from the midpoints between each class's
    mean training temperature (sorted). This is the classic
    fixed-threshold approach the dashboard compares itself
    against — it never touches or informs RF/XGB.
    """

    ranges = build_class_temperature_ranges(model_data)

    if not ranges:
        return []

    ordered = sorted(ranges.items(), key=lambda item: item[1]["mean"])

    rules = []

    for i, (class_name, stats) in enumerate(ordered):

        if i == 0:
            lower = None
        else:
            prev_mean = ordered[i - 1][1]["mean"]
            lower = (prev_mean + stats["mean"]) / 2

        if i == len(ordered) - 1:
            upper = None
        else:
            next_mean = ordered[i + 1][1]["mean"]
            upper = (stats["mean"] + next_mean) / 2

        rules.append({"status": class_name, "lower": lower, "upper": upper})

    return rules


def apply_threshold_baseline(temperature, rules):
    """Classifies one temperature using the fixed if/else rule table."""

    for rule in rules:

        lower_ok = (rule["lower"] is None) or (temperature >= rule["lower"])
        upper_ok = (rule["upper"] is None) or (temperature < rule["upper"])

        if lower_ok and upper_ok:
            return rule["status"]

    return rules[-1]["status"] if rules else "--"


def score_threshold_baseline(temperatures, statuses, rules):
    """
    Accuracy of the simple fixed-threshold rule table against the
    SAME evaluation temperatures used to score RF/XGB, so the
    dashboard can show, side by side, how much the learned models
    are actually buying you over a traditional if-condition rule.
    """

    if not rules or len(temperatures) == 0:
        return 0.0, []

    predictions = [apply_threshold_baseline(t, rules) for t in temperatures]

    correct = sum(
        1 for pred, actual in zip(predictions, statuses)
        if str(pred).strip().lower() == str(actual).strip().lower()
    )

    accuracy = (correct / len(temperatures)) * 100

    return accuracy, predictions


def describe_decision_path(sensor, temperature, model_data, rf_status, rf_confidence,
                            xgb_status, xgb_confidence):
    """
    Builds a short, ordered list of plain-English "reasoning
    steps" describing how the two already-trained models arrived
    at their answer for one temperature reading. Every number
    used here (ranges, tree counts, confidence) is read straight
    off the real trained model / real training data — nothing is
    invented or re-decided here.
    """

    ranges = build_class_temperature_ranges(model_data)

    steps = []

    steps.append(
        f"Reading received: {sensor} = {temperature:.2f}\u00b0C."
    )

    # nearest class range, purely descriptive
    nearest_class = None
    nearest_distance = None

    for class_name, stats in ranges.items():

        if stats["min"] <= temperature <= stats["max"]:
            distance = 0
        else:
            distance = min(abs(temperature - stats["min"]), abs(temperature - stats["max"]))

        if nearest_distance is None or distance < nearest_distance:
            nearest_distance = distance
            nearest_class = class_name

    if nearest_class is not None:

        stats = ranges[nearest_class]

        steps.append(
            f"In training data, readings near {temperature:.1f}\u00b0C were most often "
            f"labelled '{nearest_class}' (seen between {stats['min']:.1f}\u00b0C and "
            f"{stats['max']:.1f}\u00b0C, avg {stats['mean']:.1f}\u00b0C across "
            f"{stats['count']} rows)."
        )

    n_trees = len(model_data["rf_model"].estimators_)

    steps.append(
        f"Random Forest sent {temperature:.2f}\u00b0C through all {n_trees} independent "
        f"decision trees; each tree cast one vote and the majority vote came out to "
        f"'{rf_status}' at {rf_confidence:.1f}% agreement across the forest."
    )

    n_boost = model_data["xgb_model"].n_estimators

    steps.append(
        f"XGBoost passed the same reading through {n_boost} sequential boosting "
        f"rounds, where each round corrects the errors of the one before it, "
        f"converging on '{xgb_status}' with {xgb_confidence:.1f}% predicted "
        f"probability."
    )

    if rf_status == xgb_status:

        steps.append(
            f"Both models agree on '{rf_status}', which is the strongest possible "
            f"signal that this reading fits the training data cleanly."
        )

    else:

        steps.append(
            f"The two models disagree ('{rf_status}' vs '{xgb_status}') — a sign this "
            f"reading sits near a boundary between classes in the training data, "
            f"which a single fixed if-condition threshold could not flag."
        )

    reasons, actions = get_status_reasons_and_actions(rf_status, temperature)

    if reasons:
        steps.append("Why this fault level: " + " ".join(reasons))

    if actions:
        steps.append("Recommended action: " + " ".join(actions))

    return steps


def speed_reason(faster_model, short=False):
    """
    One-line plain-English reason a model came out faster on a
    given reading/batch — shared by F.R.I.D.A.Y.'s chat answers and
    the Live Monitor tab, so both explain speed the same way.
    """

    if faster_model == "Random Forest":

        if short:
            return "RF's trees vote independently \u2014 faster to combine than XGBoost's sequential passes."

        return (
            "Random Forest's trees can each be evaluated independently and simply "
            "voted together, and that plain averaging step outpaced XGBoost's "
            "sequential, tree-by-tree boosting pass on this reading."
        )

    if short:
        return "XGBoost's shallow trees + vectorized scoring beat RF's full ensemble average."

    return (
        "XGBoost's trees are trained sequentially to stay shallow and small, and "
        "its prediction path is a tightly optimized, vectorized routine \u2014 often "
        "quicker than averaging across Random Forest's full ensemble on a single "
        "reading."
    )


def get_status_reasons_and_actions(status_text, temperature):
    """
    Plain-English reasons + recommended actions for a fault level —
    the WHY and the WHAT-TO-DO, in the same spirit as a rule-based
    diagnostics readout. Severity is read from the same
    status_color() classification (good / warn / bad) the rest of
    the dashboard already uses, so it always stays consistent with
    whatever color a reading shows elsewhere. Nothing here changes
    a model's prediction — it only narrates the tier that was
    already predicted.
    """

    color = status_color(status_text)

    reasons = []
    actions = []

    if color == THEME["bad"]:

        reasons.append(
            f"{temperature:.1f}\u00b0C falls in the range the training data labelled "
            f"as a serious fault ('{status_text}')."
        )

        reasons.append(
            "Readings this high risk accelerated cell degradation, or thermal "
            "runaway if the temperature keeps climbing."
        )

        actions.append("Reduce charge/discharge load on this sensor's cell group immediately.")
        actions.append("Flag the pack for a technician inspection before further cycles.")
        actions.append("Increase cooling or airflow to the affected zone if available.")

    elif color == THEME["warn"]:

        reasons.append(
            f"{temperature:.1f}\u00b0C sits in a caution band ('{status_text}') \u2014 "
            f"above normal but below an outright fault level."
        )

        reasons.append(
            "This is often an early sign of rising load, weaker cooling, or a "
            "cell starting to drift out of balance with its neighbours."
        )

        actions.append("Keep monitoring this sensor closely over the next few cycles.")
        actions.append("Check cooling airflow and load balance across the pack.")

    else:

        reasons.append(
            f"{temperature:.1f}\u00b0C is within the range the training data "
            f"labelled healthy ('{status_text}')."
        )

        actions.append("No action needed \u2014 continue routine monitoring.")

    return reasons, actions


# ============================================================
# VOICE ENGINE  (spoken F.R.I.D.A.Y. replies, neural female voice)
# ============================================================

class VoiceEngine:

    def __init__(self):

        self.mode = None  # "edge", "pyttsx3", or None

        self._pyttsx3_engine = None
        self._lock = threading.Lock()
        self._female_voice_id = None

        if EDGE_TTS_AVAILABLE:

            try:
                pygame.mixer.init()
                self.mode = "edge"
            except Exception:
                self.mode = None

        if self.mode is None and PYTTSX3_AVAILABLE:

            try:

                self._pyttsx3_engine = pyttsx3.init()
                self._pyttsx3_engine.setProperty("rate", 178)
                self._pick_female_voice()
                self.mode = "pyttsx3"

            except Exception:

                self.mode = None

    @property
    def enabled(self):

        return self.mode is not None

    @property
    def voice_label(self):

        if self.mode == "edge":
            return "neural female voice"

        if self.mode == "pyttsx3":
            return "female voice (offline)"

        return "voice unavailable"

    def _pick_female_voice(self):

        try:
            voices = self._pyttsx3_engine.getProperty("voices")
        except Exception:
            return

        female_keywords = ("zira", "female", "hazel", "susan", "samantha", "victoria", "eva", "aria", "sonia")

        for voice in voices:

            haystack = f"{getattr(voice, 'name', '')} {getattr(voice, 'id', '')}".lower()

            if any(keyword in haystack for keyword in female_keywords):

                self._female_voice_id = voice.id
                break

        if self._female_voice_id is None and len(voices) > 1:

            self._female_voice_id = voices[1].id

        if self._female_voice_id:

            try:
                self._pyttsx3_engine.setProperty("voice", self._female_voice_id)
            except Exception:
                pass

    # ---- cancellation ----
    # Every speak() call runs in its own thread and queues on _lock.
    # Previously stop() only cut the clip currently playing, so the
    # NEXT queued sentence started right away and the voice "kept
    # talking". Now each request remembers the generation number it
    # was created in; stop() bumps the generation, so every queued or
    # in-flight request sees it is stale and drops itself.

    _instances = []   # all engines, so a global 'S' key can silence everything

    def _register(self):

        if not hasattr(self, "_generation"):
            self._generation = 0

        if self not in VoiceEngine._instances:
            VoiceEngine._instances.append(self)

    @classmethod
    def stop_all(cls):
        """Silence every voice engine in the app (F.R.I.D.A.Y. windows
        and the MAPS navigator) and discard anything still queued."""

        for engine in list(cls._instances):
            try:
                engine.stop()
            except Exception:
                pass

    def speak(self, text):

        self._register()

        if self.mode is None or not text:
            return

        gen = self._generation

        def _run():

            with self._lock:

                # cancelled while waiting in the queue
                if gen != self._generation:
                    return

                if self.mode == "edge":
                    self._speak_edge(text, gen)
                elif self.mode == "pyttsx3":
                    self._speak_pyttsx3(text, gen)

        threading.Thread(target=_run, daemon=True).start()

    def _speak_edge(self, text, gen=None):

        if gen is None:
            gen = getattr(self, "_generation", 0)

        path = None

        try:

            fd, path = tempfile.mkstemp(suffix=".mp3")
            os.close(fd)

            async def generate():
                communicate = edge_tts.Communicate(text, FRIDAY_VOICE)
                await communicate.save(path)

            asyncio.run(generate())

            # cancelled while the audio was being generated
            if gen != self._generation:
                return

            pygame.mixer.music.load(path)
            pygame.mixer.music.play()

            while pygame.mixer.music.get_busy():

                if gen != self._generation:
                    pygame.mixer.music.stop()
                    break

                time.sleep(0.05)

            try:
                pygame.mixer.music.unload()
            except Exception:
                pass

        except Exception:

            if gen != self._generation:
                return

            if PYTTSX3_AVAILABLE:

                if self._pyttsx3_engine is None:

                    try:
                        self._pyttsx3_engine = pyttsx3.init()
                        self._pyttsx3_engine.setProperty("rate", 178)
                        self._pick_female_voice()
                    except Exception:
                        return

                self._speak_pyttsx3(text, gen)

        finally:

            if path:
                try:
                    os.remove(path)
                except OSError:
                    pass

    def _speak_pyttsx3(self, text, gen=None):

        if gen is not None and gen != getattr(self, "_generation", 0):
            return

        try:
            self._pyttsx3_engine.say(text)
            self._pyttsx3_engine.runAndWait()
        except Exception:
            pass

    def stop(self):

        self._register()

        # invalidate everything queued or in flight
        self._generation += 1

        if self.mode == "edge":

            try:
                pygame.mixer.music.stop()
            except Exception:
                pass

        elif self.mode == "pyttsx3" and self._pyttsx3_engine is not None:

            try:
                self._pyttsx3_engine.stop()
            except Exception:
                pass


# ============================================================
# VOICE LISTENER  (speak a question instead of typing it)
# ============================================================

class VoiceListener:

    SILENCE_CHUNKS_TO_STOP = 2
    MAX_CHUNKS = 10

    def __init__(self, root):

        self.root = root
        self.available = SPEECH_RECOGNITION_AVAILABLE
        self._stop_requested = False

    def stop_listening(self):

        self._stop_requested = True

    def listen_once(self, on_result, on_status=None, on_partial=None):

        if not self.available:

            on_result(None, "Voice input needs the SpeechRecognition and PyAudio packages installed.")
            return

        self._stop_requested = False

        def _run():

            recognizer = sr.Recognizer()
            collected_words = []
            silent_chunks = 0

            try:

                with sr.Microphone() as source:

                    if on_status:
                        self.root.after(0, lambda: on_status("Listening..."))

                    recognizer.adjust_for_ambient_noise(source, duration=0.4)

                    for chunk_index in range(self.MAX_CHUNKS):

                        if self._stop_requested:
                            break

                        if on_status:
                            self.root.after(0, lambda: on_status("Listening..."))

                        try:

                            audio = recognizer.listen(source, timeout=4, phrase_time_limit=3)

                        except Exception:

                            silent_chunks += 1

                            if silent_chunks >= self.SILENCE_CHUNKS_TO_STOP and collected_words:
                                break

                            continue

                        if on_status:
                            self.root.after(0, lambda: on_status("Recognizing..."))

                        try:

                            chunk_text = recognizer.recognize_google(audio)

                        except Exception:

                            chunk_text = ""

                        if chunk_text:

                            silent_chunks = 0
                            collected_words.append(chunk_text)

                            running_text = " ".join(collected_words)

                            if on_partial:
                                self.root.after(0, lambda t=running_text: on_partial(t))

                        else:

                            silent_chunks += 1

                            if silent_chunks >= self.SILENCE_CHUNKS_TO_STOP and collected_words:
                                break

                final_text = " ".join(collected_words).strip()

                if final_text:

                    self.root.after(0, lambda: on_result(final_text, None))

                else:

                    self.root.after(0, lambda: on_result(None, "I didn't catch any speech."))

            except Exception as error:

                message = str(error)

                self.root.after(0, lambda: on_result(None, message))

        threading.Thread(target=_run, daemon=True).start()


# ============================================================
# F.R.I.D.A.Y. RESULTS ASSISTANT
# ============================================================

SUGGESTED_QUESTIONS = [
    # ---- live-data questions (top of the list = most visible) ----
    "What's happening live right now?",
    "What's the current battery state?",
    "How's the SoH and SoC doing?",
    "Which sensor is hottest right now?",
    "In the first 5 rows, which had the highest temperature?",
    "Show me the last 3 live predictions",
    "Any warnings or critical readings live?",
    # ---- static-analysis questions ----
    "Which model was faster for T1?",
    "Why was XGBoost faster overall?",
    "Compare accuracy across all sensors",
    "Explain the decision path for T3",
]


class ResultsBot:

    def __init__(self, results, live_results_getter=None, monitor_reader=None):

        self.results = results

        # single-latest-value getter (already used by existing live
        # questions in this class)
        self.live_results_getter = live_results_getter

        # NEW: reader for the whole PRISM Monitor Excel sheet, so
        # questions about history ("in the first 5 rows...", "last 3
        # predictions...", "any warnings live...") can scan actual
        # rows rather than just the latest snapshot. Returns a list of
        # dicts keyed by column name, or an empty list when there's
        # no live data or Excel isn't reachable.
        self.monitor_reader = monitor_reader

    def _get_sensor(self, question):

        question_upper = question.upper()

        for sensor in SENSORS:

            if sensor in question_upper:

                return sensor

        return None

    # ------------------------------------------------------------
    # LIVE QUESTION ROUTING
    #
    # A question is "live" if either its wording implies present
    # tense / recency, or it explicitly names one of the live-only
    # concepts (SoC / SoH / battery state / voltage / current /
    # PRISM Monitor). Kept as a single classifier so live vs static
    # is decided in one obvious place.
    # ------------------------------------------------------------

    LIVE_TENSE_KEYWORDS = (
        "now", "right now", "currently", "current",
        "live", "streaming", "just", "latest",
        "past", "last", "first", "recent", "so far", "today",
    )

    LIVE_TOPIC_KEYWORDS = (
        "soc", "state of charge",
        "soh", "state of health",
        "battery state", "battery health",
        "voltage", "current draw",
        "hottest", "coolest",
        "prism monitor", "monitor sheet", "excel",
        "warnings live", "critical live", "faults live",
        "average temp", "avg temp",
    )

    def _looks_like_live_question(self, question_lower):

        for keyword in self.LIVE_TOPIC_KEYWORDS:
            if keyword in question_lower:
                return True

        # tense-based heuristic — only trigger LIVE mode if a
        # recency word AND some data-sounding word appear together,
        # so "which model was faster" doesn't accidentally get
        # routed live just because "last" happens to be in it.
        recency_hit = any(word in question_lower for word in self.LIVE_TENSE_KEYWORDS)

        data_hint = any(
            word in question_lower
            for word in ("row", "reading", "predict", "temperature", "temp",
                          "sensor", "t1", "t2", "t3", "critical", "warning",
                          "normal", "fault", "highest", "lowest", "max", "min",
                          "average", "avg", "count", "how many")
        )

        return recency_hit and data_hint

    def _fetch_live_rows(self):
        """Cached-per-call snapshot of the PRISM Monitor sheet rows."""

        if self.monitor_reader is None:
            return []

        try:
            return list(self.monitor_reader() or [])
        except Exception as error:
            print(f"[F.R.I.D.A.Y.] monitor_reader failed: {error}")
            return []

    # ------------------------------------------------------------
    # LIVE ANSWERS
    # ------------------------------------------------------------

    def _answer_live(self, question, question_lower, sensor):
        """Route a live question to a specific-purpose answerer,
        or fall back to a general 'here's what's happening' summary."""

        rows = self._fetch_live_rows()

        if not rows:

            return (
                "Live monitoring isn't producing rows yet. Open the ARDUINO "
                "tab (and start Data Streamer if you haven't) so live "
                "readings begin landing in the PRISM Monitor sheet \u2014 "
                "once they do, I can answer questions about them."
            )

        # --- historical slice: "first N rows" / "last N rows" ---
        slice_prefix = None
        slice_size = None

        import re

        first_match = re.search(r"first\s+(\d+)\s+row", question_lower)
        last_match  = re.search(r"last\s+(\d+)\s+row", question_lower)

        if first_match:
            slice_prefix = "first"
            slice_size = min(len(rows), int(first_match.group(1)))

        elif last_match:
            slice_prefix = "last"
            slice_size = min(len(rows), int(last_match.group(1)))

        elif "last 3" in question_lower or "last three" in question_lower:
            slice_prefix, slice_size = "last", min(3, len(rows))

        elif "last 5" in question_lower or "last five" in question_lower:
            slice_prefix, slice_size = "last", min(5, len(rows))

        elif "last 10" in question_lower or "last ten" in question_lower:
            slice_prefix, slice_size = "last", min(10, len(rows))

        if slice_prefix == "first":
            scope_rows = rows[:slice_size]
        elif slice_prefix == "last":
            scope_rows = rows[-slice_size:]
        else:
            scope_rows = rows

        # --- specific-intent answers ---

        # "how many rows"
        if "how many" in question_lower and ("row" in question_lower or "reading" in question_lower):

            counts = self._summarize_status_counts(rows)

            return (
                f"There are {len(rows)} rows in the PRISM Monitor sheet so far. "
                f"Overall status breakdown: {counts}."
            )

        # "any warnings / critical / faults live"
        if any(word in question_lower for word in ("warning", "critical", "fault", "danger")):

            flagged = [
                r for r in scope_rows
                if str(r.get("Overall Status", "")).upper() in ("WARNING", "CRITICAL", "FAULT")
            ]

            if not flagged:

                where = self._describe_slice(slice_prefix, slice_size, len(rows))

                return (
                    f"Good news \u2014 no warnings or critical readings {where}. All "
                    f"rows so far are classified NORMAL."
                )

            examples = flagged[:3]

            lines = []

            for r in examples:

                lines.append(
                    f"  \u2022 {r.get('Time', '?')} \u2014 Overall {r.get('Overall Status', '?')} "
                    f"(T1={r.get('T1', '?')}\u00b0C, T2={r.get('T2', '?')}\u00b0C, "
                    f"T3={r.get('T3', '?')}\u00b0C)"
                )

            more = "" if len(flagged) <= 3 else f"\n\n\u2026 and {len(flagged) - 3} more."

            where = self._describe_slice(slice_prefix, slice_size, len(rows))

            return (
                f"Yes \u2014 {len(flagged)} concerning rows {where}:\n\n"
                + "\n".join(lines) + more
            )

        # "highest / hottest temperature" (optionally scoped to first/last N)
        if any(word in question_lower for word in ("highest", "hottest", "max ")) and \
           any(word in question_lower for word in ("temp", "temperature", "reading")):

            best_row = None
            best_val = None
            best_sensor = None

            for r in scope_rows:

                for s in SENSORS:

                    val = r.get(s)

                    try:
                        v = float(val)
                    except (TypeError, ValueError):
                        continue

                    if best_val is None or v > best_val:
                        best_val = v
                        best_row = r
                        best_sensor = s

            if best_row is None:
                return "I couldn't find any numeric temperatures in those rows."

            where = self._describe_slice(slice_prefix, slice_size, len(rows))

            return (
                f"{where.capitalize()}, the highest reading was "
                f"{best_val:.2f}\u00b0C on {best_sensor} at "
                f"{best_row.get('Time', '?')} \u2014 classified "
                f"{best_row.get(best_sensor + ' Prediction', '?')}, "
                f"overall status {best_row.get('Overall Status', '?')}."
            )

        # "hottest sensor / region right now"
        if "hottest" in question_lower and any(w in question_lower for w in ("now", "current", "live")):

            last = rows[-1]

            return (
                f"Right now the hottest sensor is "
                f"{last.get('Hottest Sensor', '?')} at "
                f"{last.get('Max Temp', '?')}\u00b0C (as of {last.get('Time', '?')})."
            )

        # SoC / SoH / battery state right now
        if any(word in question_lower for word in ("soc", "soh", "battery state", "state of charge", "state of health")):

            last = rows[-1]

            voltage = last.get("Voltage (V)", "?")
            current = last.get("Current (A)", "?")
            soc = last.get("SoC (%)", "?")
            soh = last.get("SoH (%)", "?")
            state = last.get("Battery State", "?")

            if soc == "?" and soh == "?":

                return (
                    "I don't see SoC/SoH values in the live sheet yet \u2014 "
                    "make sure the Arduino Bridge is reading Voltage and Current "
                    "columns from Data Streamer so those calculations can run."
                )

            return (
                f"Battery status right now (as of {last.get('Time', '?')}):\n"
                f"  \u2022 Voltage: {voltage} V\n"
                f"  \u2022 Current: {current} A\n"
                f"  \u2022 SoC: {soc}%\n"
                f"  \u2022 SoH: {soh}%\n"
                f"  \u2022 Battery State: {state}\n"
                f"  \u2022 Overall pack status: {last.get('Overall Status', '?')}"
            )

        # "show me last N predictions"
        if slice_prefix == "last" and any(w in question_lower for w in ("show", "list", "predict")):

            lines = []

            for r in scope_rows:

                lines.append(
                    f"  \u2022 {r.get('Time', '?')}: T1 {r.get('T1 Prediction', '?')}, "
                    f"T2 {r.get('T2 Prediction', '?')}, "
                    f"T3 {r.get('T3 Prediction', '?')} \u2014 overall "
                    f"{r.get('Overall Status', '?')}"
                )

            return f"Last {len(scope_rows)} live predictions:\n\n" + "\n".join(lines)

        # general "what's happening live" fallback
        last = rows[-1]

        counts = self._summarize_status_counts(rows)

        return (
            f"Live monitoring is active \u2014 {len(rows)} rows written to the "
            f"PRISM Monitor sheet so far. Latest row ({last.get('Time', '?')}): "
            f"T1={last.get('T1', '?')}\u00b0C ({last.get('T1 Prediction', '?')}), "
            f"T2={last.get('T2', '?')}\u00b0C ({last.get('T2 Prediction', '?')}), "
            f"T3={last.get('T3', '?')}\u00b0C ({last.get('T3 Prediction', '?')}). "
            f"Avg {last.get('Avg Temp', '?')}\u00b0C, hottest sensor "
            f"{last.get('Hottest Sensor', '?')}, overall {last.get('Overall Status', '?')}. "
            f"Status breakdown across all rows: {counts}."
        )

    def _describe_slice(self, slice_prefix, slice_size, total):
        """Human phrasing for a range of rows."""

        if slice_prefix == "first":
            return f"in the first {slice_size} of {total} rows"

        if slice_prefix == "last":
            return f"in the last {slice_size} of {total} rows"

        return f"across all {total} rows"

    def _summarize_status_counts(self, rows):

        counts = {"NORMAL": 0, "WARNING": 0, "CRITICAL": 0, "FAULT": 0, "OTHER": 0}

        for r in rows:

            key = str(r.get("Overall Status", "")).upper()

            if key in counts:
                counts[key] += 1
            elif key:
                counts["OTHER"] += 1

        parts = [f"{v} {k.lower()}" for k, v in counts.items() if v > 0]

        return ", ".join(parts) if parts else "no rows"

    def answer(self, question):

        question_lower = question.lower()

        sensor = self._get_sensor(question)

        # -------- LIVE ROUTE (new) --------
        # If the question is about what's happening right now, or
        # about the PRISM Monitor sheet's history, route it to the
        # dedicated live answerer which reads live rows from Excel.
        # Static questions continue through the existing code path.

        if self.monitor_reader is not None and self._looks_like_live_question(question_lower):

            return self._answer_live(question, question_lower, sensor)

        wants_reason = "why" in question_lower

        wants_live = any(
            keyword in question_lower
            for keyword in ["live", "now", "current", "currently", "right now", "streaming"]
        )

        wants_baseline = any(
            keyword in question_lower
            for keyword in ["if condition", "if-condition", "traditional", "threshold", "rule based",
                             "rule-based", "baseline", "old method", "if statement", "hardcoded"]
        )

        wants_decision_path = any(
            keyword in question_lower
            for keyword in ["decision path", "how did you decide", "reasoning", "decide",
                             "how does it decide", "steps", "walk me through"]
        )

        wants_actions = any(
            keyword in question_lower
            for keyword in ["what should i do", "recommend", "recommendation", "what to do",
                             "how do i fix", "should i worry", "next step", "advice"]
        )

        wants_overall_speed = (
            "overall" in question_lower
            and any(keyword in question_lower for keyword in ["faster", "speed", "fast"])
        )

        status_keywords = [
            "normal", "warning", "critical", "fault",
            "fail", "danger", "safe", "caution"
        ]

        mentions_status = any(word in question_lower for word in status_keywords)

        if wants_live and self.live_results_getter is not None:

            live_data = self.live_results_getter()

            if not live_data:

                return (
                    "The live monitor isn't running yet, or hasn't seen a new "
                    "row. Select a live Excel file on the Live Monitor tab and "
                    "press Start, and I'll be able to tell you what it's seeing."
                )

            target_sensors = [sensor] if sensor else list(live_data.keys())

            lines = []

            for current_sensor in target_sensors:

                if current_sensor not in live_data:
                    continue

                d = live_data[current_sensor]

                lines.append(
                    f"{current_sensor} is currently reading "
                    f"{d['temperature']:.2f}\u00b0C. Random Forest says "
                    f"{d['rf_status']} ({d['rf_confidence']:.1f}% confidence), "
                    f"XGBoost says {d['xgb_status']} ({d['xgb_confidence']:.1f}% "
                    f"confidence). Faster on this reading: {d['faster']}."
                )

            if not lines:

                return "I don't have a live reading for that sensor yet."

            return "\n\n".join(lines)

        if wants_overall_speed:

            wins = {"Random Forest": 0, "XGBoost": 0}
            lines = []

            for current_sensor in SENSORS:

                if current_sensor not in self.results:
                    continue

                result = self.results[current_sensor]["result"]

                rf_time = result["rf_prediction_time"]
                xgb_time = result["xgb_prediction_time"]

                faster = "Random Forest" if rf_time < xgb_time else "XGBoost"
                wins[faster] += 1

                lines.append(
                    f"{current_sensor}: RF {rf_time:.4f} ms vs XGBoost "
                    f"{xgb_time:.4f} ms \u2192 {faster} won this sensor."
                )

            if not lines:

                return "I don't have any results yet. Run the analysis first."

            overall_winner = max(wins, key=wins.get)

            summary = (
                f"Across T1, T2 and T3, {overall_winner} was faster on "
                f"{wins[overall_winner]} out of {len(lines)} sensors.\n\n"
                + "\n".join(lines)
            )

            if wants_reason:

                if overall_winner == "XGBoost":

                    summary += (
                        "\n\nWhy: XGBoost's boosted trees are shallower and its "
                        "prediction path is a tight, vectorized routine, so "
                        "scoring a batch is usually quicker than combining a "
                        "full 150-tree Random Forest ensemble, even though "
                        "training XGBoost itself takes longer."
                    )

                else:

                    summary += (
                        "\n\nWhy: Random Forest's trees can be evaluated "
                        "independently and simply averaged/voted together, "
                        "which on this batch size outpaced XGBoost's "
                        "sequential, round-by-round boosting evaluation."
                    )

            return summary

        if wants_baseline:

            target_sensors = [sensor] if sensor else list(SENSORS)

            lines = []

            for current_sensor in target_sensors:

                if current_sensor not in self.results:
                    continue

                model = self.results[current_sensor]["model"]
                result = self.results[current_sensor]["result"]
                table = result["table"]

                rules = build_threshold_baseline(model)

                baseline_accuracy, _ = score_threshold_baseline(
                    table["Temperature"], table["RF Status"], rules
                )

                lines.append(
                    f"{current_sensor}: a fixed if-condition threshold rule scores "
                    f"about {baseline_accuracy:.1f}% against these readings, versus "
                    f"{model['rf_accuracy']:.1f}% for Random Forest and "
                    f"{model['xgb_accuracy']:.1f}% for XGBoost on the held-out test "
                    f"split."
                )

            if not lines:

                return "I don't have any results yet. Run the analysis first."

            return (
                "A traditional if-condition only checks one fixed cutoff — it "
                "can't account for noisy sensors, overlapping ranges between "
                "classes, or patterns learned from hundreds of real readings. "
                "The trained models instead learn soft, data-driven "
                "boundaries and also report a confidence score, not just a "
                "yes/no.\n\n" + "\n\n".join(lines)
            )

        if wants_decision_path:

            target_sensor = sensor or "T1"

            if target_sensor not in self.results:

                return f"I don't have results for {target_sensor} yet. Run the analysis first."

            model = self.results[target_sensor]["model"]
            result = self.results[target_sensor]["result"]
            table = result["table"]

            if len(table) == 0:

                return f"There are no evaluation readings for {target_sensor} yet."

            sample_row = table.iloc[-1]

            steps = describe_decision_path(
                target_sensor,
                float(sample_row["Temperature"]),
                model,
                sample_row["RF Status"],
                float(sample_row["RF Confidence"]),
                sample_row["XGBoost Status"],
                float(sample_row["XGBoost Confidence"]),
            )

            numbered = "\n".join(f"{i + 1}. {step}" for i, step in enumerate(steps))

            return f"Decision path for the latest {target_sensor} reading:\n\n{numbered}"

        if wants_actions:

            target_sensor = sensor or "T1"

            if target_sensor not in self.results:

                return f"I don't have results for {target_sensor} yet. Run the analysis first."

            table = self.results[target_sensor]["result"]["table"]

            if len(table) == 0:

                return f"There are no evaluation readings for {target_sensor} yet."

            sample_row = table.iloc[-1]

            reasons, actions = get_status_reasons_and_actions(
                sample_row["RF Status"], float(sample_row["Temperature"])
            )

            reason_text = " ".join(reasons)
            action_lines = "\n".join(f"\u2022 {a}" for a in actions)

            return (
                f"Latest {target_sensor} reading: {sample_row['Temperature']:.2f}\u00b0C, "
                f"classified '{sample_row['RF Status']}'.\n\n"
                f"Why: {reason_text}\n\n"
                f"Recommended actions:\n{action_lines}"
            )

        if wants_reason and mentions_status:

            return (
                "The status labels, like Normal, Warning or Critical, are not a "
                "fixed temperature rule I made up. They come straight from the "
                "status column in your own training spreadsheet. Random Forest "
                "and XGBoost were shown many real temperature and status pairs "
                "from that file, and learned statistically which temperature "
                "ranges tend to go with which label. So when a reading is "
                "classified as, say, Critical, it's because it looks similar to "
                "readings your own data already labelled Critical."
            )

        if sensor is None:

            wants_overview = any(

                keyword in question_lower

                for keyword in ["compare", "faster", "fastest", "speed", "accuracy", "model"]
            )

            if wants_overview:

                lines = []

                for current_sensor in SENSORS:

                    if current_sensor not in self.results:
                        continue

                    model = self.results[current_sensor]["model"]
                    result = self.results[current_sensor]["result"]

                    rf_time = result["rf_prediction_time"]
                    xgb_time = result["xgb_prediction_time"]

                    faster = "Random Forest" if rf_time < xgb_time else "XGBoost"

                    lines.append(

                        f"{current_sensor}: Random Forest {rf_time:.4f} ms "
                        f"({model['rf_accuracy']:.1f}% test accuracy), XGBoost "
                        f"{xgb_time:.4f} ms ({model['xgb_accuracy']:.1f}% test "
                        f"accuracy). Faster: {faster}."
                    )

                if not lines:

                    return "I don't have any results yet. Run the analysis first."

                return "\n\n".join(lines)

            return (
                "Ask me about T1, T2 or T3 — for example, 'which model was "
                "faster for T1?', 'why was XGBoost faster overall?', 'explain "
                "the decision path for T2', or 'how do you compare to a simple "
                "if-condition?'"
            )

        if sensor not in self.results:

            return f"I don't have results for {sensor} yet. Run the analysis first."

        model = self.results[sensor]["model"]
        result = self.results[sensor]["result"]
        table = result["table"]

        rf_time = result["rf_prediction_time"]
        xgb_time = result["xgb_prediction_time"]

        faster = "Random Forest" if rf_time < xgb_time else "XGBoost"

        if any(keyword in question_lower for keyword in ["faster", "speed", "fast", "slow"]):

            base = (
                f"For {sensor}, Random Forest took {rf_time:.4f} milliseconds "
                f"and XGBoost took {xgb_time:.4f} milliseconds to score this "
                f"evaluation set. The faster model was {faster}."
            )

            if wants_reason:

                return base + " " + speed_reason(faster)

            return base

        if "accuracy" in question_lower or "accurate" in question_lower:

            base = (
                f"For {sensor}, Random Forest reached "
                f"{model['rf_accuracy']:.2f}% test accuracy and XGBoost "
                f"reached {model['xgb_accuracy']:.2f}% test accuracy."
            )

            if wants_reason:

                if model["rf_accuracy"] >= model["xgb_accuracy"]:

                    reasoning = (
                        " Random Forest edged ahead here, which can happen "
                        "when the relationship between temperature and status "
                        "is fairly simple. Averaging many independent trees "
                        "was enough to capture it without XGBoost's extra "
                        "boosting complexity paying off on this sensor."
                    )

                else:

                    reasoning = (
                        " XGBoost edged ahead here, which fits its strength "
                        "at correcting the mistakes of earlier trees step by "
                        "step, letting it fit subtler patterns in the "
                        "temperature data than a simple majority vote can."
                    )

                return base + reasoning

            return base

        rf_counts = table["RF Status"].value_counts()
        xgb_counts = table["XGBoost Status"].value_counts()

        rf_summary = ", ".join(f"{count} {status}" for status, count in rf_counts.items())
        xgb_summary = ", ".join(f"{count} {status}" for status, count in xgb_counts.items())

        return (
            f"{sensor} contains {len(table)} readings.\n\n"
            f"Random Forest predicted: {rf_summary}.\n\n"
            f"XGBoost predicted: {xgb_summary}.\n\n"
            f"The faster model for {sensor} was {faster}."
        )


# ============================================================
# F.R.I.D.A.Y. ASSISTANT WINDOW  (voice-enabled chat console)
# ============================================================

class FridayWindow:

    def __init__(self, parent, results, live_results_getter=None, monitor_reader=None):

        self.results = results

        # monitor_reader is a zero-arg callable that returns the current
        # rows in the PRISM Monitor Excel sheet as a list of dicts.
        # F.R.I.D.A.Y. uses it to answer live/historical questions
        # ("first 5 rows", "any warnings live", "SoC right now"...).
        self.monitor_reader = monitor_reader

        self.bot = ResultsBot(
            results,
            live_results_getter=live_results_getter,
            monitor_reader=monitor_reader,
        )

        self.voice = VoiceEngine()
        self.listener = VoiceListener(parent)

        self.voice_on = self.voice.enabled
        self._listening = False

        self.window = tk.Toplevel(parent)

        self.window.title("F.R.I.D.A.Y. \u2014 Results Console")

        self.window.geometry("1080x760")
        self.window.minsize(760, 560)

        self.window.configure(bg=THEME["bg"])

        backdrop = GradientBackground(self.window, top_hex=THEME["bg_panel"], bottom_hex=THEME["bg"])
        backdrop.pack(fill="both", expand=True)

        root = backdrop.body
        bg = root["bg"]

        header = tk.Frame(root, bg=THEME["bg_panel"], height=84)
        header.pack(fill="x")
        header.pack_propagate(False)

        left = tk.Frame(header, bg=THEME["bg_panel"])
        left.pack(side="left", padx=24)

        friday_title_row = tk.Frame(left, bg=THEME["bg_panel"])
        friday_title_row.pack(anchor="w", pady=(10, 0))

        tk.Label(
            friday_title_row, text="\U0001f9e0", font=("Segoe UI Emoji", 18), bg=THEME["bg_panel"]
        ).pack(side="left", padx=(0, 6))

        friday_neon = build_neon_text_image(
            "F.R.I.D.A.Y.", font_size=26, glow_hex=THEME["accent2"], glow_strength=10
        )

        if friday_neon is not None:

            tk.Label(friday_title_row, image=friday_neon, bg=THEME["bg_panel"]).pack(side="left")

        else:

            tk.Label(
                friday_title_row, text="F.R.I.D.A.Y.", font=("Arial", 21, "bold"),
                fg=THEME["accent2"], bg=THEME["bg_panel"]
            ).pack(side="left")

        tk.Label(
            left, text="RESULTS \u00b7 REASONING \u00b7 LIVE STREAM CONSOLE", font=("Arial", 9, "bold"),
            fg=THEME["text_dim"], bg=THEME["bg_panel"]
        ).pack(anchor="w")

        right = tk.Frame(header, bg=THEME["bg_panel"])
        right.pack(side="right", padx=24)

        status_row = tk.Frame(right, bg=THEME["bg_panel"])
        status_row.pack(anchor="e", pady=(18, 0))

        PulseDot(status_row, color=THEME["good"]).pack(side="left", padx=(0, 6))

        tk.Label(
            status_row, text="LINK ACTIVE", font=("Arial", 9, "bold"),
            fg=THEME["good"], bg=THEME["bg_panel"]
        ).pack(side="left")

        voice_note = self.voice.voice_label

        self.voice_toggle_label = tk.Label(
            right, text=f"\U0001f50a {voice_note}", font=("Consolas", 9, "bold"),
            fg=THEME["accent"] if self.voice.enabled else THEME["text_dim"],
            bg=THEME["bg_panel"], cursor="hand2"
        )

        self.voice_toggle_label.pack(anchor="e", pady=(6, 0))
        self.voice_toggle_label.bind("<Button-1>", lambda e: self._toggle_voice())

        make_gradient_bar(root, THEME["accent"], THEME["accent2"])

        body = tk.Frame(root, bg=bg)
        body.pack(fill="both", expand=True, padx=18, pady=(14, 0))

        chat_col = tk.Frame(body, bg=bg)
        chat_col.pack(side="left", fill="both", expand=True)

        rail_col = tk.Frame(body, bg=bg, width=260)
        rail_col.pack(side="right", fill="y", padx=(14, 0))
        rail_col.pack_propagate(False)

        chat_card = GlassPanel(chat_col, fill_hex=THEME["bg_card_alt"], radius=18, border_hex=THEME["accent2_dim"])
        chat_card.pack(fill="both", expand=True)

        self.chat = tk.Text(
            chat_card.content, bg=THEME["bg_card_alt"], fg=THEME["text"],
            insertbackground=THEME["text"], font=("Arial", 12), wrap="word",
            relief="flat", padx=10, pady=10, spacing3=6
        )

        self.chat.pack(fill="both", expand=True)

        self.chat.tag_config("sender_ai", foreground=THEME["accent2"], font=("Arial", 12, "bold"))
        self.chat.tag_config("sender_user", foreground=THEME["accent"], font=("Arial", 12, "bold"))

        self.write_message(
            "F.R.I.D.A.Y.", "ai",
            self._build_opening_greeting()
        )

        rail_card = GlassPanel(rail_col, fill_hex=THEME["bg_panel"], radius=18, border_hex=THEME["border"])
        rail_card.pack(fill="both", expand=True)

        tk.Label(
            rail_card.content, text="TRY ASKING", font=("Arial", 10, "bold"),
            fg=THEME["text_dim"], bg=THEME["bg_panel"]
        ).pack(anchor="w", pady=(4, 10))

        for question in SUGGESTED_QUESTIONS:

            chip = tk.Label(
                rail_card.content, text=question, font=("Arial", 10),
                fg=THEME["accent"], bg=THEME["bg_card"], wraplength=210,
                justify="left", anchor="w", padx=12, pady=9, cursor="hand2"
            )

            chip.pack(fill="x", pady=3)

            chip.bind("<Button-1>", lambda e, q=question: self._ask_suggested(q))
            chip.bind("<Enter>", lambda e, c=chip: c.config(bg=THEME["accent_dim"], fg=THEME["text"]))
            chip.bind("<Leave>", lambda e, c=chip: c.config(bg=THEME["bg_card"], fg=THEME["accent"]))

        rail_card.autosize()

        self.caption_var = tk.StringVar(value="")

        self.caption_label = tk.Label(
            root, textvariable=self.caption_var, font=("Consolas", 11, "italic"),
            fg=THEME["warn"], bg=bg, anchor="w", padx=22
        )

        self.caption_label.pack(fill="x", pady=(8, 0))

        input_card = GlassPanel(root, fill_hex=THEME["bg_panel"], radius=16, border_hex=THEME["border"], shadow=False)
        input_card.pack(fill="x", padx=18, pady=(6, 18))

        input_row = input_card.content

        self.mic_button = tk.Label(
            input_row, text="\U0001f3a4", font=("Arial", 18), fg=THEME["accent"],
            bg=THEME["bg_panel"], cursor="hand2", padx=10
        )

        self.mic_button.pack(side="left", pady=8)
        self.mic_button.bind("<Button-1>", lambda e: self._start_listening())

        if not self.listener.available:

            self.mic_button.configure(fg=THEME["text_dim"])

        self.entry = tk.Entry(
            input_row, bg=THEME["bg_card_alt"], fg=THEME["text"],
            insertbackground=THEME["text"], font=("Consolas", 13), relief="flat"
        )

        self.entry.pack(side="left", fill="x", expand=True, ipady=12, padx=(4, 10), pady=8)

        self.entry.bind("<Return>", lambda event: self.send())

        GlowButton(
            input_row, text="\u25a0 STOP (B)", command=self._stop_speaking,
            width=120, height=48, fill_hex=THEME["bad"], hover_hex=THEME["accent2"],
            font=("Arial", 11, "bold")
        ).pack(side="right", padx=(0, 8), pady=8)

        GlowButton(
            input_row, text="ASK", command=self.send,
            width=110, height=48, fill_hex=THEME["accent2"], hover_hex=THEME["accent"],
            font=("Arial", 12, "bold")
        ).pack(side="right", pady=8)

        input_card.autosize()

        self.window.bind("<KeyPress-b>", lambda e: self._stop_speaking())
        self.window.bind("<KeyPress-B>", lambda e: self._stop_speaking())

        self.window.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_opening_greeting(self):
        """
        Peek at live data at open-time so F.R.I.D.A.Y. can tell the
        user proactively whether live monitoring is active, and how
        much data has landed so far. Falls back to the static-only
        greeting if there's no live data at all.
        """

        base = (
            "Machine learning analysis complete. Ask me about T1, T2, T3, "
            "Random Forest or XGBoost \u2014 tap a suggestion on the right, "
            "type a question, or tap the mic and just talk."
        )

        if self.monitor_reader is None:
            return base

        try:
            live_rows = list(self.monitor_reader() or [])
        except Exception:
            live_rows = []

        if not live_rows:
            return base

        latest = live_rows[-1]
        overall = str(latest.get("Overall Status", "")).upper() or "?"

        return (
            "Machine learning analysis complete \u2014 and I can also see live "
            f"data streaming right now. {len(live_rows)} rows in the PRISM "
            f"Monitor sheet so far, latest overall status is {overall}. "
            "Ask me about either the static results or what's happening live."
        )

    def _ask_suggested(self, question):

        self.entry.delete(0, tk.END)
        self.entry.insert(0, question)
        self.send()

    def _stop_speaking(self):

        self.voice.stop()
        self.caption_var.set("\u25a0 Voice interrupted.")
        self.window.after(1500, lambda: self.caption_var.set(""))

    def _toggle_voice(self):

        if not self.voice.enabled:
            return

        self.voice_on = not self.voice_on

        if not self.voice_on:
            self.voice.stop()

        label = self.voice.voice_label if self.voice_on else "voice muted"

        self.voice_toggle_label.config(
            text=f"\U0001f50a {label}",
            fg=THEME["accent"] if self.voice_on else THEME["text_dim"]
        )

    def _start_listening(self):

        if not self.listener.available:

            messagebox.showinfo(
                "Voice Input Unavailable",
                "Voice input needs the SpeechRecognition and PyAudio packages "
                "installed on this machine (pip install SpeechRecognition "
                "PyAudio), plus a working microphone."
            )

            return

        if self._listening:

            self.listener.stop_listening()
            return

        self._listening = True

        self.mic_button.configure(fg=THEME["warn"], text="\U0001f534")
        self.caption_var.set("\U0001f3a4 Listening\u2026")

        def on_status(text):

            if self._listening:
                self.caption_var.set(f"\U0001f3a4 {text}")

        def on_partial(running_text):

            self.caption_var.set(f"\U0001f3a4 {running_text}\u2588")

            self.entry.delete(0, tk.END)
            self.entry.insert(0, running_text)

        def on_result(text, error):

            self._listening = False

            self.mic_button.configure(fg=THEME["accent"], text="\U0001f3a4")

            if text:

                self.caption_var.set(f"\u2713 Heard: {text}")
                self.entry.delete(0, tk.END)
                self.entry.insert(0, text)
                self.send()

            elif error:

                self.caption_var.set("")
                self.write_message("F.R.I.D.A.Y.", "ai", f"I didn't catch that ({error}).")

            self.window.after(2500, lambda: self.caption_var.set(""))

        self.listener.listen_once(on_result, on_status, on_partial)

    def write_message(self, sender, kind, message):

        tag = "sender_ai" if kind == "ai" else "sender_user"

        self.chat.insert(tk.END, f"\n{sender}\n", tag)
        self.chat.insert(tk.END, f"{message}\n")

        self.chat.see(tk.END)

    def send(self):

        question = self.entry.get().strip()

        if not question:
            return

        self.write_message("YOU", "user", question)

        self.entry.delete(0, tk.END)

        answer = self.bot.answer(question)

        self.write_message("F.R.I.D.A.Y.", "ai", answer)

        if self.voice_on:

            self.voice.speak(answer)

    def _on_close(self):

        self.listener.stop_listening()
        self.voice.stop()

        self.window.destroy()


# ============================================================
# BATTERY PACK MONITOR  (separate window)
# ============================================================

class BatteryPackWindow:

    SENSOR_POSITIONS = {
        "T1": 0.16,
        "T2": 0.50,
        "T3": 0.84,
    }

    def __init__(self, parent, results):

        self.results = results

        if not results:

            messagebox.showwarning(
                "No Trained Models",
                "Run the static machine learning analysis first — the "
                "battery pack view reuses those trained T1/T2/T3 models."
            )

            return

        self.selected_sensor = "T1"

        self.window = tk.Toplevel(parent)

        self.window.title("P.R.I.S.M. \u2014 Battery Pack Monitor")
        self.window.geometry("1440x980")
        self.window.minsize(1100, 760)
        self.window.configure(bg=THEME["bg"])

        backdrop = GradientBackground(self.window, top_hex=THEME["bg_panel"], bottom_hex=THEME["bg"])
        backdrop.pack(fill="both", expand=True)

        root = backdrop.body
        bg = root["bg"]

        header = tk.Frame(root, bg=THEME["bg_panel"], height=80)
        header.pack(fill="x")
        header.pack_propagate(False)

        left = tk.Frame(header, bg=THEME["bg_panel"])
        left.pack(side="left", padx=24)

        battery_title_row = tk.Frame(left, bg=THEME["bg_panel"])
        battery_title_row.pack(anchor="w", pady=(10, 0))

        tk.Label(
            battery_title_row, text="\U0001f50b", font=("Segoe UI Emoji", 17), bg=THEME["bg_panel"]
        ).pack(side="left", padx=(0, 6))

        battery_neon = build_neon_text_image(
            "BATTERY PACK MONITOR", font_size=24, glow_hex=THEME["good"], glow_strength=10
        )

        if battery_neon is not None:

            tk.Label(battery_title_row, image=battery_neon, bg=THEME["bg_panel"]).pack(side="left")

        else:

            tk.Label(
                battery_title_row, text="BATTERY PACK MONITOR", font=("Arial", 19, "bold"),
                fg=THEME["good"], bg=THEME["bg_panel"]
            ).pack(side="left")

        tk.Label(
            left, text="PHYSICAL SENSOR MAP \u00b7 T1 \u00b7 T2 \u00b7 T3", font=("Arial", 9, "bold"),
            fg=THEME["text_dim"], bg=THEME["bg_panel"]
        ).pack(anchor="w")

        right = tk.Frame(header, bg=THEME["bg_panel"])
        right.pack(side="right", padx=24)

        status_row = tk.Frame(right, bg=THEME["bg_panel"])
        status_row.pack(anchor="e", pady=(18, 0))

        PulseDot(status_row, color=THEME["good"]).pack(side="left", padx=(0, 6))

        tk.Label(
            status_row, text="PACK ONLINE", font=("Arial", 9, "bold"),
            fg=THEME["good"], bg=THEME["bg_panel"]
        ).pack(side="left")

        make_gradient_bar(root, THEME["good"], THEME["accent"])

        body = tk.Frame(root, bg=bg)
        body.pack(fill="both", expand=True, padx=22, pady=18)

        pack_card = GlassPanel(
            body, fill_hex=THEME["bg_card"], radius=22, border_hex=THEME["border"],
            width=330, height=690
        )

        pack_card.pack(side="left", fill="y")
        pack_card.pack_propagate(False)

        tk.Label(
            pack_card.content, text="EV BATTERY PACK", font=("Arial", 11, "bold"),
            fg=THEME["text_dim"], bg=THEME["bg_card"]
        ).pack(pady=(14, 6))

        self.pack_canvas = tk.Canvas(
            pack_card.content, width=270, height=600,
            bg=THEME["bg_card"], highlightthickness=0
        )

        self.pack_canvas.pack(pady=6)

        self.sensor_hit_areas = {}
        self._pack_anim_running = False
        self._pack_anim_frame = 0
        self._pack_anim_job = None

        self._draw_battery_pack()
        self._start_pack_animation()

        self.pack_canvas.bind("<Button-1>", self._on_pack_click)

        tk.Label(
            pack_card.content, text="Tap a marker to select a sensor",
            font=("Arial", 9), fg=THEME["text_dim"], bg=THEME["bg_card"]
        ).pack(pady=(2, 12))

        right_col_outer = tk.Frame(body, bg=bg)
        right_col_outer.pack(side="left", fill="both", expand=True, padx=(18, 0))

        right_scroll_outer, right_col = make_scrollable_region(right_col_outer, bg, height=None)
        right_scroll_outer.pack(fill="both", expand=True)

        picker_row = tk.Frame(right_col, bg=bg)
        picker_row.pack(fill="x", pady=(0, 12))

        self.sensor_buttons = {}

        for sensor in SENSORS:

            btn = tk.Label(
                picker_row, text=f"  \U0001f321\ufe0f {sensor}  ", font=("Arial", 12, "bold"),
                fg=THEME["text_dim"], bg=THEME["bg_panel"], padx=14, pady=10, cursor="hand2"
            )

            btn.pack(side="left", padx=6)
            btn.bind("<Button-1>", lambda e, s=sensor: self.select_sensor(s))

            self.sensor_buttons[sensor] = btn

        tk.Label(
            picker_row, text="READING:", font=("Arial", 10, "bold"),
            fg=THEME["text"], bg=bg
        ).pack(side="left", padx=(24, 8))

        self.reading_var = tk.StringVar()

        self.reading_combo = ttk.Combobox(
            picker_row, textvariable=self.reading_var, state="readonly", width=20
        )

        self.reading_combo.pack(side="left")
        self.reading_combo.bind("<<ComboboxSelected>>", lambda e: self.refresh())

        flow_card = GlassPanel(right_col, fill_hex=THEME["bg_card"], radius=20, border_hex=THEME["border"])
        flow_card.pack(fill="x", pady=(0, 14))

        self.flow = PowerFlowDiagram(
            flow_card.content, width=850, height=280, bg=THEME["bg_card"], compact=True
        )
        self.flow.pack(padx=8, pady=8)

        self.flow.set_diagram(
            nodes=[
                {"x_ratio": 0.09, "y_ratio": 0.5, "r": 24, "icon": "\U0001f321\ufe0f",
                 "color": THEME["accent"], "label": "SENSOR T1", "sublabel": "--"},

                {"x_ratio": 0.50, "y_ratio": 0.28, "r": 20, "icon": "\U0001f333",
                 "color": THEME["accent"], "label": "RANDOM FOREST", "sublabel": "--"},

                {"x_ratio": 0.50, "y_ratio": 0.72, "r": 20, "icon": "\U0001f680",
                 "color": THEME["accent2"], "label": "XGBOOST", "sublabel": "--"},

                {"x_ratio": 0.90, "y_ratio": 0.28, "r": 20, "icon": "\u2713",
                 "color": THEME["accent"], "label": "RF PREDICTION", "sublabel": "--"},

                {"x_ratio": 0.90, "y_ratio": 0.72, "r": 20, "icon": "\u2713",
                 "color": THEME["accent2"], "label": "XGB PREDICTION", "sublabel": "--"},
            ],
            edges=[
                {"a": 0, "b": 1, "color": THEME["accent"], "flow": 0, "bow": -18},
                {"a": 1, "b": 3, "color": THEME["accent"], "flow": 0, "bow": -18},

                {"a": 0, "b": 2, "color": THEME["accent2"], "flow": 0, "bow": 18},
                {"a": 2, "b": 4, "color": THEME["accent2"], "flow": 0, "bow": 18},
            ]
        )

        self.flow.start()

        flow_card.autosize()

        gauge_row = tk.Frame(right_col, bg=bg)
        gauge_row.pack(fill="both", expand=True)

        rf_card = GlassPanel(gauge_row, fill_hex=THEME["bg_card"], radius=18, border_hex=THEME["accent_dim"])
        rf_card.pack(side="left", expand=True, fill="both", padx=(0, 10))

        tk.Label(
            rf_card.content, text="\U0001f333 RANDOM FOREST", font=("Arial", 12, "bold"),
            fg=THEME["accent"], bg=THEME["bg_card"]
        ).pack(pady=(16, 0))

        self.rf_gauge = RingGauge(rf_card.content, size=160, label="CONFIDENCE", icon="\U0001f333", accent=THEME["accent"])
        self.rf_gauge.pack(pady=10)

        self.rf_status_label = tk.Label(
            rf_card.content, text="STATUS: --", font=("Arial", 14, "bold"),
            fg=THEME["text"], bg=THEME["bg_card"]
        )

        self.rf_status_label.pack(pady=(0, 16))

        rf_card.autosize()

        xgb_card = GlassPanel(gauge_row, fill_hex=THEME["bg_card"], radius=18, border_hex=THEME["accent2_dim"])
        xgb_card.pack(side="left", expand=True, fill="both", padx=(10, 0))

        tk.Label(
            xgb_card.content, text="\U0001f680 XGBOOST", font=("Arial", 12, "bold"),
            fg=THEME["accent2"], bg=THEME["bg_card"]
        ).pack(pady=(16, 0))

        self.xgb_gauge = RingGauge(xgb_card.content, size=160, label="CONFIDENCE", icon="\U0001f680", accent=THEME["accent2"])
        self.xgb_gauge.pack(pady=10)

        self.xgb_status_label = tk.Label(
            xgb_card.content, text="STATUS: --", font=("Arial", 14, "bold"),
            fg=THEME["text"], bg=THEME["bg_card"]
        )

        self.xgb_status_label.pack(pady=(0, 16))

        xgb_card.autosize()

        self.window.protocol("WM_DELETE_WINDOW", self._on_close)

        self.select_sensor("T1")

    def _draw_battery_pack(self):

        c = self.pack_canvas

        c.delete("all")

        w, h = 270, 600

        draw_rounded_rect(
            c, 30, 26, w - 30, h - 14, 30,
            fill=THEME["bg_card_alt"], outline=THEME["border"], width=2,
            tags="shell"
        )

        c.create_rectangle(
            w / 2 - 22, 8, w / 2 + 22, 28,
            fill=THEME["text_dim"], outline="", tags="shell"
        )

        for row in range(11):

            y = 46 + row * 48

            if y > h - 40:
                break

            c.create_rectangle(
                50, y, w - 50, y + 30,
                fill=THEME["bg_panel"], outline=THEME["border"], tags="shell"
            )

        self.sensor_hit_areas = {}

        for sensor, ratio in self.SENSOR_POSITIONS.items():

            x = w / 2
            y = 26 + ratio * (h - 40)

            is_selected = (sensor == self.selected_sensor)

            color = THEME["good"] if is_selected else THEME["accent"]
            r = 26 if is_selected else 22

            if is_selected:

                c.create_oval(
                    x - r - 12, y - r - 12, x + r + 12, y + r + 12,
                    outline=color, width=1, tags="marker"
                )

            c.create_oval(
                x - r - 6, y - r - 6, x + r + 6, y + r + 6,
                outline=color, width=2, tags="marker"
            )

            c.create_oval(
                x - r, y - r, x + r, y + r,
                fill=THEME["bg_card"] if not is_selected else "#0e3324",
                outline=color, width=3, tags="marker"
            )

            c.create_text(
                x, y, text=sensor, font=("Consolas", 14, "bold"), fill=color, tags="marker"
            )

            self.sensor_hit_areas[sensor] = (x - r - 12, y - r - 12, x + r + 12, y + r + 12)

    def _start_pack_animation(self):

        self._pack_anim_running = True
        self._animate_pack_charge()

    def _stop_pack_animation(self):

        self._pack_anim_running = False

        if self._pack_anim_job is not None:

            try:
                self.window.after_cancel(self._pack_anim_job)
            except Exception:
                pass

            self._pack_anim_job = None

    def _animate_pack_charge(self):

        if not self._pack_anim_running or not self.pack_canvas.winfo_exists():
            return

        c = self.pack_canvas

        c.delete("charge")

        w, h = 270, 600

        self._pack_anim_frame += 1

        cycle = 100
        top_y, bottom_y = 44, h - 44

        for offset in (0, cycle // 2):

            t = ((self._pack_anim_frame + offset) % cycle) / cycle

            band_y = top_y + t * (bottom_y - top_y)

            c.create_rectangle(
                44, band_y - 10, w - 44, band_y + 10,
                fill=THEME["good"], outline="", stipple="gray25", tags="charge"
            )

            c.create_rectangle(
                44, band_y - 3, w - 44, band_y + 3,
                fill="#eafff0", outline="", tags="charge"
            )

            for i in range(1, 5):

                trail_t = t - i * 0.028

                if trail_t < 0:
                    continue

                trail_y = top_y + trail_t * (bottom_y - top_y)

                dot_r = max(1, 4 - i * 0.6)

                c.create_oval(
                    w / 2 - dot_r, trail_y - dot_r, w / 2 + dot_r, trail_y + dot_r,
                    fill=THEME["good"], outline="", tags="charge"
                )

        c.tag_raise("charge")
        c.tag_raise("marker")

        self._pack_anim_job = self.window.after(55, self._animate_pack_charge)

    def _on_pack_click(self, event):

        for sensor, (x1, y1, x2, y2) in self.sensor_hit_areas.items():

            if x1 <= event.x <= x2 and y1 <= event.y <= y2:

                self.select_sensor(sensor)

                return

    def select_sensor(self, sensor):

        if sensor not in self.results:
            return

        self.selected_sensor = sensor

        for s, btn in self.sensor_buttons.items():

            if s == sensor:
                btn.config(bg=THEME["good"], fg="#031018")
            else:
                btn.config(bg=THEME["bg_panel"], fg=THEME["text_dim"])

        self._draw_battery_pack()

        temperatures = self.results[sensor]["result"]["temperatures"]

        values = [f"{i} | {t:.2f} \u00b0C" for i, t in enumerate(temperatures)]

        self.reading_combo["values"] = values

        if values:
            self.reading_combo.current(0)

        self.flow.update_node(0, label=f"SENSOR {sensor}")

        self.refresh()

    def refresh(self):

        sensor = self.selected_sensor

        if not self.reading_var.get():
            return

        index = int(self.reading_var.get().split("|")[0].strip())

        temperature = float(self.results[sensor]["result"]["temperatures"].iloc[index])

        model_data = self.results[sensor]["model"]

        classes = model_data["classes"]

        sample = pd.DataFrame({sensor: [temperature]})

        rf_probability = model_data["rf_model"].predict_proba(sample)[0]
        xgb_probability = model_data["xgb_model"].predict_proba(sample)[0]

        rf_status = classes[int(np.argmax(rf_probability))]
        rf_confidence = float(np.max(rf_probability) * 100)

        xgb_status = classes[int(np.argmax(xgb_probability))]
        xgb_confidence = float(np.max(xgb_probability) * 100)

        rf_color = status_color(rf_status)
        xgb_color = status_color(xgb_status)

        self.flow.update_node(0, sublabel=f"{temperature:.1f}\u00b0C")
        self.flow.update_node(3, color=rf_color, sublabel=str(rf_status).upper())
        self.flow.update_node(4, color=xgb_color, sublabel=str(xgb_status).upper())

        rf_flow_intensity = min(1.0, max(0.2, rf_confidence / 100.0))
        xgb_flow_intensity = min(1.0, max(0.2, xgb_confidence / 100.0))

        self.flow.update_edge(0, flow=rf_flow_intensity)
        self.flow.update_edge(1, color=rf_color, flow=rf_flow_intensity)

        self.flow.update_edge(2, flow=xgb_flow_intensity)
        self.flow.update_edge(3, color=xgb_color, flow=xgb_flow_intensity)

        self.flow._render_static()

        self.rf_gauge.set_value(rf_confidence, rf_status, str(rf_status).upper())
        self.rf_status_label.config(text=f"STATUS: {str(rf_status).upper()}", fg=rf_color)

        self.xgb_gauge.set_value(xgb_confidence, xgb_status, str(xgb_status).upper())
        self.xgb_status_label.config(text=f"STATUS: {str(xgb_status).upper()}", fg=xgb_color)

    def _on_close(self):

        self._stop_pack_animation()
        self.flow.stop()
        self.window.destroy()


# ============================================================
# MAIN APPLICATION  (P.R.I.S.M. — infotainment-style UI)
# ============================================================

APP_NAME = "P.R.I.S.M."
APP_FULL_NAME = "Predictive Reliability & Intelligent Sensor Monitoring"
APP_BUILD = "overheat-alert-2"      # shown in the window title


class PRISMApp:

    def __init__(self, root):

        self.root = root

        self.root.title(
            f"{APP_NAME} \u2014 {APP_FULL_NAME}   [build {APP_BUILD}]"
        )

        self.root.geometry(
            "1820x1000"
        )

        self.root.minsize(
            1280,
            760
        )

        try:
            self.root.state("zoomed")
        except Exception:
            try:
                self.root.attributes("-zoomed", True)
            except Exception:
                try:
                    self.root.geometry(
                        f"{self.root.winfo_screenwidth()}x{self.root.winfo_screenheight()}+0+0"
                    )
                except Exception:
                    pass

        self.root.configure(
            bg=THEME["bg"]
        )

        self.training_file = None
        self.evaluation_file = None
        self.results = {}

        self.live_file = None
        self.live_running = False
        self.live_last_ts_key = None
        self.live_after_job = None
        self.live_latest = {}
        self.live_widgets = {}
        self.live_trees = {}

        self._progress_count = 0
        self._progress_expected = 26

        self.tab_frames = {}
        self.nav_buttons = {}
        self.active_tab = None

        self.clock_label = None
        self._clock_job = None

        start_web_api()

        # global voice kill-switch: press S anywhere (except while
        # typing in a text box) to silence ALL speech immediately
        self.root.bind_all("<KeyPress-s>", self._force_stop_voice, add="+")
        self.root.bind_all("<KeyPress-S>", self._force_stop_voice, add="+")

        self.create_start_screen()

    def _force_stop_voice(self, event=None):
        """S key: stop every voice engine now and mute navigation
        guidance (re-enable with the voice button on the MAPS tab)."""

        try:
            focused = self.root.focus_get()
        except Exception:
            focused = None

        # typing an 's' into a text field must NOT kill the voice
        if isinstance(focused, (tk.Entry, tk.Text)):
            return

        VoiceEngine.stop_all()

        if hasattr(self, "maps_voice_btn"):
            self._nav_set_voice_muted(True)

        try:
            if hasattr(self, "maps_status_label") and self.active_tab == "MAPS":
                self._maps_set_status("VOICE STOPPED (S)", THEME["warn"])
        except Exception:
            pass

    def clear_window(self):

        if self._clock_job is not None:

            try:
                self.root.after_cancel(self._clock_job)
            except Exception:
                pass

            self._clock_job = None

        self.clock_label = None

        for widget in self.root.winfo_children():

            widget.destroy()

    def build_header(self, parent, subtitle, show_status=True):

        header = tk.Frame(
            parent,
            bg=THEME["bg_panel"],
            height=68
        )

        header.pack(fill="x", side="top")
        header.pack_propagate(False)

        left = tk.Frame(header, bg=THEME["bg_panel"])
        left.pack(side="left", padx=24)

        tk.Label(
            left,
            text=f"\u26a1 {APP_NAME}",
            font=("Arial", 15, "bold"),
            fg=THEME["accent"],
            bg=THEME["bg_panel"]
        ).pack(anchor="w", pady=(12, 0))

        tk.Label(
            left,
            text=subtitle,
            font=("Arial", 9, "bold"),
            fg=THEME["text_dim"],
            bg=THEME["bg_panel"]
        ).pack(anchor="w")

        middle = tk.Frame(header, bg=THEME["bg_panel"])
        middle.pack(side="left", fill="both", expand=True)

        PulseLine(
            middle, width=340, height=24, color=THEME["accent"]
        ).place(relx=0.5, rely=0.55, anchor="center")

        right = tk.Frame(header, bg=THEME["bg_panel"])
        right.pack(side="right", padx=24)

        if show_status:

            status_row = tk.Frame(right, bg=THEME["bg_panel"])
            status_row.pack(anchor="e", pady=(12, 0))

            PulseDot(status_row, color=THEME["good"]).pack(side="left", padx=(0, 6))

            tk.Label(
                status_row,
                text="SYSTEM ONLINE",
                font=("Arial", 9, "bold"),
                fg=THEME["good"],
                bg=THEME["bg_panel"]
            ).pack(side="left")

        self.clock_label = tk.Label(
            right,
            text="--:--:--",
            font=("Consolas", 11, "bold"),
            fg=THEME["text"],
            bg=THEME["bg_panel"]
        )

        self.clock_label.pack(anchor="e")

        self._tick_clock()

        make_gradient_bar(parent, THEME["accent"], THEME["accent2"], height=3)

        return header

    def _tick_clock(self):

        if self.clock_label is None or not self.clock_label.winfo_exists():
            return

        self.clock_label.config(text=time.strftime("%H:%M:%S"))

        self._clock_job = self.root.after(1000, self._tick_clock)

    def create_start_screen(self):

        self.clear_window()

        backdrop = GradientBackground(self.root, top_hex=THEME["bg_panel"], bottom_hex=THEME["bg"])
        backdrop.pack(fill="both", expand=True)

        main = backdrop.body
        bg = main["bg"]

        title_row = tk.Frame(main, bg=bg)
        title_row.pack(pady=(56, 4))

        tk.Label(
            title_row, text="\u26a1", font=("Segoe UI Emoji", 30), fg=THEME["accent"], bg=bg
        ).pack(side="left", padx=(0, 10))

        neon_title = build_neon_text_image(
            APP_NAME, font_size=46, glow_hex=THEME["accent"], glow_strength=16
        )

        if neon_title is not None:

            tk.Label(title_row, image=neon_title, bg=bg).pack(side="left")

        else:

            tk.Label(
                title_row,
                text=APP_NAME,
                font=("Arial", 34, "bold"),
                fg=THEME["accent"],
                bg=bg
            ).pack(side="left")

        tk.Label(
            main,
            text=APP_FULL_NAME.upper(),
            font=("Arial", 13, "bold"),
            fg=THEME["accent2"],
            bg=bg
        ).pack()

        tk.Label(
            main,
            text="MACHINE LEARNING BASED FAULT DETECTION",
            font=("Arial", 11, "bold"),
            fg=THEME["text_dim"],
            bg=bg
        ).pack(pady=(4, 0))

        ring = tk.Canvas(
            main,
            width=220,
            height=220,
            bg=bg,
            highlightthickness=0
        )

        ring.pack(pady=26)

        self._ring_canvas = ring
        self._ring_radius = 0

        self._animate_ignition_ring()

        path_box = GlassPanel(
            main,
            fill_hex=THEME["bg_panel"],
            radius=18,
            border_hex=THEME["accent_dim"],
            width=560,
            height=130
        )

        path_box.pack(pady=16)
        path_box.pack_propagate(False)

        tk.Label(
            path_box.content,
            text="PROJECT DATA LOCATION",
            font=("Arial", 12, "bold"),
            fg=THEME["accent"],
            bg=THEME["bg_panel"]
        ).pack(pady=(14, 4))

        tk.Label(
            path_box.content,
            text=PROJECT_PATH,
            font=("Consolas", 11),
            fg=THEME["text"],
            bg=THEME["bg_panel"],
            wraplength=480,
            justify="center"
        ).pack()

        GlowButton(
            main,
            text="\u23fb  INITIALIZE MACHINE LEARNING SYSTEM",
            command=self.show_file_selection,
            width=460,
            height=58,
            fill_hex=THEME["accent"],
            hover_hex=THEME["accent2"],
            font=("Arial", 13, "bold")
        ).pack(pady=15)

    def _animate_ignition_ring(self):

        canvas = getattr(self, "_ring_canvas", None)

        if canvas is None or not canvas.winfo_exists():
            return

        canvas.delete("all")

        cx, cy = 110, 110

        self._ring_radius = (self._ring_radius + 3) % 90

        for offset, alpha_color in [
            (0, THEME["accent"]),
            (30, THEME["accent_dim"]),
            (60, THEME["border"]),
        ]:

            r = self._ring_radius + offset

            if r > 95:
                r = r - 95

            canvas.create_oval(
                cx - r, cy - r, cx + r, cy + r,
                outline=alpha_color,
                width=2
            )

        canvas.create_oval(
            cx - 55, cy - 55, cx + 55, cy + 55,
            outline=THEME["accent"],
            width=3
        )

        canvas.create_text(
            cx, cy,
            text="\u26a1",
            font=("Arial", 34),
            fill=THEME["accent"]
        )

        canvas.after(45, self._animate_ignition_ring)

    def show_file_selection(self):

        files = find_data_files()

        if not files:

            messagebox.showerror(
                "No Dataset Found",
                "No CSV or Excel files were found in:\n\n" + PROJECT_PATH
            )

            return

        self.clear_window()

        self.build_header(self.root, "SELECT DATASET FOR EVALUATION")

        backdrop = GradientBackground(self.root, top_hex=THEME["bg_panel"], bottom_hex=THEME["bg"])
        backdrop.pack(fill="both", expand=True)

        main = backdrop.body
        bg = main["bg"]

        tk.Label(
            main,
            text="\U0001f4c2 SELECT DATASET FOR EVALUATION",
            font=("Arial", 24, "bold"),
            fg=THEME["accent"],
            bg=bg
        ).pack(pady=(35, 8))

        tk.Label(
            main,
            text="The program will automatically find the reference training dataset.",
            font=("Arial", 11),
            fg=THEME["text_dim"],
            bg=bg
        ).pack(pady=(0, 18))

        list_frame = GlassPanel(
            main,
            fill_hex=THEME["bg_panel"],
            radius=18,
            border_hex=THEME["border"],
            width=820,
            height=340
        )

        list_frame.pack()
        list_frame.pack_propagate(False)

        self.listbox = tk.Listbox(
            list_frame.content,
            font=("Consolas", 13),
            bg=THEME["bg_panel"],
            fg=THEME["text"],
            selectbackground=THEME["accent"],
            selectforeground="#031018",
            activestyle="none",
            borderwidth=0,
            highlightthickness=0
        )

        self.listbox.pack(fill="both", expand=True)

        for index, file in enumerate(files):

            self.listbox.insert(
                tk.END,
                f"  \U0001f4c4  {index + 1}.  {file}"
            )

        self.listbox.selection_set(0)

        GlowButton(
            main,
            text="\u25b6  START MACHINE LEARNING ANALYSIS",
            command=self.start_analysis,
            width=460,
            height=58,
            fill_hex=THEME["accent"],
            hover_hex=THEME["accent2"],
            font=("Arial", 13, "bold")
        ).pack(pady=30)

    def start_analysis(self):

        selection = self.listbox.curselection()

        if not selection:

            messagebox.showwarning(
                "Dataset Required",
                "Please select a dataset."
            )

            return

        files = find_data_files()

        selected_file = files[selection[0]]

        self.evaluation_file = os.path.join(
            PROJECT_PATH,
            selected_file
        )

        self.training_file = find_training_dataset()

        if self.training_file is None:

            messagebox.showerror(
                "Training Dataset Not Found",
                "Could not find a dataset containing:\n\n"
                "T1\nT1_Status\n"
                "T2\nT2_Status\n"
                "T3\nT3_Status"
            )

            return

        self.show_loading_screen()

    def show_loading_screen(self):

        self.clear_window()

        self._progress_count = 0

        self.build_header(self.root, "INITIALIZING MACHINE LEARNING ENGINE")

        backdrop = GradientBackground(self.root, top_hex=THEME["bg_panel"], bottom_hex=THEME["bg"])
        backdrop.pack(fill="both", expand=True)

        main = backdrop.body
        bg = main["bg"]

        tk.Label(
            main,
            text="INITIALIZING MACHINE LEARNING ENGINE",
            font=("Arial", 28, "bold"),
            fg=THEME["accent"],
            bg=bg
        ).pack(pady=(85, 10))

        self._spinner = tk.Canvas(
            main,
            width=90,
            height=90,
            bg=bg,
            highlightthickness=0
        )

        self._spinner.pack(pady=25)

        self._spinner_angle = 0

        self._animate_spinner()

        self.loading_text = tk.Label(
            main,
            text="Starting system...",
            font=("Arial", 15, "bold"),
            fg=THEME["text"],
            bg=bg
        )

        self.loading_text.pack(pady=15)

        boot_card = GlassPanel(
            main,
            fill_hex=THEME["bg_panel"],
            radius=16,
            border_hex=THEME["border"],
            width=900,
            height=70
        )

        boot_card.pack(pady=10)
        boot_card.pack_propagate(False)

        self.boot_bar = BootBar(boot_card.content, segments=26, width=830, height=22)
        self.boot_bar.pack(pady=(14, 4))

        self.boot_percent_label = tk.Label(
            boot_card.content,
            text="0%",
            font=("Consolas", 11, "bold"),
            fg=THEME["text_dim"],
            bg=THEME["bg_panel"]
        )

        self.boot_percent_label.pack()

        self.root.after(300, self.run_analysis)

    def _animate_spinner(self):

        canvas = getattr(self, "_spinner", None)

        if canvas is None or not canvas.winfo_exists():
            return

        canvas.delete("all")

        cx, cy, r = 45, 45, 34

        canvas.create_oval(
            cx - r, cy - r, cx + r, cy + r,
            outline=THEME["border"],
            width=5
        )

        canvas.create_arc(
            cx - r, cy - r, cx + r, cy + r,
            start=self._spinner_angle,
            extent=100,
            style="arc",
            outline=THEME["accent"],
            width=5
        )

        self._spinner_angle = (self._spinner_angle + 14) % 360

        canvas.after(45, self._animate_spinner)

    def update_progress(self, text):

        self.loading_text.config(text=text)

        self._progress_count += 1

        fraction = min(0.97, self._progress_count / self._progress_expected)

        if hasattr(self, "boot_bar"):

            self.boot_bar.set_progress(fraction)

            self.boot_percent_label.config(
                text=f"{int(fraction * 100)}%"
            )

        self.root.update_idletasks()

    def run_analysis(self):

        try:

            self.update_progress(
                "Loading reference training dataset..."
            )

            training_df = load_dataset(
                self.training_file
            )

            if not is_training_dataset(
                training_df
            ):

                raise ValueError(
                    "Reference training dataset structure is incorrect."
                )

            self.update_progress(
                "T1: Starting machine learning..."
            )

            t1_model = train_sensor(
                training_df,
                "T1",
                self.update_progress
            )

            self.update_progress(
                "T2: Starting machine learning..."
            )

            t2_model = train_sensor(
                training_df,
                "T2",
                self.update_progress
            )

            self.update_progress(
                "T3: Starting machine learning..."
            )

            t3_model = train_sensor(
                training_df,
                "T3",
                self.update_progress
            )

            self.update_progress(
                "Loading selected evaluation dataset..."
            )

            evaluation_df = load_dataset(
                self.evaluation_file
            )

            # NOTE: normalize CH1/CH2/CH3 (or 'T1 (°C)' etc.) the same
            # way the live monitor path already does — without this,
            # picking a channel-named evaluation file fails with
            # "Evaluation dataset is missing: T1 T2 T3" even though
            # the data is really there under different headers.
            evaluation_df = normalize_live_columns(evaluation_df)

            missing_columns = [

                sensor

                for sensor in SENSORS

                if sensor not in evaluation_df.columns
            ]

            if missing_columns:

                raise ValueError(

                    "Evaluation dataset is missing:\n\n"

                    +

                    "\n".join(
                        missing_columns
                    )
                )

            self.update_progress(
                "T1: Running Random Forest and XGBoost..."
            )

            t1_result = evaluate_sensor(
                evaluation_df,
                "T1",
                t1_model
            )

            self.update_progress(
                "T2: Running Random Forest and XGBoost..."
            )

            t2_result = evaluate_sensor(
                evaluation_df,
                "T2",
                t2_model
            )

            self.update_progress(
                "T3: Running Random Forest and XGBoost..."
            )

            t3_result = evaluate_sensor(
                evaluation_df,
                "T3",
                t3_model
            )

            self.results = {

                "T1": {"model": t1_model, "result": t1_result},
                "T2": {"model": t2_model, "result": t2_result},
                "T3": {"model": t3_model, "result": t3_result}
            }

            for web_sensor, web_entry in self.results.items():

                web_model = web_entry["model"]

                WEB_RESULTS_STORE[web_sensor] = {
                    "rf_accuracy": round(float(web_model["rf_accuracy"]), 2),
                    "xgb_accuracy": round(float(web_model["xgb_accuracy"]), 2),
                    "rf_training_time": round(float(web_model["rf_training_time"]), 4),
                    "xgb_training_time": round(float(web_model["xgb_training_time"]), 4),
                    "readings_processed": int(len(web_entry["result"]["table"])),
                }

            self.update_progress(
                "Machine learning analysis complete \u2713"
            )

            if hasattr(self, "boot_bar"):

                self.boot_bar.set_progress(1.0)
                self.boot_percent_label.config(text="100%")

            self.root.after(500, self.show_dashboard)

        except Exception as error:

            messagebox.showerror(
                "Machine Learning Error",
                str(error)
            )

            self.show_file_selection()

    # ------------------------------------------------------------
    # LIVE PRISM MONITOR READER (for F.R.I.D.A.Y.)
    # ------------------------------------------------------------
    #
    # F.R.I.D.A.Y. calls this method (via a closure passed as
    # monitor_reader=) whenever the user asks a live/historical
    # question. It returns the full contents of the PRISM Monitor
    # sheet in the currently-detected Data Streamer workbook as a
    # list of dicts (one per data row, keyed by column name).
    #
    # No sheet detected / xlwings unavailable / sheet empty all
    # collapse to returning an empty list, which the bot uses to
    # tell the user live monitoring hasn't started yet.

    def _prism_monitor_sheet(self):
        """The 'PRISM Monitor' sheet (live workbook first, cached), or None."""

        if not XLWINGS_AVAILABLE:
            return None

        try:

            book = self._live_get_book()

            if book is not None:
                return book.sheets["PRISM Monitor"]

        except Exception:
            pass

        # fallback: any open workbook that already contains a "PRISM Monitor"
        # sheet — lets F.R.I.D.A.Y. answer even if live_file wasn't set
        # (e.g. across app restarts)
        try:

            for app in xw.apps:

                for book in app.books:

                    try:
                        return book.sheets["PRISM Monitor"]
                    except Exception:
                        continue

        except Exception:
            pass

        return None

    @staticmethod
    def _monitor_rows_to_dicts(headers, data_rows):

        result = []

        for row in data_rows:

            if not isinstance(row, list):
                continue

            if all((cell is None or str(cell).strip() == "") for cell in row):
                continue

            entry = {}

            for i, header in enumerate(headers):

                if header is None or i >= len(row):
                    continue

                entry[str(header)] = row[i]

            if entry:
                result.append(entry)

        return result

    def read_prism_monitor_rows(self):
        """Every row of the PRISM Monitor sheet (F.R.I.D.A.Y. uses this to
        answer questions about the live history). Reads the whole sheet,
        so internal code that only needs the latest values uses
        read_prism_monitor_tail() instead."""

        try:

            sheet = self._prism_monitor_sheet()

            if sheet is None:
                return []

            values = sheet.used_range.value

            if not values or not isinstance(values, list):
                return []

            if not isinstance(values[0], list):
                # single row (just headers, no data)
                return []

            return self._monitor_rows_to_dicts(list(values[0]), values[1:])

        except Exception as error:
            print(f"[read_prism_monitor_rows] {error}")
            return []

    def read_prism_monitor_tail(self, n=5):
        """Only the last `n` rows of the PRISM Monitor sheet: a few tiny COM
        reads, no matter how many rows the sheet has grown to."""

        try:

            sheet = self._prism_monitor_sheet()

            if sheet is None:
                return []

            columns = len(self.PRISM_MONITOR_HEADERS)

            try:
                last = sheet.range((1048576, 1)).end("up").row
            except Exception:
                last = sheet.used_range.last_cell.row

            if last < 2:
                return []

            first = max(2, last - int(n) + 1)

            headers = sheet.range((1, 1), (1, columns)).value
            values = sheet.range((first, 1), (last, columns)).value

            if values is None:
                return []

            if not isinstance(values, list):
                values = [[values]]
            elif values and not isinstance(values[0], list):
                values = [values]

            return self._monitor_rows_to_dicts(list(headers), values)

        except Exception as error:
            print(f"[read_prism_monitor_tail] {error}")
            return []

    def _make_nav_button(self, parent, key, icon, caption, command):

        wrapper = tk.Frame(parent, bg=THEME["bg_panel"])
        wrapper.pack(pady=(10, 0))

        size = 44
        badge_d = size - 8

        canvas = tk.Canvas(
            wrapper, width=size, height=size,
            bg=THEME["bg_panel"], highlightthickness=0, cursor="hand2"
        )
        canvas.pack()

        inactive_img, _ = build_glass_image(badge_d, badge_d, badge_d // 2, THEME["bg_card"], shadow=False)
        active_img = build_two_tone_disc(badge_d, THEME["accent"], THEME["accent2"])

        ring_id = canvas.create_oval(2, 2, size - 2, size - 2, outline=THEME["border"], width=2)

        if inactive_img is not None:
            badge_id = canvas.create_image(size / 2, size / 2, image=inactive_img)
        else:
            badge_id = canvas.create_oval(4, 4, size - 4, size - 4, fill=THEME["bg_card"], outline="")

        icon_id = canvas.create_text(
            size / 2, size / 2, text=icon, font=("Segoe UI Emoji", 15), fill=THEME["text"]
        )

        caption_label = tk.Label(
            wrapper, text=caption, font=("Arial", 7, "bold"),
            fg=THEME["text_dim"], bg=THEME["bg_panel"]
        )
        caption_label.pack(pady=(3, 0))

        def _on_click(event=None):
            command()

        canvas.bind("<Button-1>", _on_click)
        caption_label.bind("<Button-1>", _on_click)

        canvas.bind(
            "<Enter>",
            lambda e: canvas.itemconfig(ring_id, outline=THEME["accent"])
            if self.active_tab != key else None
        )

        canvas.bind(
            "<Leave>",
            lambda e: canvas.itemconfig(ring_id, outline=THEME["border"])
            if self.active_tab != key else None
        )

        self.nav_buttons[key] = {
            "canvas": canvas, "ring": ring_id, "badge": badge_id, "icon": icon_id,
            "caption": caption_label,
            "inactive_img": inactive_img, "active_img": active_img,
        }

        return wrapper

    def _refresh_nav_styles(self):

        for key, widgets in self.nav_buttons.items():

            canvas = widgets["canvas"]
            ring_id = widgets["ring"]
            badge_id = widgets["badge"]
            icon_id = widgets["icon"]
            caption = widgets["caption"]

            if key == self.active_tab:

                canvas.itemconfig(ring_id, outline=THEME["good"], width=3)

                if widgets["active_img"] is not None:
                    canvas.itemconfig(badge_id, image=widgets["active_img"])
                else:
                    canvas.itemconfig(badge_id, fill=THEME["accent"])

                canvas.itemconfig(icon_id, fill="#031018")
                animate_widget_colors(caption, THEME["bg_panel"], THEME["good"])

            else:

                canvas.itemconfig(ring_id, outline=THEME["border"], width=2)

                if widgets["inactive_img"] is not None:
                    canvas.itemconfig(badge_id, image=widgets["inactive_img"])
                else:
                    canvas.itemconfig(badge_id, fill=THEME["bg_card"])

                canvas.itemconfig(icon_id, fill=THEME["text"])
                animate_widget_colors(caption, THEME["bg_panel"], THEME["text_dim"])

    def show_tab(self, key):

        self.active_tab = key

        # every tab that is not on screen goes to sleep (see tab_is_hidden)
        for tab_key, tab_frame in self.tab_frames.items():
            try:
                tab_frame._prism_hidden = (tab_key != key)
            except Exception:
                pass

        self._refresh_nav_styles()

        frame = self.tab_frames.get(key)

        if frame is not None:

            frame.tkraise()
            self._slide_in_tab(frame)

        # deferred map widget creation: the first time the MAPS tab is
        # shown, after() gives Tkinter a moment to render the tab switch
        # before the tile download blocks briefly
        if key == "MAPS" and not getattr(self, "_maps_widget_ready", True):
            self.root.after(80, self._maps_ensure_widget)

    def _slide_in_tab(self, frame, steps=10, distance=0.035):

        if not frame.winfo_exists():
            return

        def _tick(i=0):

            if not frame.winfo_exists():
                return

            t = min(1.0, i / steps)
            relx = distance * (1 - ease_out_cubic(t))

            try:
                frame.place(relx=relx, rely=0, relwidth=1, relheight=1)
            except tk.TclError:
                return

            if i < steps:
                self.root.after(14, lambda: _tick(i + 1))
            else:
                frame.place(relx=0, rely=0, relwidth=1, relheight=1)

        _tick(0)

    # ============================================================
    # OVERVIEW TAB  (polished, reference-inspired)
    # ============================================================
    #
    # Redesigned to match the polished EV-dashboard aesthetic while
    # preserving every function of the previous Overview:
    #   - 3 per-sensor ring gauges (T1 / T2 / T3)
    #   - launchers for F.R.I.D.A.Y., Battery Pack, Arduino Bridge,
    #     ML Compare, live monitor, per-sensor tabs
    #   - sensor map preview panel
    #   - overall status readouts (avg confidence, alerts, fastest
    #     model, current concerns)
    #
    # Nothing outside this method changes. All routes and callbacks
    # are wired to the same targets they were before.

    OV_BG        = "#05090f"
    OV_PANEL     = "#0d1524"
    OV_CARD      = "#111c30"
    OV_CARD_ALT  = "#0d1729"
    OV_TEXT      = "#eaf4fb"
    OV_TEXT_DIM  = "#7e93ab"
    OV_BORDER    = "#1a2942"
    OV_ACCENT    = THEME["accent"]        # cyan-brand identity retained
    OV_ACCENT2   = THEME["accent2"]       # purple-brand identity retained
    OV_GOOD      = THEME["good"]

    def _greeting_for_hour(self):

        hour = int(time.strftime("%H"))

        if hour < 12:
            return "Good morning"

        if hour < 18:
            return "Good afternoon"

        return "Good evening"

    def _compute_overview_metrics(self):
        """Roll the results dict into the numbers the redesigned
        Overview shows in its header cards."""

        total_readings = 0
        fastest_wins = {"Random Forest": 0, "XGBoost": 0}
        confidences = []
        alert_count = 0
        worst_sensor = None
        worst_rank = -1
        severity_rank = {"CRITICAL": 3, "FAULT": 3, "WARNING": 2, "NORMAL": 1}

        for s in SENSORS:

            if s not in self.results:
                continue

            table = self.results[s]["result"]["table"]

            if len(table) == 0:
                continue

            total_readings += len(table)

            result = self.results[s]["result"]

            faster = (
                "Random Forest"
                if result["rf_prediction_time"] < result["xgb_prediction_time"]
                else "XGBoost"
            )
            fastest_wins[faster] += 1

            confidences.append(float(table["RF Confidence"].mean()))
            confidences.append(float(table["XGBoost Confidence"].mean()))

            majority_status = str(table["RF Status"].mode().iloc[0]).upper()
            rank = severity_rank.get(majority_status, 1)

            if status_color(majority_status) == THEME["bad"]:

                alert_count += int(
                    (table["RF Status"].apply(lambda v: status_color(v) == THEME["bad"])).sum()
                )

            if rank > worst_rank:
                worst_rank = rank
                worst_sensor = (s, majority_status)

        avg_conf = sum(confidences) / len(confidences) if confidences else 0.0
        fastest_label = (
            max(fastest_wins, key=fastest_wins.get)
            if any(fastest_wins.values())
            else "--"
        )

        systems_nominal = (worst_sensor is None) or status_color(worst_sensor[1]) == THEME["good"]

        return {
            "total_readings": total_readings,
            "avg_conf": avg_conf,
            "alert_count": alert_count,
            "fastest_label": fastest_label,
            "worst_sensor": worst_sensor,
            "systems_nominal": systems_nominal,
        }

    # ============================================================
    # OVERVIEW TAB  (redesigned to match the image 2 reference)
    # ============================================================
    #
    # Full-width, single-card home page. No greeting, no map, no
    # quick-access tiles, no control center grid — those all lived
    # inside a squeezed inner card before. The whole content area
    # now IS the dashboard.
    #
    # Layout (top -> bottom):
    #   1. Slim top strip: clock/date on left, F.R.I.D.A.Y. Active
    #      pill center, SYSTEM ONLINE + hottest-temp chip right.
    #   2. Middle band: 'Attention Needed' alert card on the left
    #      of three BIG semi-circular temperature speedometers
    #      (T1, T2, T3), each with a color-coded status chip.
    #   3. Bottom info strip: 5 wide chips showing Voltage /
    #      Current / Hottest Sensor / Battery State / AI Model.

    def create_overview_tab(self, parent):

        backdrop = GradientBackground(parent, top_hex=THEME["bg_panel"], bottom_hex=THEME["bg"])
        backdrop.place(relx=0, rely=0, relwidth=1, relheight=1)

        tab = backdrop.body
        tab_bg = tab["bg"]

        self.tab_frames["OVERVIEW"] = backdrop

        metrics = self._compute_overview_metrics()

        # ============================================================
        # TOP STRIP  —  time+date | F.R.I.D.A.Y. pill | status chips
        # ============================================================

        top_strip = tk.Frame(tab, bg=tab_bg, height=60)
        top_strip.pack(fill="x", padx=28, pady=(18, 14))
        top_strip.pack_propagate(False)

        # ---- LEFT: clock + date ----
        left_zone = tk.Frame(top_strip, bg=tab_bg)
        left_zone.pack(side="left", fill="y")

        self.overview_clock_label = tk.Label(
            left_zone, text="",
            font=("Consolas", 14, "bold"),
            fg=THEME["text"], bg=tab_bg,
        )
        self.overview_clock_label.pack(anchor="w", pady=(8, 0))

        self._tick_overview_clock()

        # ---- CENTER: F.R.I.D.A.Y. Active pill (clickable) ----
        friday_pill = GlassPanel(
            top_strip, fill_hex=THEME["bg_card"], radius=22,
            border_hex=None, shadow=False,
        )
        friday_pill.place(relx=0.5, rely=0.5, anchor="center")

        friday_inner = tk.Frame(friday_pill.content, bg=THEME["bg_card"], cursor="hand2")
        friday_inner.pack(padx=14, pady=8)

        tk.Label(
            friday_inner, text="\U0001f9e0", font=("Arial", 13),
            bg=THEME["bg_card"],
        ).pack(side="left", padx=(0, 8))

        tk.Label(
            friday_inner, text="F.R.I.D.A.Y. Active",
            font=("Arial", 11, "bold"),
            fg=THEME["text"], bg=THEME["bg_card"],
        ).pack(side="left")

        friday_inner.bind(
            "<Button-1>",
            lambda e: FridayWindow(
                self.root, self.results,
                live_results_getter=lambda: self.live_latest,
                monitor_reader=self.read_prism_monitor_rows,
            ),
        )
        for child in friday_inner.winfo_children():
            child.bind(
                "<Button-1>",
                lambda e: FridayWindow(
                    self.root, self.results,
                    live_results_getter=lambda: self.live_latest,
                    monitor_reader=self.read_prism_monitor_rows,
                ),
            )

        friday_pill.autosize()

        # ---- RIGHT: SYSTEM ONLINE + avg-temp chip ----
        right_zone = tk.Frame(top_strip, bg=tab_bg)
        right_zone.pack(side="right", fill="y")

        # avg temp chip on far right
        avg_temp = 0.0
        temp_samples = []
        for s in SENSORS:
            if s in self.results:
                temps = self.results[s]["result"]["temperatures"]
                if len(temps) > 0:
                    temp_samples.append(float(temps.mean()))
        if temp_samples:
            avg_temp = sum(temp_samples) / len(temp_samples)

        avg_chip = GlassPanel(
            right_zone, fill_hex=THEME["bg_card"], radius=22,
            border_hex=None, shadow=False,
        )
        avg_chip.pack(side="right", padx=(10, 0))

        avg_chip_inner = tk.Frame(avg_chip.content, bg=THEME["bg_card"])
        avg_chip_inner.pack(padx=12, pady=8)

        tk.Label(
            avg_chip_inner, text="\U0001f321\ufe0f",
            font=("Arial", 12), bg=THEME["bg_card"],
        ).pack(side="left", padx=(0, 6))

        tk.Label(
            avg_chip_inner, text=f"{avg_temp:.1f}\u00b0C avg",
            font=("Arial", 10, "bold"),
            fg=THEME["text"], bg=THEME["bg_card"],
        ).pack(side="left")

        avg_chip.autosize()

        # SYSTEM ONLINE indicator
        online_row = tk.Frame(right_zone, bg=tab_bg)
        online_row.pack(side="right", padx=(0, 12), pady=(10, 0))

        PulseDot(online_row, color=THEME["good"]).pack(side="left", padx=(0, 6))

        tk.Label(
            online_row, text="SYSTEM ONLINE",
            font=("Consolas", 10, "bold"),
            fg=THEME["good"], bg=tab_bg,
        ).pack(side="left")

        # ============================================================
        # MIDDLE BAND  —  3 full-circle speedometers (no alert card)
        # ============================================================

        middle = tk.Frame(tab, bg=tab_bg)
        middle.pack(fill="both", expand=True, padx=28, pady=(0, 14))

        # ---- three big full-circle gauges (fill entire width) ----
        gauges_row = tk.Frame(middle, bg=tab_bg)
        gauges_row.pack(fill="both", expand=True)

        # make the single row of gauges expand vertically
        gauges_row.grid_rowconfigure(0, weight=1)

        self.overview_rings = {}

        sensor_specs = [
            ("T1", 0),
            ("T2", 1),
            ("T3", 2),
        ]

        for sensor, col in sensor_specs:

            gauges_row.grid_columnconfigure(col, weight=1, uniform="g")

            slot = tk.Frame(gauges_row, bg=tab_bg)
            slot.grid(row=0, column=col, sticky="nsew", padx=8)

            ring = TempSpeedoGauge(
                slot,
                size=220,
                sensor_name=sensor,
            )
            # pack instead of place so it always shows regardless of
            # whether the parent slot has a computed size yet
            ring.pack(expand=True)

            self.overview_rings[sensor] = ring

            def _open_tab(s=sensor):
                self.show_tab(s)

            slot.bind("<Button-1>", lambda e, o=_open_tab: o())

        # ============================================================
        # BOTTOM NAVIGATION TILES  —  card-style tiles (image 1 look)
        # ============================================================

        # Taller card-style tiles with icon on top and title + subtitle
        # below, matching the CONTROL CENTER reference. Height locked
        # to 100px so the tiles feel substantial without eating too
        # much space from the gauges above.
        nav_strip = tk.Frame(tab, bg=tab_bg, height=110)
        nav_strip.pack(fill="x", padx=28, pady=(0, 16))
        nav_strip.pack_propagate(False)

        # 8 navigation tiles. Icon uses its own accent color so the
        # emoji glyph is clearly visible (Segoe UI Emoji renders as
        # dark by default). Title in white, subtitle in accent.
        nav_tile_defs = [
            ("\U0001f321\ufe0f", "Sensor T1",     "NORMAL",             THEME["good"],
             lambda: self.show_tab("T1")),
            ("\U0001f321\ufe0f", "Sensor T2",     "View detail",        THEME["accent"],
             lambda: self.show_tab("T2")),
            ("\U0001f321\ufe0f", "Sensor T3",     "View detail",        THEME["accent2"],
             lambda: self.show_tab("T3")),
            ("\u2699\ufe0f",     "ML Compare",    "RF vs XGBoost",      THEME["accent"],
             lambda: self.show_tab("COMPARE")),
            ("\U0001f50c",       "Arduino Bridge","Live Data Streamer", THEME["good"],
             lambda: self.show_tab("LIVE")),
            ("\U0001f4cd",       "Maps",          "GPS + safe range",   THEME["accent2"],
             lambda: self.show_tab("MAPS")),
            ("\U0001f9e0",       "F.R.I.D.A.Y.",  "Ask a question",     THEME["accent2"],
             lambda: FridayWindow(
                self.root, self.results,
                live_results_getter=lambda: self.live_latest,
                monitor_reader=self.read_prism_monitor_rows,
             )),
            ("\U0001f50b",       "Battery Pack",  "Sensor topology",    THEME["good"],
             lambda: BatteryPackWindow(self.root, self.results)),
        ]

        def _flash_tile(tile_frame, accent_color):
            """Quick press animation: card flashes bright, then
            fades back to normal. Purely cosmetic feedback."""

            try:
                original_bg = tile_frame.cget("bg")
            except Exception:
                original_bg = THEME["bg_card"]

            def _step(i=0, steps=6):

                if not tile_frame.winfo_exists():
                    return

                t = i / steps
                bg = blend_hex(accent_color, original_bg, t)

                try:
                    tile_frame.config(bg=bg)
                    for child in tile_frame.winfo_children():
                        try:
                            child.config(bg=bg)
                            for gc in child.winfo_children():
                                try:
                                    gc.config(bg=bg)
                                except tk.TclError:
                                    pass
                        except tk.TclError:
                            pass
                except tk.TclError:
                    return

                if i < steps:
                    tile_frame.after(28, lambda: _step(i + 1, steps))

            _step(0)

        for i, (icon, title, subtitle, accent, cmd) in enumerate(nav_tile_defs):

            nav_strip.grid_columnconfigure(i, weight=1, uniform="nav")
            nav_strip.grid_rowconfigure(0, weight=1)

            # plain Frame tile (no GlassPanel — its shadow inflates
            # the actual size). Card-style padding gives image 1's
            # roomy feel.
            tile = tk.Frame(nav_strip, bg=THEME["bg_card"], cursor="hand2")
            tile.grid(row=0, column=i, sticky="nsew", padx=4, pady=2)

            # content padded from the top-left corner like image 1
            content = tk.Frame(tile, bg=THEME["bg_card"])
            content.pack(fill="both", expand=True, padx=10, pady=8)

            # icon (bright accent color, top-left)
            tk.Label(
                content, text=icon,
                font=("Segoe UI Emoji", 14),
                fg=accent, bg=THEME["bg_card"],
            ).pack(anchor="w")

            # title (white, bold)
            tk.Label(
                content, text=title,
                font=("Arial", 10, "bold"),
                fg=THEME["text"], bg=THEME["bg_card"],
            ).pack(anchor="w", pady=(4, 0))

            # subtitle (accent color, smaller)
            tk.Label(
                content, text=subtitle,
                font=("Arial", 8),
                fg=accent, bg=THEME["bg_card"],
            ).pack(anchor="w")

            # bind clicks on the tile + all descendants; each
            # triggers a short press animation then runs the command
            def _handle_click(event=None, t=tile, a=accent, c=cmd):
                _flash_tile(t, a)
                t.after(80, c)

            for widget in (tile, content):
                widget.bind("<Button-1>", _handle_click)

            for child in content.winfo_children():
                child.bind("<Button-1>", _handle_click)

        # kick off ring population after layout
        self.root.after(50, self._populate_overview_rings)

    def _overview_battery_state_color(self, state_text):

        s = str(state_text).upper()

        if s in ("FULL", "HIGH"):
            return THEME["good"]
        if s == "MEDIUM":
            return THEME["accent"]
        if s == "LOW":
            return THEME["warn"]
        if s in ("VERY LOW", "CRITICAL"):
            return THEME["bad"]
        return THEME["text_dim"]

    def _tick_overview_clock(self):

        label = getattr(self, "overview_clock_label", None)

        if label is None or not label.winfo_exists():
            return

        label.config(text=time.strftime("%I:%M %p  \u00b7  %d %B %Y"))

        self.root.after(1000, self._tick_overview_clock)

    def _populate_overview_rings(self):

        for sensor, ring in getattr(self, "overview_rings", {}).items():

            if sensor not in self.results:
                continue

            table = self.results[sensor]["result"]["table"]

            if len(table) == 0:
                continue

            majority_status = table["RF Status"].mode().iloc[0]
            avg_temperature = float(table["Temperature"].mean())

            ring.set_value(avg_temperature, str(majority_status).upper())

    def create_sensor_tab(self, parent, sensor):

        backdrop = GradientBackground(parent, top_hex=THEME["bg_panel"], bottom_hex=THEME["bg"])
        backdrop.place(relx=0, rely=0, relwidth=1, relheight=1)

        tab = backdrop.body
        tab_bg = tab["bg"]

        self.tab_frames[sensor] = backdrop

        model = self.results[sensor]["model"]
        result = self.results[sensor]["result"]
        table = result["table"]

        header_row = tk.Frame(tab, bg=tab_bg)
        header_row.pack(fill="x", padx=35, pady=(14, 6))

        tk.Label(
            header_row,
            text=f"\U0001f321\ufe0f  THERMAL SENSOR : {sensor}",
            font=("Arial", 22, "bold"),
            fg=THEME["text"],
            bg=tab_bg
        ).pack(side="left")

        readings_count = len(table)

        tk.Label(
            header_row,
            text=f"{readings_count} READINGS PROCESSED",
            font=("Arial", 10, "bold"),
            fg=THEME["text_dim"],
            bg=tab_bg
        ).pack(side="right")

        hero_outer, hero_inner = make_scrollable_region(tab, tab_bg, height=330)
        hero_outer.pack(fill="x", padx=35, pady=(0, 4))

        if readings_count > 0:

            rf_majority_status = table["RF Status"].mode().iloc[0]
            xgb_majority_status = table["XGBoost Status"].mode().iloc[0]

        else:

            rf_majority_status = "--"
            xgb_majority_status = "--"

        rf_flow_color = status_color(rf_majority_status)
        xgb_flow_color = status_color(xgb_majority_status)

        flow_card = GlassPanel(
            hero_inner,
            fill_hex=THEME["bg_card"],
            radius=20,
            border_hex=THEME["border"]
        )

        flow_card.pack(fill="x", pady=(0, 8))

        flow = PowerFlowDiagram(
            flow_card.content,
            width=1180,
            height=240,
            bg=THEME["bg_card"],
            compact=True
        )

        flow.pack(padx=6, pady=6)

        flow.set_diagram(
            nodes=[
                {"x_ratio": 0.06, "y_ratio": 0.5, "r": 24, "icon": "\U0001f321\ufe0f",
                 "color": THEME["accent"], "label": f"SENSOR {sensor}", "sublabel": ""},

                {"x_ratio": 0.46, "y_ratio": 0.30, "r": 20, "icon": "\U0001f333",
                 "color": THEME["accent"], "label": "RANDOM FOREST", "sublabel": ""},

                {"x_ratio": 0.46, "y_ratio": 0.70, "r": 20, "icon": "\U0001f680",
                 "color": THEME["accent2"], "label": "XGBOOST", "sublabel": ""},

                {"x_ratio": 0.92, "y_ratio": 0.30, "r": 22, "icon": "\u2713",
                 "color": rf_flow_color, "label": "RF OUTPUT",
                 "sublabel": str(rf_majority_status).upper()},

                {"x_ratio": 0.92, "y_ratio": 0.70, "r": 22, "icon": "\u2713",
                 "color": xgb_flow_color, "label": "XGB OUTPUT",
                 "sublabel": str(xgb_majority_status).upper()},
            ],
            edges=[
                {"a": 0, "b": 1, "color": THEME["accent"], "flow": 0.7, "bow": -20},
                {"a": 1, "b": 3, "color": rf_flow_color, "flow": 0.7, "bow": -12},

                {"a": 0, "b": 2, "color": THEME["accent2"], "flow": 0.7, "bow": 20},
                {"a": 2, "b": 4, "color": xgb_flow_color, "flow": 0.7, "bow": 12},
            ]
        )

        flow.start()

        flow_card.autosize()

        readout_card = GlassPanel(
            hero_inner,
            fill_hex=THEME["bg_card"],
            radius=16,
            border_hex=THEME["border"],
            shadow=False
        )

        readout_card.pack(fill="x", pady=4)

        rf_readout = HudReadout(
            readout_card.content, width=1140, height=88,
            icon="\U0001f333", name=f"RANDOM FOREST \u00b7 TEST ACCURACY \u00b7 trained in {model['rf_training_time']:.3f}s",
            accent=THEME["accent"]
        )

        rf_readout.pack(fill="x", pady=(10, 4))
        rf_readout.set_value(model["rf_accuracy"])

        tk.Frame(readout_card.content, bg=THEME["border"], height=1).pack(fill="x", padx=6, pady=6)

        xgb_readout = HudReadout(
            readout_card.content, width=1140, height=88,
            icon="\U0001f680", name=f"XGBOOST \u00b7 TEST ACCURACY \u00b7 trained in {model['xgb_training_time']:.3f}s",
            accent=THEME["accent2"]
        )

        xgb_readout.pack(fill="x", pady=(4, 10))
        xgb_readout.set_value(model["xgb_accuracy"])

        readout_card.autosize()

        if readings_count > 0:

            temps = table["Temperature"]

            stats_row = tk.Frame(hero_inner, bg=tab_bg)
            stats_row.pack(fill="x", pady=6)

            stat_defs = [
                ("MIN TEMP", float(temps.min()), " \u00b0C", 1),
                ("MAX TEMP", float(temps.max()), " \u00b0C", 1),
                ("AVG TEMP", float(temps.mean()), " \u00b0C", 1),
                ("AVG RF CONF.", float(table["RF Confidence"].mean()), "%", 1),
                ("AVG XGB CONF.", float(table["XGBoost Confidence"].mean()), "%", 1),
            ]

            for stat_label, stat_value, suffix, decimals in stat_defs:

                chip = GlassPanel(
                    stats_row,
                    fill_hex=THEME["bg_card_alt"],
                    radius=14,
                    border_hex=THEME["border"],
                    shadow=False
                )

                chip.pack(side="left", expand=True, fill="both", padx=4)

                tk.Label(
                    chip.content,
                    text=stat_label,
                    font=("Arial", 8, "bold"),
                    fg=THEME["text_dim"],
                    bg=THEME["bg_card_alt"]
                ).pack(pady=(10, 0))

                final_text = f"{stat_value:.{decimals}f}{suffix}"

                value_label = tk.Label(
                    chip.content,
                    text=final_text,
                    font=("Consolas", 13, "bold"),
                    fg=THEME["accent"],
                    bg=THEME["bg_card_alt"]
                )

                value_label.pack(pady=(0, 10))

                chip.autosize()

                value_label.config(text=f"0.0{suffix}")
                def _make_updater(lbl=value_label, suf=suffix, dec=decimals):

                    def _apply(v):
                        lbl.config(text=f"{v:.{dec}f}{suf}")

                    return _apply

                animate_value(value_label, 0, stat_value, _make_updater(), duration_ms=700, steps=30)

        table_frame = GlassPanel(
            tab,
            fill_hex=THEME["bg_card_alt"],
            radius=16,
            border_hex=THEME["border"]
        )

        table_frame.pack(fill="both", expand=True, padx=35, pady=(6, 12))

        table_inner = table_frame.content

        columns = (
            "Temperature",
            "RF Status",
            "RF Confidence",
            "XGBoost Status",
            "XGBoost Confidence"
        )

        style_name = f"{sensor}.Treeview"

        style = ttk.Style()

        style.configure(
            style_name,
            background=THEME["bg_card_alt"],
            fieldbackground=THEME["bg_card_alt"],
            foreground=THEME["text"],
            rowheight=38,
            borderwidth=0,
            font=("Consolas", 12)
        )

        style.configure(
            f"{style_name}.Heading",
            background=THEME["bg_panel"],
            foreground=THEME["accent"],
            font=("Arial", 12, "bold"),
            borderwidth=0
        )

        style.map(
            style_name,
            background=[("selected", THEME["accent_dim"])]
        )

        tree = ttk.Treeview(
            table_inner,
            columns=columns,
            show="headings",
            style=style_name
        )

        for column in columns:

            tree.heading(column, text=column)
            tree.column(column, width=210, anchor="center")

        stripe_hex = "#%02x%02x%02x" % _shade(_hex_to_rgb(THEME["bg_card_alt"]), 10)

        for status_key, status_color_hex in (
            ("good", THEME["good"]), ("warn", THEME["warn"]),
            ("bad", THEME["bad"]), ("neutral", THEME["text"]),
        ):

            tree.tag_configure(f"{status_key}_even", foreground=status_color_hex, background=THEME["bg_card_alt"])
            tree.tag_configure(f"{status_key}_odd", foreground=status_color_hex, background=stripe_hex)

        scrollbar = ttk.Scrollbar(
            table_inner,
            orient="vertical",
            command=tree.yview
        )

        tree.configure(yscrollcommand=scrollbar.set)

        tree.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        def tag_for(status_text):

            color = status_color(status_text)

            if color == THEME["good"]:
                return "good"

            if color == THEME["warn"]:
                return "warn"

            if color == THEME["bad"]:
                return "bad"

            return "neutral"

        for row_index, (_, row) in enumerate(table.iterrows()):

            parity = "even" if row_index % 2 == 0 else "odd"
            row_tag = f"{tag_for(row['RF Status'])}_{parity}"

            tree.insert(
                "",
                tk.END,
                values=(
                    f"{row['Temperature']:.2f} \u00b0C",
                    str(row["RF Status"]).upper(),
                    f"{row['RF Confidence']:.2f}%",
                    str(row["XGBoost Status"]).upper(),
                    f"{row['XGBoost Confidence']:.2f}%"
                ),
                tags=(row_tag,)
            )

    def create_ml_comparison_tab(self, parent):

        backdrop = GradientBackground(parent, top_hex=THEME["bg_panel"], bottom_hex=THEME["bg"])
        backdrop.place(relx=0, rely=0, relwidth=1, relheight=1)

        outer_tab = backdrop.body
        outer_bg = outer_tab["bg"]

        self.tab_frames["COMPARE"] = backdrop

        scroll_outer, tab = make_scrollable_region(outer_tab, outer_bg, height=None)
        scroll_outer.pack(fill="both", expand=True)

        tab_bg = tab["bg"]

        tk.Label(
            tab,
            text="\u2699 LIVE MACHINE LEARNING COMPARISON",
            font=("Arial", 22, "bold"),
            fg=THEME["accent"],
            bg=tab_bg
        ).pack(pady=(20, 4))

        tk.Label(
            tab,
            text="The same temperature is independently processed by Random Forest and XGBoost",
            font=("Arial", 11),
            fg=THEME["text_dim"],
            bg=tab_bg
        ).pack(pady=(0, 14))

        control = GlassPanel(
            tab,
            fill_hex=THEME["bg_panel"],
            radius=16,
            border_hex=THEME["border"],
            shadow=False
        )

        control.pack(fill="x", padx=45, pady=8)

        tk.Label(
            control.content,
            text="SELECT SENSOR:",
            font=("Arial", 11, "bold"),
            fg=THEME["text"],
            bg=THEME["bg_panel"]
        ).grid(row=0, column=0, padx=18, pady=14)

        sensor_var = tk.StringVar(value="T1")

        sensor_combo = ttk.Combobox(
            control.content,
            textvariable=sensor_var,
            values=SENSORS,
            state="readonly",
            width=10
        )

        sensor_combo.grid(row=0, column=1, padx=10)

        tk.Label(
            control.content,
            text="SELECT TEMPERATURE:",
            font=("Arial", 11, "bold"),
            fg=THEME["text"],
            bg=THEME["bg_panel"]
        ).grid(row=0, column=2, padx=(45, 10))

        reading_var = tk.StringVar()

        reading_combo = ttk.Combobox(
            control.content,
            textvariable=reading_var,
            state="readonly",
            width=25
        )

        reading_combo.grid(row=0, column=3, padx=10)

        control.autosize()

        flow_card = GlassPanel(
            tab,
            fill_hex=THEME["bg_card"],
            radius=20,
            border_hex=THEME["border"]
        )

        flow_card.pack(fill="x", padx=45, pady=(0, 12))

        power_flow = PowerFlowDiagram(
            flow_card.content,
            width=1180,
            height=460,
            bg=THEME["bg_card"]
        )

        power_flow.pack(padx=6, pady=6)

        power_flow.set_diagram(
            nodes=[
                {"x_ratio": 0.06, "y_ratio": 0.5, "r": 32, "icon": "\U0001f321\ufe0f",
                 "color": THEME["accent"], "label": "TEMP INPUT", "sublabel": "--"},

                {"x_ratio": 0.46, "y_ratio": 0.18, "r": 29, "icon": "\U0001f333",
                 "color": THEME["accent"], "label": "RANDOM FOREST", "sublabel": "--"},

                {"x_ratio": 0.46, "y_ratio": 0.80, "r": 29, "icon": "\U0001f680",
                 "color": THEME["accent2"], "label": "XGBOOST", "sublabel": "--"},

                {"x_ratio": 0.92, "y_ratio": 0.18, "r": 28, "icon": "\u2713",
                 "color": THEME["accent"], "label": "RF STATUS", "sublabel": "--"},

                {"x_ratio": 0.92, "y_ratio": 0.80, "r": 28, "icon": "\u2713",
                 "color": THEME["accent2"], "label": "XGB STATUS", "sublabel": "--"},
            ],
            edges=[
                {"a": 0, "b": 1, "color": THEME["accent"], "flow": 0, "bow": -16},
                {"a": 1, "b": 3, "color": THEME["accent"], "flow": 0, "bow": -16},

                {"a": 0, "b": 2, "color": THEME["accent2"], "flow": 0, "bow": 16},
                {"a": 2, "b": 4, "color": THEME["accent2"], "flow": 0, "bow": 16},
            ]
        )

        power_flow.start()

        flow_card.autosize()

        main_frame = tk.Frame(tab, bg=tab_bg)
        main_frame.pack(fill="both", expand=True, padx=45, pady=14)

        rf_frame = GlassPanel(
            main_frame,
            fill_hex=THEME["bg_card"],
            radius=18,
            border_hex=THEME["accent"]
        )

        rf_frame.pack(side="left", fill="both", expand=True, padx=(0, 10))

        tk.Label(
            rf_frame.content,
            text="\U0001f333 RANDOM FOREST",
            font=("Arial", 18, "bold"),
            fg=THEME["accent"],
            bg=THEME["bg_card"]
        ).pack(pady=14)

        rf_gauge = RingGauge(rf_frame.content, size=190, label="CONFIDENCE", icon="\U0001f333", accent=THEME["accent"])
        rf_gauge.pack(pady=4)

        rf_input_label = tk.Label(
            rf_frame.content,
            text="Input Temperature: --",
            font=("Arial", 13, "bold"),
            fg=THEME["text"],
            bg=THEME["bg_card"]
        )

        rf_input_label.pack(pady=4)

        rf_tree_label = tk.Label(
            rf_frame.content,
            text="Decision Trees: --",
            font=("Arial", 10),
            fg=THEME["text_dim"],
            bg=THEME["bg_card"]
        )

        rf_tree_label.pack(pady=2)

        tk.Label(
            rf_frame.content,
            text="ACTUAL TREE VOTING",
            font=("Arial", 11, "bold"),
            fg=THEME["warn"],
            bg=THEME["bg_card"]
        ).pack(pady=(14, 6))

        rf_meters_frame = tk.Frame(rf_frame.content, bg=THEME["bg_card"])
        rf_meters_frame.pack(padx=20, pady=4, fill="x")

        rf_status_label = tk.Label(
            rf_frame.content,
            text="FINAL STATUS: --",
            font=("Arial", 16, "bold"),
            fg=THEME["good"],
            bg=THEME["bg_card"]
        )

        rf_status_label.pack(pady=(14, 4))

        rf_time_label = tk.Label(
            rf_frame.content,
            text="Time: --",
            font=("Consolas", 11, "bold"),
            fg=THEME["text_dim"],
            bg=THEME["bg_card"]
        )

        rf_time_label.pack(pady=(0, 14))

        xgb_frame = GlassPanel(
            main_frame,
            fill_hex=THEME["bg_card"],
            radius=18,
            border_hex=THEME["accent2"]
        )

        xgb_frame.pack(side="right", fill="both", expand=True, padx=(10, 0))

        tk.Label(
            xgb_frame.content,
            text="\U0001f680 XGBOOST",
            font=("Arial", 18, "bold"),
            fg=THEME["accent2"],
            bg=THEME["bg_card"]
        ).pack(pady=14)

        xgb_gauge = RingGauge(xgb_frame.content, size=190, label="CONFIDENCE", icon="\U0001f680", accent=THEME["accent2"])
        xgb_gauge.pack(pady=4)

        xgb_input_label = tk.Label(
            xgb_frame.content,
            text="Input Temperature: --",
            font=("Arial", 13, "bold"),
            fg=THEME["text"],
            bg=THEME["bg_card"]
        )

        xgb_input_label.pack(pady=4)

        xgb_tree_label = tk.Label(
            xgb_frame.content,
            text="Boosting Trees: --",
            font=("Arial", 10),
            fg=THEME["text_dim"],
            bg=THEME["bg_card"]
        )

        xgb_tree_label.pack(pady=2)

        tk.Label(
            xgb_frame.content,
            text="FINAL PROBABILITY DISTRIBUTION",
            font=("Arial", 11, "bold"),
            fg=THEME["warn"],
            bg=THEME["bg_card"]
        ).pack(pady=(14, 6))

        xgb_meters_frame = tk.Frame(xgb_frame.content, bg=THEME["bg_card"])
        xgb_meters_frame.pack(padx=20, pady=4, fill="x")

        xgb_status_label = tk.Label(
            xgb_frame.content,
            text="FINAL STATUS: --",
            font=("Arial", 16, "bold"),
            fg=THEME["good"],
            bg=THEME["bg_card"]
        )

        xgb_status_label.pack(pady=(14, 4))

        xgb_time_label = tk.Label(
            xgb_frame.content,
            text="Time: --",
            font=("Consolas", 11, "bold"),
            fg=THEME["text_dim"],
            bg=THEME["bg_card"]
        )

        xgb_time_label.pack(pady=(0, 14))

        race_card = GlassPanel(
            tab,
            fill_hex=THEME["bg_panel"],
            radius=16,
            border_hex=THEME["border"],
            shadow=False
        )

        race_card.pack(fill="x", padx=45, pady=(0, 14))

        race_frame = race_card.content

        faster_label = tk.Label(
            race_frame,
            text="\u26a1 FASTER MODEL: --",
            font=("Arial", 15, "bold"),
            fg=THEME["good"],
            bg=THEME["bg_panel"]
        )

        faster_label.pack(pady=(10, 6))

        race_row = tk.Frame(race_frame, bg=THEME["bg_panel"])
        race_row.pack(fill="x")

        tk.Label(
            race_row, text="RF", font=("Arial", 9, "bold"),
            fg=THEME["accent"], bg=THEME["bg_panel"], width=5
        ).pack(side="left")

        rf_race_bar = BarMeter(race_row, width=560, height=16, color=THEME["accent"])
        rf_race_bar.pack(side="left", padx=8)

        race_row2 = tk.Frame(race_frame, bg=THEME["bg_panel"])
        race_row2.pack(fill="x", pady=(4, 10))

        tk.Label(
            race_row2, text="XGB", font=("Arial", 9, "bold"),
            fg=THEME["accent2"], bg=THEME["bg_panel"], width=5
        ).pack(side="left")

        xgb_race_bar = BarMeter(race_row2, width=560, height=16, color=THEME["accent2"])
        xgb_race_bar.pack(side="left", padx=8)

        race_card.autosize()

        tk.Label(
            tab,
            text="\U0001f9ed LIVE DECISION PATH",
            font=("Arial", 16, "bold"),
            fg=THEME["accent"],
            bg=tab_bg
        ).pack(pady=(6, 10))

        decision_card = GlassPanel(
            tab,
            fill_hex=THEME["bg_card_alt"],
            radius=18,
            border_hex=THEME["border"]
        )

        decision_card.pack(fill="x", padx=45, pady=(0, 26))

        decision_intro = tk.Label(
            decision_card.content,
            text="How each model got from this exact temperature to its final answer:",
            font=("Arial", 10, "bold"),
            fg=THEME["text_dim"],
            bg=THEME["bg_card_alt"]
        )

        decision_intro.pack(anchor="w", padx=18, pady=(16, 8))

        decision_steps_container = tk.Frame(decision_card.content, bg=THEME["bg_card_alt"])
        decision_steps_container.pack(fill="x", padx=18, pady=(0, 18))

        STEP_COLORS = [THEME["accent"], THEME["accent2"], THEME["warn"], THEME["good"], THEME["bad"], THEME["accent"]]

        def render_decision_steps(steps):

            for widget in decision_steps_container.winfo_children():
                widget.destroy()

            for i, step_text in enumerate(steps):

                color = STEP_COLORS[i % len(STEP_COLORS)]

                step_row = GlassPanel(
                    decision_steps_container, fill_hex=THEME["bg_card"],
                    radius=12, border_hex=color, shadow=False
                )

                step_row.pack(fill="x", pady=4)

                inner = tk.Frame(step_row.content, bg=THEME["bg_card"])
                inner.pack(fill="x", padx=4, pady=4)

                badge = tk.Canvas(
                    inner, width=30, height=30, bg=THEME["bg_card"], highlightthickness=0
                )

                badge.pack(side="left", padx=(2, 12), pady=2)

                badge.create_oval(2, 2, 28, 28, fill=color, outline="")
                badge.create_text(
                    15, 15, text=str(i + 1), fill="#031018", font=("Arial", 12, "bold")
                )

                tk.Label(
                    inner, text=step_text, font=("Consolas", 10),
                    fg=THEME["text"], bg=THEME["bg_card"], justify="left",
                    anchor="w", wraplength=1000
                ).pack(side="left", fill="x", expand=True, pady=2)

                step_row.autosize(extra=4)

            decision_card.autosize()

        render_decision_steps(["Select a sensor and temperature above to see the reasoning steps."])

        decision_card.autosize()

        rf_meter_widgets = {}
        xgb_meter_widgets = {}

        def rebuild_meters(classes):

            for widget in rf_meters_frame.winfo_children():
                widget.destroy()

            for widget in xgb_meters_frame.winfo_children():
                widget.destroy()

            rf_meter_widgets.clear()
            xgb_meter_widgets.clear()

            for class_name in classes:

                row = tk.Frame(rf_meters_frame, bg=THEME["bg_card"])
                row.pack(fill="x", pady=2)

                tk.Label(
                    row, text=str(class_name).upper()[:14],
                    font=("Consolas", 9, "bold"),
                    fg=THEME["text_dim"], bg=THEME["bg_card"], width=14, anchor="w"
                ).pack(side="left")

                meter = BarMeter(row, width=190, height=16, color=THEME["accent"])
                meter.pack(side="left")

                rf_meter_widgets[class_name] = meter

                row2 = tk.Frame(xgb_meters_frame, bg=THEME["bg_card"])
                row2.pack(fill="x", pady=2)

                tk.Label(
                    row2, text=str(class_name).upper()[:14],
                    font=("Consolas", 9, "bold"),
                    fg=THEME["text_dim"], bg=THEME["bg_card"], width=14, anchor="w"
                ).pack(side="left")

                meter2 = BarMeter(row2, width=190, height=16, color=THEME["accent2"])
                meter2.pack(side="left")

                xgb_meter_widgets[class_name] = meter2

        def update_readings(event=None):

            sensor = sensor_var.get()

            temperatures = self.results[sensor]["result"]["temperatures"]

            values = []

            for index, temperature in enumerate(temperatures):

                values.append(f"{index} | {temperature:.2f} \u00b0C")

            reading_combo["values"] = values

            classes = self.results[sensor]["model"]["classes"]
            rebuild_meters(classes)

            if values:

                reading_combo.current(0)
                update_ml_display()

        def update_ml_display(event=None):

            if not reading_var.get():
                return

            sensor = sensor_var.get()

            index = int(reading_var.get().split("|")[0].strip())

            temperature = self.results[sensor]["result"]["temperatures"].iloc[index]

            model_data = self.results[sensor]["model"]

            classes = model_data["classes"]

            sample = pd.DataFrame({sensor: [temperature]})

            rf_start = time.perf_counter()

            tree_predictions = []

            for tree in model_data["rf_model"].estimators_:

                prediction = tree.predict(sample)[0]
                tree_predictions.append(int(prediction))

            rf_probability = model_data["rf_model"].predict_proba(sample)[0]

            rf_time = (time.perf_counter() - rf_start) * 1000

            vote_counts = np.bincount(tree_predictions, minlength=len(classes))

            rf_prediction = int(np.argmax(rf_probability))
            rf_status = classes[rf_prediction]
            rf_confidence = np.max(rf_probability) * 100

            xgb_start = time.perf_counter()

            xgb_probability = model_data["xgb_model"].predict_proba(sample)[0]

            xgb_time = (time.perf_counter() - xgb_start) * 1000

            xgb_prediction = int(np.argmax(xgb_probability))
            xgb_status = classes[xgb_prediction]
            xgb_confidence = np.max(xgb_probability) * 100

            rf_input_label.config(text=f"Input Temperature: {temperature:.2f} \u00b0C")

            rf_tree_label.config(
                text=f"Decision Trees: {len(model_data['rf_model'].estimators_)}"
            )

            total_votes = max(1, int(vote_counts.sum()))

            for class_index, class_name in enumerate(classes):

                votes = vote_counts[class_index]
                percent = (votes / total_votes) * 100

                if class_name in rf_meter_widgets:
                    rf_meter_widgets[class_name].animate_to(percent, THEME["accent"])

            rf_status_label.config(text=f"FINAL STATUS: {str(rf_status).upper()}")
            rf_status_label.config(fg=status_color(rf_status))

            rf_time_label.config(text=f"Time: {rf_time:.4f} ms")

            rf_gauge.set_value(rf_confidence, rf_status, f"{str(rf_status).upper()}")

            xgb_input_label.config(text=f"Input Temperature: {temperature:.2f} \u00b0C")

            xgb_tree_label.config(
                text=f"Sequential Boosting Trees: {model_data['xgb_model'].n_estimators}"
            )

            for class_index, class_name in enumerate(classes):

                probability = xgb_probability[class_index] * 100

                if class_name in xgb_meter_widgets:
                    xgb_meter_widgets[class_name].animate_to(probability, THEME["accent2"])

            xgb_status_label.config(text=f"FINAL STATUS: {str(xgb_status).upper()}")
            xgb_status_label.config(fg=status_color(xgb_status))

            xgb_time_label.config(text=f"Time: {xgb_time:.4f} ms")

            xgb_gauge.set_value(xgb_confidence, xgb_status, f"{str(xgb_status).upper()}")

            rf_color = status_color(rf_status)
            xgb_color = status_color(xgb_status)

            power_flow.update_node(0, sublabel=f"{temperature:.1f} \u00b0C")
            power_flow.update_node(1, sublabel=f"{rf_confidence:.0f}% conf")
            power_flow.update_node(2, sublabel=f"{xgb_confidence:.0f}% conf")
            power_flow.update_node(3, color=rf_color, sublabel=str(rf_status).upper())
            power_flow.update_node(4, color=xgb_color, sublabel=str(xgb_status).upper())

            rf_flow_intensity = min(1.0, max(0.15, rf_confidence / 100.0))
            xgb_flow_intensity = min(1.0, max(0.15, xgb_confidence / 100.0))

            power_flow.update_edge(0, flow=rf_flow_intensity)
            power_flow.update_edge(1, color=rf_color, flow=rf_flow_intensity)

            power_flow.update_edge(2, flow=xgb_flow_intensity)
            power_flow.update_edge(3, color=xgb_color, flow=xgb_flow_intensity)

            power_flow._render_static()

            if rf_time < xgb_time:
                faster_model = "RANDOM FOREST"
            elif xgb_time < rf_time:
                faster_model = "XGBOOST"
            else:
                faster_model = "BOTH MODELS"

            faster_label.config(text=f"\u26a1 FASTER MODEL FOR {sensor}: {faster_model}")

            total_time = max(1e-9, rf_time + xgb_time)

            rf_speed_percent = (xgb_time / total_time) * 100
            xgb_speed_percent = (rf_time / total_time) * 100

            rf_race_bar.animate_to(rf_speed_percent, THEME["accent"])
            xgb_race_bar.animate_to(xgb_speed_percent, THEME["accent2"])

            steps = describe_decision_path(
                sensor, float(temperature), model_data,
                rf_status, rf_confidence, xgb_status, xgb_confidence
            )

            render_decision_steps(steps)

        sensor_combo.bind("<<ComboboxSelected>>", update_readings)
        reading_combo.bind("<<ComboboxSelected>>", update_ml_display)

        update_readings()

    def show_dashboard(self):

        self.clear_window()

        self.tab_frames = {}
        self.nav_buttons = {}
        self.active_tab = None

        style = ttk.Style()
        style.theme_use("clam")

        self.build_header(self.root, "MACHINE LEARNING DASHBOARD")

        launcher = GlassPanel(self.root, fill_hex=THEME["bg_panel"], radius=0, border_hex=None, shadow=False)
        launcher.pack(fill="x")

        launcher_row = launcher.content

        tk.Label(
            launcher_row,
            text="\U0001f9e0 Ask F.R.I.D.A.Y. about any result, decision path, or model comparison",
            font=("Arial", 10),
            fg=THEME["text_dim"],
            bg=THEME["bg_panel"]
        ).pack(side="left", padx=20, pady=10)

        GlowButton(
            launcher_row, text="\U0001f50b  BATTERY PACK",
            command=lambda: BatteryPackWindow(self.root, self.results),
            width=190, height=42, fill_hex=THEME["good"], hover_hex=THEME["accent"],
            font=("Arial", 11, "bold")
        ).pack(side="right", padx=(6, 20), pady=8)

        GlowButton(
            launcher_row, text="\U0001f399\ufe0f  OPEN F.R.I.D.A.Y.",
            command=lambda: FridayWindow(self.root, self.results, live_results_getter=lambda: self.live_latest, monitor_reader=self.read_prism_monitor_rows),
            width=210, height=42, fill_hex=THEME["accent2"], hover_hex=THEME["accent"],
            font=("Arial", 11, "bold")
        ).pack(side="right", padx=6, pady=8)

        launcher.autosize()

        # Red alert bar shown on EVERY tab while the pack is overheating.
        # (Not packed here: _overheat_banner_update shows / hides it.)
        self.overheat_banner = tk.Label(
            self.root, text="", font=("Arial", 12, "bold"),
            fg="#2a0505", bg=THEME["bad"], anchor="w", justify="left",
            padx=20, pady=8, wraplength=1400
        )
        self.overheat_banner.bind(
            "<Configure>",
            lambda e: self.overheat_banner.config(wraplength=max(300, e.width - 50))
        )
        self._overheat_active = False
        self._overheat_note = ""
        self._overheat_spoken = False
        self._overheat_last_latest = None

        body = tk.Frame(self.root, bg=THEME["bg"])
        self._body_frame = body
        body.pack(fill="both", expand=True)

        sidebar_outer = tk.Frame(body, bg=THEME["bg"], width=118)
        sidebar_outer.pack(side="left", fill="y", padx=(10, 0), pady=10)
        sidebar_outer.pack_propagate(False)

        sidebar_panel = GlassPanel(
            sidebar_outer, fill_hex=THEME["bg_panel"], radius=26,
            border_hex=None, shadow=True
        )
        sidebar_panel.pack(fill="both", expand=True)

        sidebar = sidebar_panel.content

        nav_items = [
            ("OVERVIEW", "\U0001f3e0", "HOME"),
            ("T1", "\U0001f321\ufe0f", "T1"),
            ("T2", "\U0001f321\ufe0f", "T2"),
            ("T3", "\U0001f321\ufe0f", "T3"),
            ("COMPARE", "\u2699\ufe0f", "COMPARE"),
            ("LIVE", "\U0001f50c", "ARDUINO"),
            ("MAPS", "\U0001f4cd", "MAPS"),
        ]

        for key, icon, caption in nav_items:

            self._make_nav_button(
                sidebar, key, icon, caption,
                command=lambda k=key: self.show_tab(k)
            )

        content = tk.Frame(body, bg=THEME["bg"])
        content.pack(side="left", fill="both", expand=True)

        for _tab_name, _tab_builder in [
            ("OVERVIEW",  lambda: self.create_overview_tab(content)),
            ("T1",        lambda: self.create_sensor_tab(content, "T1")),
            ("T2",        lambda: self.create_sensor_tab(content, "T2")),
            ("T3",        lambda: self.create_sensor_tab(content, "T3")),
            ("COMPARE",   lambda: self.create_ml_comparison_tab(content)),
            ("LIVE",      lambda: self.create_live_tab(content)),
            ("MAPS",      lambda: self.create_maps_tab(content)),
        ]:
            try:
                _tab_builder()
            except Exception as _tab_err:
                import traceback
                print(f"\n{'='*60}")
                print(f"[DASHBOARD] FAILED to build tab: {_tab_name}")
                traceback.print_exc()
                print(f"{'='*60}\n")
                # put a red error label so the user sees which tab broke
                err_frame = tk.Frame(content, bg="#2a0505")
                err_frame.place(relx=0, rely=0, relwidth=1, relheight=1)
                tk.Label(
                    err_frame,
                    text=f"Tab {_tab_name} failed to build:\n{_tab_err}",
                    font=("Consolas", 14), fg="#ff6666", bg="#2a0505",
                    wraplength=800, justify="left"
                ).place(relx=0.5, rely=0.5, anchor="center")
                self.tab_frames[_tab_name] = err_frame

        self.show_tab("OVERVIEW")

    def create_live_tab(self, parent):
        """
        The LIVE tab is now the Arduino Bridge: one wide Excel-style
        spreadsheet that mirrors what Data Streamer is writing (Time /
        T1 / T2 / T3) side-by-side with our ML predictions (T1 Status /
        T2 Status / T3 Status) and battery-level summary (Avg Temp /
        Max Temp / Hottest Region). Auto-detects the open Data
        Streamer workbook — no file picker, no start button.
        """

        backdrop = GradientBackground(parent, top_hex=THEME["bg_panel"], bottom_hex=THEME["bg"])
        backdrop.place(relx=0, rely=0, relwidth=1, relheight=1)

        # scrollable, so on shorter screens the lower cards scroll into
        # view instead of being squashed until their text is cut off
        live_scroll_outer, tab = make_scrollable_region(backdrop.body, backdrop.body["bg"])
        live_scroll_outer.pack(fill="both", expand=True)
        tab_bg = tab["bg"]

        self.tab_frames["LIVE"] = backdrop

        # -------- header row --------

        header_row = tk.Frame(tab, bg=tab_bg)
        header_row.pack(fill="x", padx=24, pady=(14, 6))

        tk.Label(
            header_row, text="\U0001f50c  ARDUINO BRIDGE \u2014 LIVE DATA STREAMER MIRROR",
            font=("Arial", 18, "bold"), fg=THEME["accent"], bg=tab_bg
        ).pack(side="left")

        self.live_status_dot = PulseDot(header_row, color=THEME["warn"])
        self.live_status_dot.pack(side="right", padx=(0, 8))

        self.live_status_label = tk.Label(
            header_row, text="SCANNING FOR OPEN WORKBOOK\u2026",
            font=("Arial", 10, "bold"), fg=THEME["warn"], bg=tab_bg
        )
        self.live_status_label.pack(side="right")

        # -------- info strip --------

        self.live_info_label = tk.Label(
            tab,
            text=(
                "Fully automatic \u2014 scans every OPEN Excel workbook for T1/T2/T3 "
                "temperature headers plus Voltage & Current, then continuously mirrors "
                "each new sample, running ML predictions and computing SoC / SoH / "
                "range using constants from the workbook's \"PRISM Config\" sheet."
            ),
            font=("Consolas", 9), fg=THEME["text_dim"], bg=tab_bg,
            wraplength=1400, justify="left"
        )
        self.live_info_label.pack(anchor="w", padx=24, pady=(0, 8))

        # -------- compact live status panel --------
        # The full running log now lives inside the Excel workbook
        # itself (a new "PRISM Monitor" sheet) rather than in the GUI,
        # so this panel is intentionally small: it shows just the
        # latest processed row with per-parameter fault colors, plus
        # a running count of rows written to Excel.

        latest_card = GlassPanel(
            tab, fill_hex=THEME["bg_card"], radius=18, border_hex=THEME["accent"]
        )
        latest_card.pack(fill="x", padx=24, pady=(0, 8))

        # --- title + destination note ---
        card_head = tk.Frame(latest_card.content, bg=THEME["bg_card"])
        card_head.pack(fill="x", padx=16, pady=(12, 6))

        tk.Label(
            card_head, text="\U0001f4c8 LATEST PROCESSED READING",
            font=("Arial", 12, "bold"), fg=THEME["accent"], bg=THEME["bg_card"]
        ).pack(side="left")

        self.live_written_label = tk.Label(
            card_head, text="0 rows written to PRISM Monitor sheet",
            font=("Consolas", 10), fg=THEME["text_dim"], bg=THEME["bg_card"]
        )
        self.live_written_label.pack(side="right")

        # --- time + T1/T2/T3 chips ---
        chips_row = tk.Frame(latest_card.content, bg=THEME["bg_card"])
        chips_row.pack(fill="x", padx=16, pady=(6, 4))

        self.live_time_label = tk.Label(
            chips_row, text="Time  \u2014  --", font=("Consolas", 11, "bold"),
            fg=THEME["text"], bg=THEME["bg_card"]
        )
        self.live_time_label.pack(side="left", padx=(0, 24))

        # per-sensor chips (temp + predicted status), colored by fault level
        self.live_sensor_chips = {}

        for sensor, accent in (("T1", THEME["accent"]), ("T2", THEME["accent2"]), ("T3", THEME["good"])):

            chip_wrap = GlassPanel(
                chips_row, fill_hex=THEME["bg_card_alt"], radius=12,
                border_hex=accent, shadow=False
            )
            chip_wrap.pack(side="left", padx=6)

            chip_inner = tk.Frame(chip_wrap.content, bg=THEME["bg_card_alt"])
            chip_inner.pack(padx=10, pady=6)

            tk.Label(
                chip_inner, text=sensor, font=("Arial", 9, "bold"),
                fg=accent, bg=THEME["bg_card_alt"]
            ).pack(side="left", padx=(0, 8))

            temp_label = tk.Label(
                chip_inner, text="--", font=("Consolas", 13, "bold"),
                fg=THEME["text"], bg=THEME["bg_card_alt"], width=7, anchor="e"
            )
            temp_label.pack(side="left")

            status_label = tk.Label(
                chip_inner, text="--", font=("Consolas", 10, "bold"),
                fg=THEME["text_dim"], bg=THEME["bg_card_alt"], width=10, anchor="w"
            )
            status_label.pack(side="left", padx=(10, 0))

            chip_wrap.autosize()

            self.live_sensor_chips[sensor] = {
                "temp": temp_label,
                "status": status_label,
            }

        # --- battery-summary chips ---
        summary_row = tk.Frame(latest_card.content, bg=THEME["bg_card"])
        summary_row.pack(fill="x", padx=16, pady=(4, 14))

        def make_summary_chip(parent, label_text):

            chip_wrap = GlassPanel(
                parent, fill_hex=THEME["bg_card_alt"], radius=12,
                border_hex=THEME["warn"], shadow=False
            )
            chip_wrap.pack(side="left", padx=6)

            chip_inner = tk.Frame(chip_wrap.content, bg=THEME["bg_card_alt"])
            chip_inner.pack(padx=10, pady=6)

            tk.Label(
                chip_inner, text=label_text, font=("Arial", 9, "bold"),
                fg=THEME["warn"], bg=THEME["bg_card_alt"]
            ).pack(side="left", padx=(0, 8))

            value_label = tk.Label(
                chip_inner, text="--", font=("Consolas", 12, "bold"),
                fg=THEME["text"], bg=THEME["bg_card_alt"], width=21, anchor="w"
            )
            value_label.pack(side="left")

            chip_wrap.autosize()

            return value_label

        self.live_avg_label = make_summary_chip(summary_row, "AVG")
        self.live_max_label = make_summary_chip(summary_row, "MAX")
        self.live_hottest_label = make_summary_chip(summary_row, "HOTTEST")
        self.live_overall_label = make_summary_chip(summary_row, "OVERALL")

        # -------- BATTERY TELEMETRY CARD --------
        # Built from plain frames with a GUARANTEED height per tile.
        # The previous rounded glass tiles had to share whatever height
        # was left at the bottom of the tab; on shorter screens they got
        # squashed and the big numbers were cut off completely.

        battery_card = tk.Frame(
            tab, bg=THEME["bg_card"],
            highlightthickness=2, highlightbackground=THEME["accent2"]
        )
        battery_card.pack(fill="x", padx=24, pady=(0, 20))

        battery_head = tk.Frame(battery_card, bg=THEME["bg_card"])
        battery_head.pack(fill="x", padx=18, pady=(14, 4))

        tk.Label(
            battery_head, text="\U0001f50b BATTERY TELEMETRY",
            font=("Arial", 13, "bold"), fg=THEME["accent2"], bg=THEME["bg_card"]
        ).pack(side="left")

        tk.Label(
            battery_head,
            text="Voltage & Current from Arduino \u00b7 SoC / SoH / Range from Prism_Flowchart formulas",
            font=("Arial", 9), fg=THEME["text_dim"], bg=THEME["bg_card"]
        ).pack(side="left", padx=(14, 0))

        grid_frame = tk.Frame(battery_card, bg=THEME["bg_card"])
        grid_frame.pack(fill="x", padx=18, pady=(8, 16))

        TILE_HEIGHT = 96   # px — never shrinks below this

        def make_telemetry_card(parent, row, col, label, unit, accent, icon):
            """Fixed-height tile: icon + label on top, big value + unit
            below. Returns the value label for the live poll to update."""

            grid_frame.grid_columnconfigure(col, weight=1, uniform="tele")
            grid_frame.grid_rowconfigure(row, minsize=TILE_HEIGHT)

            tile = tk.Frame(
                parent, bg=THEME["bg_card_alt"], height=TILE_HEIGHT,
                highlightthickness=2, highlightbackground=accent
            )
            tile.grid(row=row, column=col, sticky="nsew", padx=6, pady=6)
            tile.grid_propagate(False)
            tile.pack_propagate(False)

            head_row = tk.Frame(tile, bg=THEME["bg_card_alt"])
            head_row.pack(anchor="w", padx=14, pady=(10, 0))

            tk.Label(
                head_row, text=icon, font=("Segoe UI Symbol", 12),
                fg=accent, bg=THEME["bg_card_alt"]
            ).pack(side="left", padx=(0, 6))

            tk.Label(
                head_row, text=label, font=("Arial", 10, "bold"),
                fg=accent, bg=THEME["bg_card_alt"]
            ).pack(side="left")

            value_row = tk.Frame(tile, bg=THEME["bg_card_alt"])
            value_row.pack(anchor="w", padx=14, pady=(4, 8))

            value_label = tk.Label(
                value_row, text="--", font=("Consolas", 22, "bold"),
                fg=THEME["text_dim"], bg=THEME["bg_card_alt"]
            )
            value_label.pack(side="left")

            if unit:
                tk.Label(
                    value_row, text=unit, font=("Arial", 11, "bold"),
                    fg=THEME["text_dim"], bg=THEME["bg_card_alt"]
                ).pack(side="left", padx=(4, 0), pady=(8, 0))

            return value_label

        # Row 0: Voltage, Current, SoC
        self.live_voltage_label = make_telemetry_card(grid_frame, 0, 0, "VOLTAGE",         " V",  THEME["accent2"], "\u26a1")
        self.live_current_label = make_telemetry_card(grid_frame, 0, 1, "CURRENT",         " A",  THEME["accent"],  "\u2248")
        self.live_soc_label     = make_telemetry_card(grid_frame, 0, 2, "STATE OF CHARGE", " %",  THEME["good"],    "\u25ae")

        # Row 1: SoH, State, Range Safe
        self.live_soh_label     = make_telemetry_card(grid_frame, 1, 0, "STATE OF HEALTH", " %",  THEME["warn"],    "\u2764")
        self.live_state_label   = make_telemetry_card(grid_frame, 1, 1, "BATTERY STATUS",  "",    THEME["accent2"], "\u25c9")
        self.live_range_label   = make_telemetry_card(grid_frame, 1, 2, "SAFE RANGE",      " km", THEME["good"],    "\u27a4")

        # -------- kick off model training + auto-detect immediately --------

        self.live_models_ready = False
        self.live_running = False
        self.live_last_ts_key = None       # timestamp fraction of the newest row we've shown
        self.live_after_job = None
        self.live_detect_job = None
        self.live_detecting = False
        self.live_header_names = None
        self.live_header_col_count = 0
        self.live_written_count = 0         # rows already written to PRISM Monitor sheet
        self.live_monitor_sheet_ready = False
        self.live_race_ready = False
        self.live_precision_ready = False
        self.live_agg_thresholds = None     # cached bands for Avg/Max Temp status

        # reuse the already-trained models from the static analysis if
        # the user already ran it; otherwise train on the fly here so
        # the tab works even if they haven't opened any other tab yet
        if self.results:

            for sensor in SENSORS:

                if sensor in self.results:
                    self._live_ensure_models_from_results()

            if self.live_models_ready:

                self.live_status_dot.color = THEME["good"]
                self.live_status_label.config(text="MODELS READY \u2014 SCANNING\u2026", fg=THEME["good"])

        else:

            self._live_train_models_async()

        self._live_start_auto_detect()

    def _live_ensure_models_from_results(self):
        """Reuse models already trained by the main static analysis
        so the LIVE tab doesn't need to train its own copies."""

        if not hasattr(self, "live_models"):
            self.live_models = {}

        for sensor in SENSORS:

            if sensor in self.results and sensor not in self.live_models:
                self.live_models[sensor] = self.results[sensor]["model"]

        if all(sensor in self.live_models for sensor in SENSORS):
            self.live_models_ready = True

    def _live_train_models_async(self):
        """Train T1/T2/T3 models in the background if no static
        analysis has run yet — lets the LIVE tab stand alone."""

        self.live_models = {}

        def progress(_msg):
            pass

        def worker():

            try:

                training_path = find_training_dataset()

                if training_path is None:
                    raise ValueError("No reference training dataset found in PROJECT_PATH.")

                training_df = load_dataset(training_path)

                if not is_training_dataset(training_df):
                    raise ValueError("Reference training dataset structure is incorrect.")

                for sensor in SENSORS:
                    self.live_models[sensor] = train_sensor(training_df, sensor, progress)

                self.root.after(0, self._live_on_models_ready)

            except Exception as error:

                self.root.after(0, lambda msg=str(error): self._live_on_training_failed(msg))

        threading.Thread(target=worker, daemon=True).start()

    def _live_on_models_ready(self):

        self.live_models_ready = True

        self.live_status_dot.color = THEME["good"]
        self.live_status_label.config(text="MODELS READY \u2014 SCANNING\u2026", fg=THEME["good"])

    def _live_on_training_failed(self, message):

        self.live_status_dot.color = THEME["bad"]
        self.live_status_label.config(text="TRAINING FAILED", fg=THEME["bad"])

        self.live_info_label.config(
            text=f"Model training failed: {message}", fg=THEME["bad"]
        )

    # ---------------- auto-detect ----------------

    def _live_start_auto_detect(self):

        if not XLWINGS_AVAILABLE:

            self.live_info_label.config(
                text=(
                    "xlwings is not installed \u2014 auto-detect needs it. "
                    "Install with:  pip install xlwings"
                ),
                fg=THEME["bad"]
            )
            return

        self.live_detecting = True
        self._live_scan_once()

    def _live_stop_auto_detect(self):

        self.live_detecting = False

        if self.live_detect_job is not None:

            try:
                self.root.after_cancel(self.live_detect_job)
            except Exception:
                pass

            self.live_detect_job = None

    def _live_scan_once(self):

        if not XLWINGS_AVAILABLE:
            return

        def worker():

            # Collect EVERY candidate header row in every open workbook,
            # not just the first one. Data Streamer's "Data In" sheet
            # has two matching tables — a small "Current Data" block at
            # the top that just overwrites itself with the latest
            # reading, and a "Historical Data" block below that
            # actually grows with each new sample. We want the second
            # one, so among the candidates we pick whichever has the
            # most rows of numeric data beneath its header.
            candidates = []  # list of (row_count_below, book_full, sheet_name, header_row_idx)

            try:

                for app in xw.apps:

                    for book in app.books:

                        try:
                            book_full = book.fullname
                        except Exception:
                            book_full = getattr(book, "name", "?")

                        try:
                            all_sheets = list(book.sheets)
                        except Exception:
                            continue

                        for sheet in all_sheets:

                            try:

                                values = sheet.used_range.value

                                if not values or not isinstance(values, list):
                                    continue

                                rows_2d = values if isinstance(values[0], list) else [values]

                                for row_idx, row in enumerate(rows_2d[:30]):

                                    if not isinstance(row, list):
                                        row = [row]

                                    probe = pd.DataFrame(columns=list(row))
                                    probe = normalize_live_columns(probe)

                                    if not all(sensor in probe.columns for sensor in SENSORS):
                                        continue

                                    # count how many numeric rows follow
                                    # this header (a real live-data table
                                    # will have many, a static "current
                                    # value" chip will have almost none)
                                    numeric_below = 0

                                    for later in rows_2d[row_idx + 1 : row_idx + 1 + 500]:

                                        if not isinstance(later, list):
                                            later = [later]

                                        has_number = any(
                                            isinstance(cell, (int, float)) and cell is not None
                                            for cell in later
                                        )

                                        if has_number:
                                            numeric_below += 1

                                    candidates.append(
                                        (numeric_below, book_full, sheet.name, row_idx)
                                    )

                            except Exception:
                                continue

            except Exception:
                pass

            if candidates:

                # pick the header with the largest data block beneath —
                # that's Data Streamer's Historical table, not the
                # Current-value banner
                candidates.sort(key=lambda c: c[0], reverse=True)

                _, book_full, sheet_name, header_row_idx = candidates[0]

                found = (book_full, sheet_name, header_row_idx)

            else:

                found = None

            self.root.after(0, lambda: self._live_on_scan_result(found))

        threading.Thread(target=worker, daemon=True).start()

    def _live_on_scan_result(self, found):

        if found:

            book_full, sheet_name, header_row_idx = found

            self.live_file = book_full
            self.live_sheet = sheet_name
            self.live_header_row = header_row_idx
            self.live_header_names = None  # force re-cache on first read
            self._live_reset_read_cache()

            display_name = os.path.basename(book_full) if book_full else "workbook"

            self.live_info_label.config(
                text=(
                    f"\u2713 Mirroring: {display_name}  \u2022  sheet '{sheet_name}'"
                    f"  \u2022  headers on row {header_row_idx + 1}"
                ),
                fg=THEME["good"]
            )

            self.live_status_dot.color = THEME["good"]
            self.live_status_label.config(text="LIVE \u2014 MIRRORING WORKBOOK", fg=THEME["good"])

            self.live_detecting = False

            if self.live_models_ready and not self.live_running:
                self._live_start_polling()

        else:

            self.live_info_label.config(
                text="\U0001f50d Scanning open Excel workbooks for live data\u2026",
                fg=THEME["warn"]
            )

            if self.live_detecting:
                self.live_detect_job = self.root.after(1500, self._live_scan_once)

    # ---------------- polling ----------------

    def _live_start_polling(self):

        self.live_running = True
        self.live_last_ts_key = None
        self._live_poll()

    def _live_stop_polling(self):

        self.live_running = False

        if self.live_after_job is not None:

            try:
                self.root.after_cancel(self.live_after_job)
            except Exception:
                pass

            self.live_after_job = None

    LIVE_POLL_MS = 500          # Data Streamer writes about once a second

    # ---- cached Excel objects ----
    #
    # Every call into Excel goes through COM and costs milliseconds ON THE
    # UI THREAD. The old poll loop re-scanned every open workbook and every
    # sheet, and re-read the whole table, four times a second.

    def _live_reset_read_cache(self):

        self._live_book_obj = None
        self._live_sheet_obj = None
        self._live_read_state = None

    def _live_get_book(self):
        """The detected workbook. The Book object is cached and only looked
        up again (scanning every open workbook) when it stops answering."""

        if not XLWINGS_AVAILABLE or not self.live_file:
            return None

        target = os.path.abspath(self.live_file).lower()

        book = getattr(self, "_live_book_obj", None)

        if book is not None:

            try:
                if os.path.abspath(book.fullname).lower() == target:
                    return book
            except Exception:
                pass

            self._live_reset_read_cache()

        for app in xw.apps:

            for candidate in app.books:

                try:
                    if os.path.abspath(candidate.fullname).lower() == target:
                        self._live_book_obj = candidate
                        return candidate
                except Exception:
                    continue

        return None

    def _live_get_sheet(self, book):

        sheet = getattr(self, "_live_sheet_obj", None)

        if sheet is not None:
            return sheet

        if self.live_sheet and self.live_sheet in [s.name for s in book.sheets]:
            sheet = book.sheets[self.live_sheet]
        else:
            sheet = book.sheets.active

        self._live_sheet_obj = sheet

        return sheet

    def _live_last_data_row(self, sheet, first_row):
        """Last row holding data in column A, in ONE cheap COM call
        (Excel's End(xlUp) from the bottom of the sheet)."""

        try:

            last = sheet.range((1048576, 1)).end("up").row

            return last if last >= first_row else first_row - 1

        except Exception:
            pass

        try:
            return sheet.used_range.last_cell.row
        except Exception:
            return first_row + 500

    def _live_read_detected_workbook(self):
        """
        Reads the currently-detected Data Streamer workbook and
        returns ONLY the rows that are newer than the ones we've
        already displayed. The timestamp column (column 1) is the source
        of truth for "new vs already seen", which sidesteps every pitfall
        of row-offset tracking.

        PERFORMANCE (this runs on the UI thread, twice a second):
          * nothing new  -> 3 tiny COM reads (last row, first cell, last
            cell) and NO pandas work. It used to read >= 500 rows x every
            column and run pandas over them, four times a second.
          * rows appended -> only the tail of the table is read, not the
            whole table, so the cost no longer grows with the session.
          * table rewritten / rolled / cleared -> falls back to the full
            read, exactly as before.
        """

        if not XLWINGS_AVAILABLE or not self.live_file:
            return None

        for attempt in (1, 2):

            try:

                book = self._live_get_book()

                if book is None:
                    return None

                sheet = self._live_get_sheet(book)

                # ----- 1) cache the header row (never changes) -----

                if self.live_header_names is None:

                    header_row_1based = self.live_header_row + 1

                    try:
                        last_col = sheet.used_range.last_cell.column
                    except Exception:
                        last_col = 26

                    header_values = sheet.range(
                        (header_row_1based, 1),
                        (header_row_1based, max(1, last_col))
                    ).value

                    if isinstance(header_values, list):
                        self.live_header_names = list(header_values)
                    else:
                        self.live_header_names = [header_values]

                    self.live_header_col_count = len(self.live_header_names)

                def empty_frame():
                    return pd.DataFrame(columns=self.live_header_names + ["__timestamp__"])

                # ----- 2) how much of the table has to be read? -----

                first_data_row_1based = self.live_header_row + 2

                last_row = self._live_last_data_row(sheet, first_data_row_1based)

                first_val = sheet.range((first_data_row_1based, 1)).value

                last_val = (
                    sheet.range((last_row, 1)).value
                    if last_row >= first_data_row_1based else None
                )

                state = getattr(self, "_live_read_state", None)

                read_from = first_data_row_1based

                if (
                    state is not None
                    and state["first_val"] == first_val
                    and last_row >= state["last_row"]
                ):

                    if last_row == state["last_row"] and last_val == state["last_val"]:
                        return empty_frame()                      # nothing new

                    # rows were appended below: read just the tail
                    read_from = max(first_data_row_1based, state["last_row"] - 2)

                def remember():

                    self._live_read_state = {
                        "first_val": first_val,
                        "last_row": last_row,
                        "last_val": last_val,
                    }

                read_to = max(last_row, first_data_row_1based) + 2

                block_values = sheet.range(
                    (read_from, 1),
                    (read_to, self.live_header_col_count)
                ).value

                if block_values is None:
                    remember()
                    return empty_frame()

                if not isinstance(block_values, list):
                    rows_2d = [[block_values]]
                elif not block_values:
                    remember()
                    return empty_frame()
                elif not isinstance(block_values[0], list):
                    rows_2d = [block_values]
                else:
                    rows_2d = block_values

                df = pd.DataFrame(rows_2d, columns=self.live_header_names)
                df = df.dropna(how="all")

                if len(df) == 0:
                    remember()
                    return empty_frame()

                if len(df.columns) > 0:

                    # ordering key: first column (Data Streamer's time, or a
                    # generator's Reading Number) — always increases per row
                    df["__timestamp__"] = df.iloc[:, 0]

                    # display time: prefer a column actually named "Time" /
                    # "Timestamp" (e.g. a generator with Reading Number in
                    # column A and Timestamp in column B). Otherwise the
                    # reading number was shown as a time and read 00:00:00.
                    time_col = None

                    for col in df.columns:
                        if col == "__timestamp__":
                            continue
                        if "TIME" in str(col).upper():
                            time_col = col
                            break

                    df["__display_time__"] = (
                        df[time_col] if time_col is not None else df.iloc[:, 0]
                    )

                df = normalize_live_columns(df)

                # Arduino printing labels (e.g. "ADC: 708.05") puts TEXT in the
                # cells -> every row would be silently dropped. Say so clearly.
                self._live_check_text_cells(df)

                # drop label / footer rows (non-numeric T1/T2/T3)
                for sensor in SENSORS:

                    if sensor in df.columns:
                        df[sensor] = pd.to_numeric(df[sensor], errors="coerce")

                df = df.dropna(subset=[s for s in SENSORS if s in df.columns])

                if len(df) == 0:
                    remember()
                    return empty_frame()

                # ----- 3) keep only samples NEWER than last shown -----

                def ts_key(raw):
                    if raw is None:
                        return float("-inf")
                    if isinstance(raw, (int, float)):
                        return float(raw)
                    try:
                        return float(raw)
                    except (TypeError, ValueError):
                        pass
                    if hasattr(raw, "timestamp"):
                        try:
                            return raw.timestamp()
                        except Exception:
                            pass
                    return float("-inf")

                df["__ts_key__"] = df["__timestamp__"].apply(ts_key)

                df = df.drop_duplicates(subset="__ts_key__", keep="last")
                df = df.sort_values("__ts_key__").reset_index(drop=True)

                if self.live_last_ts_key is not None:

                    df = df[df["__ts_key__"] > self.live_last_ts_key]

                    if len(df) == 0:
                        remember()
                        return empty_frame()

                self.live_last_ts_key = float(df["__ts_key__"].iloc[-1])

                df = df.drop(columns=["__ts_key__"])

                remember()

                return df

            except Exception as error:

                print(f"[Arduino Bridge] read error: {error}")

                # a stale cached Book/Sheet is the usual cause: look everything up again once
                self._live_reset_read_cache()

                continue

        return None


    # Current sensor isn't ready yet (CH5 currently reads a meaningless
    # negative value), so it is ignored. Flip to True once calibrated.
    LIVE_CURRENT_ENABLED = True

    def _live_check_text_cells(self, df):
        """If the sensor columns hold text such as 'ADC: 708.05' instead
        of plain numbers, show exactly what's wrong on the Arduino tab."""

        problems = []

        for sensor in SENSORS:

            if sensor not in df.columns:
                continue

            col = df[sensor].dropna()

            if len(col) == 0:
                problems.append(f"{sensor} (CH{sensor[1]}) is empty")
                continue

            # Real numbers are arriving -> fine. A stray header / label row
            # (e.g. 'CH1') is dropped later and is not worth a red warning.
            if pd.to_numeric(col, errors="coerce").notna().any():
                continue

            sample = col.iloc[-1]

            if isinstance(sample, str):
                problems.append(f"{sensor} (CH{sensor[1]}) = '{sample}'")

        if not problems:
            if getattr(self, "_live_text_warned", False):
                self._live_text_warned = False
            return

        msg = (
            "\u26a0 Arduino data isn't plain numbers: " + "; ".join(problems) + ". "
            "Fix the sketch: print ONLY numbers separated by commas, e.g. "
            "Serial.println(\"38.2,38.1,38.4,35.1,3.9\")  (order: T1,T2,T3,Voltage,Current)."
        )

        if not getattr(self, "_live_text_warned", False):
            print("[Arduino Bridge] " + msg)
            self._live_text_warned = True

        try:
            self.live_info_label.config(text=msg, fg=THEME["bad"])
        except (tk.TclError, AttributeError):
            pass

    def _live_poll(self):

        if not self.live_running:
            return

        try:

            new_rows = self._live_read_detected_workbook()

            if new_rows is None:

                # workbook closed / no longer visible — drop back to scanning
                self._live_stop_polling()
                self.live_file = None
                self.live_last_ts_key = None
                self.live_header_names = None
                self._live_reset_read_cache()
                self.live_monitor_sheet_ready = False
                self.live_race_ready = False
                self.live_precision_ready = False

                self.live_status_dot.color = THEME["warn"]
                self.live_status_label.config(text="WORKBOOK CLOSED \u2014 SCANNING\u2026", fg=THEME["warn"])

                self._live_start_auto_detect()
                return

            if len(new_rows) == 0:

                # no new samples since last poll — reschedule and wait
                # (no print here: a console line twice a second slows terminals down)
                self.live_after_job = self.root.after(self.LIVE_POLL_MS, self._live_poll)
                return

            if not all(sensor in new_rows.columns for sensor in SENSORS):

                raise ValueError("Detected sheet no longer contains T1/T2/T3 (or CH1/CH2/CH3) columns.")

            timestamps = (
                new_rows["__display_time__"].tolist()
                if "__display_time__" in new_rows.columns
                else new_rows["__timestamp__"].tolist()
                if "__timestamp__" in new_rows.columns
                else [None] * len(new_rows)
            )

            # detect Voltage/Current columns if Data Streamer is
            # also streaming those from the Arduino V/I sensor
            volt_col, curr_col = self._live_detect_vi_columns(new_rows)

            # current sensor not wired/calibrated yet -> ignore it for now
            # (set LIVE_CURRENT_ENABLED = True once it gives real amps)
            if not self.LIVE_CURRENT_ENABLED:
                curr_col = None

            # say once (and whenever it changes) which columns are used
            detected = (volt_col, curr_col)

            if detected != getattr(self, "_live_vi_detected", "unset"):

                self._live_vi_detected = detected

                print(
                    f"[Arduino Bridge] Voltage column: {volt_col or 'NOT FOUND'} | "
                    f"Current column: {curr_col or ('disabled' if not self.LIVE_CURRENT_ENABLED else 'NOT FOUND')}"
                )

                if volt_col is None:
                    try:
                        self.live_info_label.config(
                            text=(
                                "\u26a0 No voltage column found. Send voltage as the 4th value "
                                "(CH4) or name the column 'Voltage'. SoC / SoH / Range need it."
                            ),
                            fg=THEME["warn"],
                        )
                    except (tk.TclError, AttributeError):
                        pass

            voltages = (
                pd.to_numeric(new_rows[volt_col], errors="coerce").tolist()
                if volt_col else [None] * len(new_rows)
            )
            currents = (
                pd.to_numeric(new_rows[curr_col], errors="coerce").tolist()
                if curr_col else [None] * len(new_rows)
            )

            per_sensor_tables = {}

            for sensor in SENSORS:

                if sensor not in self.live_models:
                    continue

                result = evaluate_sensor(new_rows, sensor, self.live_models[sensor])
                per_sensor_tables[sensor] = result["table"].reset_index(drop=True)

            self._live_append_rows(timestamps, per_sensor_tables, voltages, currents)

            # mirror latest snapshot into the web-API store so the
            # optional Flask dashboard keeps working
            if per_sensor_tables:

                for sensor, table in per_sensor_tables.items():

                    if len(table) == 0:
                        continue

                    last = table.iloc[-1]

                    entry = {
                        "temperature": float(last["Temperature"]),
                        "rf_status": str(last["RF Status"]),
                        "rf_confidence": float(last["RF Confidence"]),
                        "xgb_status": str(last["XGBoost Status"]),
                        "xgb_confidence": float(last["XGBoost Confidence"]),
                        "faster": "Random Forest",
                        "updated_at": time.strftime("%H:%M:%S"),
                    }

                    self.live_latest[sensor] = entry
                    WEB_LIVE_STORE[sensor] = dict(entry)

        except Exception as error:

            print("Arduino Bridge \u2014 waiting on next poll:", error)

        self.live_after_job = self.root.after(self.LIVE_POLL_MS, self._live_poll)

    def _live_format_timestamp(self, raw):

        if raw is None:
            return "--"

        if isinstance(raw, str):

            text = raw.strip()

            if not text:
                return "--"

            if " " in text:
                text = text.split(" ", 1)[1]

            if "." in text:
                text = text.split(".", 1)[0]

            return text

        if hasattr(raw, "strftime"):

            try:
                return raw.strftime("%H:%M:%S")
            except Exception:
                pass

        try:

            value = float(raw)
            fraction = value - int(value)
            total_seconds = int(round(fraction * 86400)) % 86400

            h = total_seconds // 3600
            m = (total_seconds % 3600) // 60
            s = total_seconds % 60

            return f"{h:02d}:{m:02d}:{s:02d}"

        except (TypeError, ValueError):

            return str(raw)

    # ---------------- PRISM Monitor sheet (inside the same workbook) ----------------

    PRISM_MONITOR_HEADERS = [
        "Time",
        "T1", "T1 Prediction",
        "T2", "T2 Prediction",
        "T3", "T3 Prediction",
        "Avg Temp", "Avg Status",
        "Max Temp", "Hottest Sensor",
        "Overall Status",
        # ---- V/I + battery block, now driven directly by the
        # Voltage/Current columns Data Streamer streams from the
        # Arduino V/I sensor (JSON simulation retired). ----
        "Voltage (V)", "Current (A)",
        "SoC (%)", "SoH (%)",
        # "Battery State" removed: it was a charge-level label (FULL/HIGH/...)
        # that confused users with the thermal status (NORMAL/WARNING/CRITICAL).
        # ---- Range block, computed from V/I + config constants
        # using the formulas from Prism_Flowchart.pdf steps 2-7. ----
        "Range Est (km)", "Range Safe (km)",
    ]

    # 1-based column indices of the V/I block within PRISM_MONITOR_HEADERS,
    # so the row writer can drop values into the right cells without
    # having to count temperature columns.
    PRISM_VI_COL_VOLTAGE       = 13
    PRISM_VI_COL_CURRENT       = 14
    PRISM_VI_COL_SOC           = 15
    PRISM_VI_COL_SOH           = 16
    # PRISM_VI_COL_BATTERY_STATE removed (column no longer written)
    PRISM_VI_COL_RANGE_EST     = 17
    PRISM_VI_COL_RANGE_SAFE    = 18

    # ---------------- PRISM Config sheet (inside same workbook) ----------------
    #
    # Constants for the SoC/SoH/Range formulas live in a small
    # "PRISM Config" sheet inside the SAME Data Streamer workbook.
    # The user edits values in Excel; changes take effect on the
    # next poll (config is re-read each time it's needed).

    PRISM_CONFIG_SHEET_NAME = "PRISM Config"

    PRISM_CONFIG_DEFAULTS = {
        # Voltage window for SoC calculation. 3S pack: 3 x (3.0..4.2V)
        "V_min":                     30.0,
        "V_max":                     40.0,
        # Rated capacity (Ah). Used for SoH and available capacity.
        "C_rated_Ah":                4.4,
        # Wh per km. Used to convert available energy to range.
        "EnergyConsumption_Wh_per_km": 100.0,
        # Multiplier applied to Range_estimated to get Range_safe.
        "SafetyFactor":              0.8,
        # SoH simulation: actual SoH requires full charge-discharge
        # cycles which are not practical during a demo. Instead, PRISM
        # uses a simulated progression that drops from 100% to 99.5%
        # over ~250 readings, with steeper drops at 10-minute checkpoints.
        "SoH_start_percent":         100.0,
        "SoH_decay_per_row":         0.001,
        "SoH_checkpoint_interval_rows": 10,     # extra drop every N readings (simulates 10-min checkpoint at ~1 reading/sec * 60)
        "SoH_checkpoint_extra_drop": 0.010,      # additional percentage-point drop at each checkpoint
        "SoH_floor_percent":         99.5,       # never drops below this in the simulation
    }

    def _live_read_config_from_workbook(self, book):
        """
        Read (and if missing, create) the PRISM Config sheet with
        the constants used by the SoC/SoH/Range formulas. Returns a
        dict of {name: value}. If anything at all goes wrong, falls
        back to PRISM_CONFIG_DEFAULTS so the pipeline keeps running.

        Sheet layout (starting row 1):
            Column A: parameter name
            Column B: value
            Column C: description (informational, ignored by reader)
        """

        try:

            sheet_names = [s.name for s in book.sheets]

            if self.PRISM_CONFIG_SHEET_NAME not in sheet_names:

                # first run in this workbook — create with defaults
                config_sheet = book.sheets.add(
                    self.PRISM_CONFIG_SHEET_NAME, after=book.sheets[-1]
                )

                descriptions = {
                    "V_min":                       "Voltage at 0% SoC (V)",
                    "V_max":                       "Voltage at 100% SoC (V)",
                    "C_rated_Ah":                  "Rated battery capacity (Ah)",
                    "EnergyConsumption_Wh_per_km": "Energy consumption per km (Wh/km)",
                    "SafetyFactor":                "Safety factor for Range_safe (0..1)",
                    "SoH_start_percent":           "Starting SoH (%)",
                    "SoH_decay_per_row":           "SoH decay per processed row (%)",
                    "SoH_checkpoint_interval_rows": "Extra SoH drop every N rows (simulates 10-min checkpoint)",
                    "SoH_checkpoint_extra_drop":    "Additional SoH drop at each checkpoint (%)",
                    "SoH_floor_percent":            "SoH never drops below this value (%)",
                }

                rows = [["Parameter", "Value", "Description"]]

                for name, val in self.PRISM_CONFIG_DEFAULTS.items():
                    rows.append([name, val, descriptions.get(name, "")])

                config_sheet.range((1, 1)).value = rows

                return dict(self.PRISM_CONFIG_DEFAULTS)

            # sheet exists — read its Parameter/Value columns
            config_sheet = book.sheets[self.PRISM_CONFIG_SHEET_NAME]

            values = config_sheet.used_range.value

            if not values:
                return dict(self.PRISM_CONFIG_DEFAULTS)

            if not isinstance(values, list):
                values = [values]

            if values and not isinstance(values[0], list):
                values = [values]

            config = dict(self.PRISM_CONFIG_DEFAULTS)

            for row in values[1:]:  # skip header row

                if not isinstance(row, list) or len(row) < 2:
                    continue

                name = row[0]
                val = row[1]

                if name is None or val is None:
                    continue

                name = str(name).strip()

                if name in self.PRISM_CONFIG_DEFAULTS:

                    try:
                        config[name] = float(val)
                    except (TypeError, ValueError):
                        pass

            return config

        except Exception as error:
            print(f"[PRISM Config] read failed, using defaults: {error}")
            return dict(self.PRISM_CONFIG_DEFAULTS)

    # ---------------- V/I column detection ----------------
    #
    # Kept separate from normalize_live_columns() (which is used by
    # ML training paths too) so this doesn't accidentally reshape a
    # non-live DataFrame. Matches common Voltage/Current header
    # variants including Data Streamer's descriptive form like
    # "Data In (From USB-SERIAL VOLT)".

    def _live_detect_vi_columns(self, df):
        """Returns (voltage_col_name, current_col_name), either being
        None if not found. Matches WHOLE WORDS in the header, so a
        column like "Timestamp" is never mistaken for current just
        because it contains the letters "AMP"."""

        import re

        volt_col = None
        curr_col = None

        for col in df.columns:

            clean = str(col).strip().upper()

            # skip PRISM's own helper columns and the temperature columns
            if clean.startswith("__") or clean in ("T1", "T2", "T3"):
                continue

            words = [w for w in re.split(r"[^A-Z0-9]+", clean) if w]

            # never treat a time column as V or I
            if any(w.startswith("TIME") or w == "DATE" for w in words):
                continue

            is_volt = (
                any(w.startswith("VOLT") for w in words)       # VOLT, VOLTS, VOLTAGE
                or words[:1] == ["V"]                           # "V", "V (V)"
            )

            is_curr = (
                any(w.startswith("CURRENT") for w in words)
                or any(w in ("AMP", "AMPS", "AMPERE", "AMPERES", "AMPERAGE") for w in words)
                or words[:1] == ["I"]                           # "I", "I (A)"
            )

            if volt_col is None and is_volt and not is_curr:
                volt_col = col
                continue

            if curr_col is None and is_curr and not is_volt:
                curr_col = col

        # Data Streamer names columns CH1, CH2, ... and cannot be told
        # they are "Voltage"/"Current". Convention (matches the Arduino
        # sketch order T1,T2,T3,V,I): CH4 = pack voltage, CH5 = current.
        def _channel(col, n):
            clean = str(col).strip().upper()
            idx = clean.find(f"CH{n}")
            if idx == -1:
                return False
            nxt = clean[idx + len(f"CH{n}"): idx + len(f"CH{n}") + 1]
            return not nxt.isdigit()

        if volt_col is None:
            volt_col = next((c for c in df.columns if _channel(c, 4)), None)

        if curr_col is None:
            curr_col = next((c for c in df.columns if _channel(c, 5)), None)

        return volt_col, curr_col

    def _live_ensure_monitor_sheet(self, book):
        """
        Make sure the workbook has a 'PRISM Monitor' sheet with the
        canonical header row. If the sheet already exists (previous
        session), leave its existing rows in place and just record
        how many are already there so appends continue from the
        bottom instead of overwriting. Called before the first append.
        """

        if self.live_monitor_sheet_ready:
            return

        sheet_name = "PRISM Monitor"

        try:
            existing_names = [s.name for s in book.sheets]
        except Exception:
            existing_names = []

        if sheet_name in existing_names:

            monitor_sheet = book.sheets[sheet_name]

            # count rows already present (skip header)
            try:

                anchor = monitor_sheet.range((1, 1))
                end_cell = anchor.end("down")
                last_row = end_cell.row

                if 1 < last_row < 900000:
                    self.live_written_count = last_row - 1
                else:
                    self.live_written_count = 0

            except Exception:

                self.live_written_count = 0

            # ensure headers match (write only if the top row is empty)
            try:
                top_row = monitor_sheet.range((1, 1), (1, len(self.PRISM_MONITOR_HEADERS))).value
            except Exception:
                top_row = None

            if not top_row or not isinstance(top_row, list) or not any(top_row):

                monitor_sheet.range((1, 1)).value = self.PRISM_MONITOR_HEADERS

        else:

            monitor_sheet = book.sheets.add(sheet_name, after=book.sheets[-1])
            monitor_sheet.range((1, 1)).value = self.PRISM_MONITOR_HEADERS
            self.live_written_count = 0

        self.live_monitor_sheet_ready = True

        # update the panel's counter chip with whatever was already there
        try:
            self.live_written_label.config(
                text=f"{self.live_written_count} rows written to PRISM Monitor sheet"
            )
        except Exception:
            pass

    def _live_build_agg_thresholds(self):
        """
        Derive the temperature bands (Normal / Warning / Critical) for
        the Avg Temp and Max Temp columns from the SAME training data
        the ML models learned on \u2014 so 'Avg = 60\u00b0C is critical' comes
        from the user's own reference dataset, not a hardcoded rule.

        Uses build_threshold_baseline() (already defined earlier in
        this file) on any of the trained sensor models and averages
        their band midpoints, so the bands reflect the pack as a
        whole rather than any single sensor.
        """

        if self.live_agg_thresholds is not None:
            return self.live_agg_thresholds

        if not hasattr(self, "live_models") or not self.live_models:
            return None

        band_stats = {}  # status_name -> list of (lower, upper)

        for sensor, model_data in self.live_models.items():

            rules = build_threshold_baseline(model_data)

            if not rules:
                continue

            for rule in rules:

                status_name = str(rule["status"])
                band_stats.setdefault(status_name, []).append(
                    (rule["lower"], rule["upper"])
                )

        if not band_stats:
            return None

        # collapse per-sensor bands to one average band per status
        averaged = {}

        for status_name, bands in band_stats.items():

            lowers = [b[0] for b in bands if b[0] is not None]
            uppers = [b[1] for b in bands if b[1] is not None]

            averaged[status_name] = {
                "lower": (sum(lowers) / len(lowers)) if lowers else None,
                "upper": (sum(uppers) / len(uppers)) if uppers else None,
            }

        self.live_agg_thresholds = averaged
        return averaged

    def _live_classify_aggregate(self, temperature):
        """Apply the derived Avg/Max Temp bands to one temperature."""

        thresholds = self._live_build_agg_thresholds()

        if not thresholds:
            return "--"

        # order the bands by their center so we walk them coldest -> hottest
        def band_center(band):

            lo = band["lower"] if band["lower"] is not None else -1e9
            hi = band["upper"] if band["upper"] is not None else 1e9

            return (lo + hi) / 2

        ordered = sorted(thresholds.items(), key=lambda item: band_center(item[1]))

        for name, band in ordered:

            lower_ok = (band["lower"] is None) or (temperature >= band["lower"])
            upper_ok = (band["upper"] is None) or (temperature < band["upper"])

            if lower_ok and upper_ok:
                return name

        return ordered[-1][0] if ordered else "--"

    def _live_apply_row_colors(self, monitor_sheet, sheet_row_1based,
                                statuses_per_sensor, avg_status, overall_status):
        """
        Cell-level color coding in the PRISM Monitor sheet so the
        Excel row visually matches the GUI chips. Each column that
        holds a status name gets a green/yellow/red fill based on
        the status_color() classification used everywhere else.
        Robust: if any color call fails (unusual Excel state), we
        silently skip \u2014 the row's data is still written.
        """

        excel_bad = (250, 100, 100)
        excel_warn = (255, 210, 80)
        excel_good = (140, 220, 150)
        excel_normal = None  # leave default fill

        def color_for_status(status_text):

            c = status_color(status_text)

            if c == THEME["bad"]:
                return excel_bad

            if c == THEME["warn"]:
                return excel_warn

            if c == THEME["good"]:
                return excel_good

            return excel_normal

        # column indices in the PRISM Monitor sheet (1-based):
        # 1 Time, 2 T1, 3 T1 Pred, 4 T2, 5 T2 Pred, 6 T3, 7 T3 Pred,
        # 8 Avg, 9 Avg Status, 10 Max, 11 Hottest, 12 Overall
        status_columns = {
            "T1": 3,
            "T2": 5,
            "T3": 7,
        }

        try:

            for sensor, col in status_columns.items():

                fill = color_for_status(statuses_per_sensor.get(sensor, ""))

                if fill is not None:
                    monitor_sheet.range((sheet_row_1based, col)).color = fill

            avg_fill = color_for_status(avg_status)

            if avg_fill is not None:
                monitor_sheet.range((sheet_row_1based, 9)).color = avg_fill

            overall_fill = color_for_status(overall_status)

            if overall_fill is not None:
                monitor_sheet.range((sheet_row_1based, 12)).color = overall_fill

        except Exception as error:
            print(f"[Arduino Bridge] cell coloring skipped: {error}")

    def _live_append_rows(self, timestamps, per_sensor_tables, voltages=None, currents=None):
        """
        For each new Data Streamer sample, write one row into the
        workbook's PRISM Monitor sheet. Beyond the temperature block
        (Time / T1 / T1 Pred / T2 / T2 Pred / T3 / T3 Pred / Avg /
        Avg Status / Max / Hottest / Overall Status), also computes
        and writes the battery + range block (Voltage / Current /
        SoC / SoH / Battery State / Range Est / Range Safe) using
        the formulas from Prism_Flowchart.pdf, driven directly by
        the Voltage and Current columns Arduino streams alongside
        T1/T2/T3.

        voltages / currents are per-sample lists aligned to
        `timestamps` and per_sensor_tables. Either may be None or
        contain None entries — in that case V/I/SoC/SoH/Range for
        that row are left blank.
        """

        if not per_sensor_tables:
            return

        if not XLWINGS_AVAILABLE or not self.live_file:
            return

        # locate the workbook so we can write to its PRISM Monitor sheet
        # (cached Book object - no scan of every open workbook per batch)
        target_book = self._live_get_book()

        if target_book is None:
            print("[Arduino Bridge] target workbook not accessible for writing")
            return

        try:
            self._live_ensure_monitor_sheet(target_book)
        except Exception as error:
            print(f"[Arduino Bridge] could not prepare PRISM Monitor sheet: {error}")
            return

        try:
            monitor_sheet = target_book.sheets["PRISM Monitor"]
        except Exception:
            return

        # read constants from the workbook (or create defaults). If
        # anything fails we get the fallback dict back, so calculations
        # never blow up over a missing sheet.
        # (re-read at most every 10 s: it was read from Excel on EVERY batch)
        cached_config = getattr(self, "_live_config_cache", None)

        if cached_config is not None and time.time() - cached_config[0] < 10.0:
            config = cached_config[1]
        else:
            config = self._live_read_config_from_workbook(target_book)
            self._live_config_cache = (time.time(), config)

        v_min = float(config.get("V_min", 30.0))
        v_max = float(config.get("V_max", 36.0))
        c_rated = float(config.get("C_rated_Ah", 10.0))
        wh_per_km = float(config.get("EnergyConsumption_Wh_per_km", 100.0))
        safety_factor = float(config.get("SafetyFactor", 0.8))

        # SoH state persists across calls so it decays gradually as
        # rows accumulate — mirrors the JSON tab's behaviour
        if not hasattr(self, "live_current_soh"):
            self.live_current_soh = float(config.get("SoH_start_percent", 100.0))

        soh_decay = float(config.get("SoH_decay_per_row", 0.001))
        soh_checkpoint_interval = int(config.get("SoH_checkpoint_interval_rows", 10))
        soh_checkpoint_extra = float(config.get("SoH_checkpoint_extra_drop", 0.010))
        soh_floor = float(config.get("SoH_floor_percent", 99.5))

        row_count = min(len(table) for table in per_sensor_tables.values())

        # normalize voltage / current lists to the exact row count
        if voltages is None or len(voltages) < row_count:
            voltages = list(voltages or []) + [None] * (row_count - len(voltages or []))

        if currents is None or len(currents) < row_count:
            currents = list(currents or []) + [None] * (row_count - len(currents or []))

        severity_rank = {THEME["good"]: 0, THEME["accent"]: 0, THEME["warn"]: 1, THEME["bad"]: 2}

        latest_display = None

        # Excel repaints after every single cell write unless told not to - the
        # biggest cost of writing a row. Off while the batch is written, and
        # ALWAYS switched back on afterwards.
        excel_app = None

        try:
            excel_app = target_book.app
            excel_app.screen_updating = False
        except Exception:
            excel_app = None

        try:

            for i in range(row_count):

                ts_text = self._live_format_timestamp(timestamps[i] if i < len(timestamps) else None)

                temps_by_sensor = {}
                statuses_by_sensor = {}
                worst_rank = 0

                for sensor in SENSORS:

                    row = per_sensor_tables[sensor].iloc[i]

                    temps_by_sensor[sensor] = float(row["Temperature"])
                    statuses_by_sensor[sensor] = str(row["RF Status"])

                    rank = severity_rank.get(status_color(row["RF Status"]), 0)

                    if rank > worst_rank:
                        worst_rank = rank

                avg_temp = sum(temps_by_sensor.values()) / len(temps_by_sensor)
                max_temp = max(temps_by_sensor.values())
                hottest_sensor = max(temps_by_sensor, key=temps_by_sensor.get)

                avg_status = self._live_classify_aggregate(avg_temp)

                avg_rank = severity_rank.get(status_color(avg_status), 0)
                overall_rank = max(worst_rank, avg_rank)

                overall_status = {0: "NORMAL", 1: "WARNING", 2: "CRITICAL"}.get(overall_rank, "--")

                # ---------- battery + range calculations (per PDF) ----------
                # Only compute if we actually got a Voltage this row.
                voltage_val = voltages[i] if i < len(voltages) else None
                current_val = currents[i] if i < len(currents) else None

                has_v = isinstance(voltage_val, (int, float)) and not pd.isna(voltage_val)
                has_i = isinstance(current_val, (int, float)) and not pd.isna(current_val)

                if has_v:

                    voltage_val = float(voltage_val)

                    # SoC = (V - V_min) / (V_max - V_min) * 100
                    v_span = v_max - v_min
                    if v_span > 0:
                        soc = max(0.0, min(100.0, (voltage_val - v_min) / v_span * 100.0))
                    else:
                        soc = 0.0

                    # SoH simulation: gradual decay per reading, with a
                    # steeper checkpoint drop every N readings, floored at
                    # soh_floor. This is simulated, not measured — actual SoH
                    # needs full charge-discharge cycle counting.
                    drop = soh_decay
                    if soh_checkpoint_interval > 0 and self.live_written_count > 0 and self.live_written_count % soh_checkpoint_interval == 0:
                        drop += soh_checkpoint_extra
                    self.live_current_soh = max(soh_floor, self.live_current_soh - drop)
                    soh = self.live_current_soh

                    # C_available = C_rated * SoH/100  (Ah)
                    c_available = c_rated * (soh / 100.0)

                    # E_available = V * C_available   (Wh)
                    e_available = voltage_val * c_available

                    # Range_estimated = E_available / EnergyConsumption/km  (km)
                    if wh_per_km > 0:
                        range_est = e_available / wh_per_km
                    else:
                        range_est = 0.0

                    # Range_safe = Range_estimated * SafetyFactor  (km)
                    range_safe = range_est * safety_factor


                else:

                    voltage_val = None
                    soc = None
                    soh = None
                    range_est = None
                    range_safe = None

                # ---------- write row into PRISM Monitor ----------
                next_row_1based = self.live_written_count + 2  # +1 for header, +1 to move past it

                row_values = [
                    ts_text,
                    round(temps_by_sensor["T1"], 2), str(statuses_by_sensor["T1"]).upper(),
                    round(temps_by_sensor["T2"], 2), str(statuses_by_sensor["T2"]).upper(),
                    round(temps_by_sensor["T3"], 2), str(statuses_by_sensor["T3"]).upper(),
                    round(avg_temp, 2), str(avg_status).upper(),
                    round(max_temp, 2), hottest_sensor,
                    overall_status,
                    # V/I + SoC/SoH/State + Range block
                    round(voltage_val, 3) if has_v else "",
                    round(float(current_val), 3) if has_i else "",
                    round(soc, 2) if soc is not None else "",
                    round(soh, 3) if soh is not None else "",
                    # Battery State column removed
                    round(range_est, 2) if range_est is not None else "",
                    round(range_safe, 2) if range_safe is not None else "",
                ]

                try:

                    monitor_sheet.range((next_row_1based, 1)).value = row_values

                    self._live_apply_row_colors(
                        monitor_sheet, next_row_1based,
                        statuses_by_sensor, avg_status, overall_status
                    )

                    # Battery State cell coloring removed

                    self.live_written_count += 1

                except Exception as error:

                    print(f"[Arduino Bridge] write failed for row {next_row_1based}: {error}")
                    continue

                # RF vs XGBoost confidence race -> "PRISM Model Race" sheet + charts
                self._race_write_row(target_book, ts_text, per_sensor_tables, i, avg_temp)

                latest_display = {
                    "time": ts_text,
                    "temps": temps_by_sensor,
                    "statuses": statuses_by_sensor,
                    "avg_temp": avg_temp,
                    "avg_status": avg_status,
                    "max_temp": max_temp,
                    "hottest_sensor": hottest_sensor,
                    "overall_status": overall_status,
                    "voltage": voltage_val,
                    "current": float(current_val) if has_i else None,
                    "soc": soc,
                    "soh": soh,
                    "battery_state": None,     # column removed from Excel
                    "range_est": range_est,
                    "range_safe": range_safe,
                }

        finally:

            if excel_app is not None:
                try:
                    excel_app.screen_updating = True
                except Exception:
                    pass

        # remember the newest range so the MAPS tab never has to ask Excel for it
        if latest_display is not None and latest_display.get("range_safe") is not None:
            self._live_last_range_safe = (time.time(), float(latest_display["range_safe"]))

        # update the compact GUI panel with just the newest processed row
        if latest_display is not None:
            self._live_update_compact_panel(latest_display)

            # overheat? -> PRISM plans the safe stop by itself
            try:
                self._maps_auto_assist_check(latest_display)
            except Exception as error:
                print(f"[RANGE ASSIST] auto-check skipped: {error}")

    # ============================================================
    # PRISM MODEL RACE  (Excel sheet + 2 live "dyno" charts)
    # ============================================================
    #
    # Live Arduino readings carry no ground-truth label, so per-reading
    # ACCURACY cannot be measured - that is what the held-out test split
    # is for. What CAN be measured per reading is CONFIDENCE: how sure
    # each model is of its own prediction (average over T1/T2/T3).
    #
    #   Chart 1 - confidence of RF vs XGBoost for every live reading
    #   Chart 2 - running score: the more confident model earns 1 point
    #             per reading (tie = 0.5 each), so both lines climb and
    #             the stronger model's line climbs faster - like a dyno.

    RACE_SHEET_NAME = "PRISM Model Race"

    RACE_HEADERS = [
        "Time", "RF Confidence (%)", "XGBoost Confidence (%)",   # A-C  -> chart 1
        "",                                                        # D   spacer
        "Time ", "RF Confidence Score", "XGBoost Confidence Score",  # E-G -> chart 2
        "T1 (\u00b0C)", "T2 (\u00b0C)", "T3 (\u00b0C)",               # H-J per-sensor temps
        "Avg Temp (\u00b0C)", "More Confident", "Agree?",          # K-M info
    ]

    RACE_CHART_REFRESH_EVERY = 8    # re-point the charts every N rows (each redraw is slow and grows with the data)

    RACE_TIE_MARGIN = 1.0           # confidence points; smaller gaps count as a tie

    def _live_ensure_race_sheet(self, book):
        """Create the race sheet + charts once per workbook, or pick up
        where a previous session left off."""

        if getattr(self, "live_race_ready", False):
            return

        names = [s.name for s in book.sheets]

        # a race sheet from an older PRISM version has a different column
        # layout: keep it (renamed) and start a fresh one so rows never mix
        if self.RACE_SHEET_NAME in names:

            try:
                old_head = book.sheets[self.RACE_SHEET_NAME].range(
                    (1, 1), (1, len(self.RACE_HEADERS))
                ).value or []
            except Exception:
                old_head = []

            expected = [h if h else None for h in self.RACE_HEADERS]
            actual = [h if h else None for h in list(old_head)]

            if actual != expected:

                n = 1
                while f"{self.RACE_SHEET_NAME} (old {n})" in names:
                    n += 1

                try:
                    book.sheets[self.RACE_SHEET_NAME].name = f"PRISM Model Race (old {n})"
                    names = [s.name for s in book.sheets]
                    print(f"[MODEL RACE] old-format sheet kept as 'PRISM Model Race (old {n})'")
                except Exception as error:
                    print(f"[MODEL RACE] could not rename old sheet: {error}")

        if self.RACE_SHEET_NAME in names:

            sheet = book.sheets[self.RACE_SHEET_NAME]

            # continue counting from existing rows
            try:
                last = sheet.range("A1").end("down").row
                self.live_race_count = last - 1 if 1 < last < 900000 else 0
            except Exception:
                self.live_race_count = 0

            self._race_rf_score = 0.0
            self._race_xgb_score = 0.0

            if self.live_race_count > 0:
                try:
                    r = self.live_race_count + 1
                    self._race_rf_score = float(sheet.range((r, 6)).value or 0)
                    self._race_xgb_score = float(sheet.range((r, 7)).value or 0)
                except Exception:
                    pass

        else:

            sheet = book.sheets.add(self.RACE_SHEET_NAME, after=book.sheets[-1])
            sheet.range((1, 1)).value = self.RACE_HEADERS

            try:
                sheet.range("A1:M1").api.Font.Bold = True
                sheet.range("A:M").column_width = 14
                sheet.range("D:D").column_width = 2
            except Exception:
                pass

            self.live_race_count = 0
            self._race_rf_score = 0.0
            self._race_xgb_score = 0.0

        # charts (create if missing)
        self._race_chart_conf = self._race_get_or_make_chart(
            sheet, "PRISMConfidenceRace", "O2",
            "Model confidence per live reading  (%)"
        )
        self._race_chart_score = self._race_get_or_make_chart(
            sheet, "PRISMScoreRace", "O26",
            "Confidence score (+1 only for a clear confidence lead; near-equal = tie)"
        )

        self.live_race_ready = True

        # real precision on LABELLED data (held-out test split)
        try:
            self._race_build_precision_sheet(book)
        except Exception as error:
            print(f"[PRECISION RACE] skipped: {error}")

    # ============================================================
    # PRISM PRECISION RACE  (real right/wrong on LABELLED readings)
    # ============================================================
    #
    # Precision needs a known correct answer. Live Arduino rows have
    # none, but the training dataset's held-out TEST split (20 %, never
    # used for training) does. It is rebuilt here exactly as
    # train_sensor() made it (same preprocessing, same split_data()
    # call, same random_state) WITHOUT modifying train_sensor().
    #
    # Every test reading, from every sensor, is replayed through both
    # models in temperature order (a dyno-style sweep, cold -> hot):
    # each model earns +1 only when its prediction matches the true
    # label. The line that climbs fastest is the more precise model.

    PRECISION_SHEET_NAME = "PRISM Precision Race"

    def _race_models(self):

        models = {}

        if getattr(self, "live_models", None):
            models.update(self.live_models)

        for s in SENSORS:
            if s not in models and s in getattr(self, "results", {}):
                models[s] = self.results[s]["model"]

        return models

    def _race_build_precision_sheet(self, book):

        if getattr(self, "live_precision_ready", False):
            return

        if self.PRECISION_SHEET_NAME in [sh.name for sh in book.sheets]:
            self.live_precision_ready = True       # already built earlier
            return

        from sklearn.metrics import precision_score, accuracy_score

        models = self._race_models()

        if not all(s in models for s in SENSORS):
            print("[PRECISION RACE] models not ready yet")
            return

        path = getattr(self, "training_file", None) or find_training_dataset()

        if not path:
            print("[PRECISION RACE] no training dataset found")
            return

        df = load_dataset(path)

        rows = []       # (temp, sensor, true, rf, xgb, rf_ok, xgb_ok)
        summary = []

        for sensor in SENSORS:

            md = models[sensor]
            classes = list(md["encoder"].classes_)

            # identical preprocessing to train_sensor()
            X = pd.DataFrame()
            X[sensor] = pd.to_numeric(df[sensor], errors="coerce")
            y = df[f"{sensor}_Status"]

            valid = X[sensor].notna() & y.notna()
            X = X.loc[valid].reset_index(drop=True)
            y = y.loc[valid].astype(str).reset_index(drop=True)

            y_enc = md["encoder"].transform(y)

            _, X_test, _, y_test = split_data(X, y_enc)

            y_test = np.asarray(y_test).astype(int)
            rf_pred = np.asarray(md["rf_model"].predict(X_test)).astype(int)
            xgb_pred = np.asarray(md["xgb_model"].predict(X_test)).astype(int)

            summary.append([
                sensor, int(len(y_test)),
                round(precision_score(y_test, rf_pred, average="macro", zero_division=0) * 100, 2),
                round(precision_score(y_test, xgb_pred, average="macro", zero_division=0) * 100, 2),
                round(accuracy_score(y_test, rf_pred) * 100, 2),
                round(accuracy_score(y_test, xgb_pred) * 100, 2),
                int((rf_pred != y_test).sum()),
                int((xgb_pred != y_test).sum()),
            ])

            for t, yt, rp, xp in zip(X_test[sensor].tolist(), y_test, rf_pred, xgb_pred):
                rows.append((
                    float(t), sensor,
                    str(classes[yt]).upper(), str(classes[rp]).upper(), str(classes[xp]).upper(),
                    rp == yt, xp == yt,
                ))

        rows.sort(key=lambda r: r[0])              # dyno sweep: cold -> hot

        sheet = book.sheets.add(self.PRECISION_SHEET_NAME, after=book.sheets[-1])

        # ---- per-reading table (A-G) + cumulative chart data (I-K) ----
        header = [
            "Temp (\u00b0C)", "Sensor", "True Status", "RF Prediction", "XGBoost Prediction",
            "RF Correct?", "XGBoost Correct?", "",
            "Temperature", "RF Correct (running)", "XGBoost Correct (running)",
        ]

        table = [header]
        rf_run = xgb_run = 0

        for t, sensor, true_s, rf_s, xgb_s, rf_ok, xgb_ok in rows:

            rf_run += 1 if rf_ok else 0
            xgb_run += 1 if xgb_ok else 0

            table.append([
                round(t, 2), sensor, true_s, rf_s, xgb_s,
                "\u2713" if rf_ok else "\u2717", "\u2713" if xgb_ok else "\u2717", None,
                f"{t:.1f}\u00b0C",        # text -> Excel uses it as the x-axis
                rf_run, xgb_run,
            ])

        sheet.range((1, 1)).value = table      # one bulk write (fast)

        n = len(table)

        # ---- summary table (M-T) ----
        sum_header = [
            "Sensor", "Test readings", "RF Precision %", "XGBoost Precision %",
            "RF Accuracy %", "XGBoost Accuracy %", "RF Misses", "XGBoost Misses",
        ]

        sum_rows = [sum_header] + summary

        total_rf_miss = sum(r[6] for r in summary)
        total_xgb_miss = sum(r[7] for r in summary)

        if total_rf_miss < total_xgb_miss:
            verdict = "Random Forest more precise on this data"
        elif total_xgb_miss < total_rf_miss:
            verdict = "XGBoost more precise on this data"
        else:
            verdict = "Tie \u2014 both equally precise on this data"

        sum_rows.append(["ALL", sum(r[1] for r in summary), None, None, None, None,
                         total_rf_miss, total_xgb_miss])
        sum_rows.append([verdict])

        sheet.range((1, 13)).value = sum_rows

        try:
            sheet.range("A1:K1").api.Font.Bold = True
            sheet.range("M1:T1").api.Font.Bold = True
            sheet.range((len(sum_rows), 13)).api.Font.Bold = True
            sheet.range("A:K").column_width = 13
            sheet.range("H:H").column_width = 2
            sheet.range("M:T").column_width = 15
        except Exception:
            pass

        # colour the misses red so they are easy to spot
        try:
            for r_idx, row in enumerate(table[1:], start=2):
                if row[5] == "\u2717":
                    sheet.range((r_idx, 6)).color = (250, 100, 100)
                if row[6] == "\u2717":
                    sheet.range((r_idx, 7)).color = (250, 100, 100)
        except Exception:
            pass

        # ---- chart: running correct count vs temperature sweep ----
        ch = self._race_get_or_make_chart(
            sheet, "PRISMPrecisionRace", f"M{len(sum_rows) + 3}",
            "Precision race: correct predictions on labelled test readings (cold \u2192 hot)"
        )

        if ch is not None:
            try:
                ch.set_source_data(sheet.range(f"I1:K{n}"))
            except Exception as error:
                print(f"[PRECISION RACE] chart source skipped: {error}")

        self.live_precision_ready = True

        print(f"[PRECISION RACE] {len(rows)} labelled readings \u2014 "
              f"RF misses {total_rf_miss}, XGBoost misses {total_xgb_miss}")

    def _race_get_or_make_chart(self, sheet, name, anchor_cell, title):

        try:
            for ch in sheet.charts:
                if ch.name == name:
                    return ch
        except Exception:
            pass

        try:

            anchor = sheet.range(anchor_cell)

            ch = sheet.charts.add(left=anchor.left, top=anchor.top, width=620, height=330)
            ch.name = name
            ch.chart_type = "line"

            try:
                api = ch.api[1]                 # Windows: (xl chart object, chart)
                api.HasTitle = True
                api.ChartTitle.Text = title
            except Exception:
                pass

            return ch

        except Exception as error:
            print(f"[MODEL RACE] chart creation skipped: {error}")
            return None

    def _race_refresh_charts(self, sheet, force=False):

        n = self.live_race_count + 1          # last filled row (header = row 1)

        if n < 2:
            return

        if not force and self.live_race_count % self.RACE_CHART_REFRESH_EVERY != 0:
            return

        for ch, rng in (
            (getattr(self, "_race_chart_conf", None), f"A1:C{n}"),
            (getattr(self, "_race_chart_score", None), f"E1:G{n}"),
        ):
            if ch is None:
                continue
            try:
                ch.set_source_data(sheet.range(rng))
            except Exception as error:
                print(f"[MODEL RACE] chart refresh skipped: {error}")

    def _race_write_row(self, book, ts_text, per_sensor_tables, i, avg_temp):
        """One live reading -> one race row. Never lets a race-sheet
        problem interrupt the main PRISM Monitor pipeline."""

        try:

            self._live_ensure_race_sheet(book)
            sheet = book.sheets[self.RACE_SHEET_NAME]

            rf_vals, xgb_vals, agree = [], [], True
            temps = {}

            for sensor in SENSORS:
                row = per_sensor_tables[sensor].iloc[i]
                temps[sensor] = round(float(row["Temperature"]), 2)
                rf_vals.append(float(row["RF Confidence"]))
                xgb_vals.append(float(row["XGBoost Confidence"]))
                if str(row["RF Status"]) != str(row["XGBoost Status"]):
                    agree = False

            rf_conf = sum(rf_vals) / len(rf_vals)
            xgb_conf = sum(xgb_vals) / len(xgb_vals)

            # dyno-style running score. A point is only earned for a
            # MEANINGFUL confidence lead: within 1 point, or both models
            # at >= 99 %, both are effectively certain -> tie. (With a
            # tiny margin, RF's 100 % vs XGBoost's 99.87 % handed RF a
            # point on every row even though the models were equal.)
            diff = rf_conf - xgb_conf

            if abs(diff) < self.RACE_TIE_MARGIN or (rf_conf >= 99.0 and xgb_conf >= 99.0):
                self._race_rf_score += 0.5
                self._race_xgb_score += 0.5
                leader = "Tie"
            elif diff > 0:
                self._race_rf_score += 1.0
                leader = "Random Forest"
            else:
                self._race_xgb_score += 1.0
                leader = "XGBoost"

            r = self.live_race_count + 2

            sheet.range((r, 1)).value = [
                ts_text, round(rf_conf, 2), round(xgb_conf, 2),
                None,
                ts_text, self._race_rf_score, self._race_xgb_score,
                temps.get("T1"), temps.get("T2"), temps.get("T3"),
                round(avg_temp, 2), leader, "Yes" if agree else "NO",
            ]

            try:
                colour = {
                    "Random Forest": (56, 214, 240),
                    "XGBoost": (192, 132, 252),
                }.get(leader)
                if colour:
                    sheet.range((r, 12)).color = colour
                if not agree:
                    sheet.range((r, 13)).color = (250, 100, 100)
            except Exception:
                pass

            self.live_race_count += 1

            self._race_refresh_charts(sheet, force=(self.live_race_count == 1))

        except Exception as error:
            print(f"[MODEL RACE] row skipped: {error}")

    def _classify_battery_state_from_soc(self, soc):
        """Bucket SoC into a short human-readable state name."""

        if soc > 90.0:
            return "FULL"
        if soc > 75.0:
            return "HIGH"
        if soc > 50.0:
            return "MEDIUM"
        if soc > 25.0:
            return "LOW"
        return "VERY LOW"      # charge level only - NOT the thermal status

    def _battery_state_rgb(self, state):
        """Excel RGB tuple for cell coloring by SoC severity."""

        return {
            "FULL":     (140, 220, 150),
            "HIGH":     (170, 230, 170),
            "MEDIUM":   (255, 235, 130),
            "LOW":      (255, 210, 80),
            "VERY LOW": (250, 100, 100),
            "CRITICAL": (250, 100, 100),     # rows written by older versions
        }.get(state)

    def _live_update_compact_panel(self, latest):
        """Refresh the small status card in the Arduino tab from
        `latest` — the most recent processed row we just wrote to
        Excel. Purely cosmetic; data itself lives in the workbook."""

        try:

            self.live_time_label.config(text=f"Time  \u2014  {latest['time']}")

            for sensor in SENSORS:

                chip = self.live_sensor_chips.get(sensor)

                if chip is None:
                    continue

                temp_value = latest["temps"].get(sensor)
                status_value = latest["statuses"].get(sensor, "")

                color = status_color(status_value)

                chip["temp"].config(
                    text=f"{temp_value:.2f}\u00b0C" if temp_value is not None else "--",
                    fg=color
                )

                chip["status"].config(text=str(status_value).upper(), fg=color)

            self.live_avg_label.config(
                text=f"{latest['avg_temp']:.2f}\u00b0C  \u00b7  {latest['avg_status'].upper()}",
                fg=status_color(latest["avg_status"])
            )

            self.live_max_label.config(
                text=f"{latest['max_temp']:.2f}\u00b0C",
                fg=THEME["text"]
            )

            self.live_hottest_label.config(
                text=str(latest["hottest_sensor"]),
                fg=THEME["accent"]
            )

            overall_color = status_color(latest["overall_status"])

            self.live_overall_label.config(
                text=str(latest["overall_status"]),
                fg=overall_color
            )

            self.live_written_label.config(
                text=f"{self.live_written_count} rows written to PRISM Monitor sheet"
            )

            # ---- V/I/SoC/SoH/Range chips (may not exist if the tab
            # was built before these were added; guard with hasattr) ----

            def _fmt(value, fmt="{:.2f}"):
                if value is None:
                    return "--"
                try:
                    return fmt.format(float(value))
                except (TypeError, ValueError):
                    return "--"

            if hasattr(self, "live_voltage_label") and self.live_voltage_label.winfo_exists():
                self.live_voltage_label.config(
                    text=_fmt(latest.get("voltage")),
                    fg=THEME["accent2"] if latest.get("voltage") is not None else THEME["text_dim"]
                )

            if hasattr(self, "live_current_label") and self.live_current_label.winfo_exists():
                if not self.LIVE_CURRENT_ENABLED:
                    self.live_current_label.config(text="OFF", fg=THEME["text_dim"])
                else:
                    self.live_current_label.config(
                        text=_fmt(latest.get("current")),
                        fg=THEME["accent"] if latest.get("current") is not None else THEME["text_dim"]
                    )

            if hasattr(self, "live_soc_label") and self.live_soc_label.winfo_exists():
                state_color = self._overview_battery_state_color(latest.get("battery_state") or "")
                self.live_soc_label.config(
                    text=_fmt(latest.get("soc"), fmt="{:.1f}"),
                    fg=state_color
                )

            if hasattr(self, "live_soh_label") and self.live_soh_label.winfo_exists():
                self.live_soh_label.config(
                    text=_fmt(latest.get("soh"), fmt="{:.3f}"),
                    fg=THEME["warn"] if latest.get("soh") is not None else THEME["text_dim"]
                )

            if hasattr(self, "live_state_label") and self.live_state_label.winfo_exists():
                bs = latest.get("overall_status") or "--"
                self.live_state_label.config(
                    text=bs,
                    fg=status_color(bs) if bs != "--" else THEME["text_dim"]
                )

            if hasattr(self, "live_range_label") and self.live_range_label.winfo_exists():
                self.live_range_label.config(
                    text=_fmt(latest.get("range_safe"), fmt="{:.2f}"),
                    fg=THEME["good"] if latest.get("range_safe") is not None else THEME["text_dim"]
                )

        except Exception as error:
            print(f"[Arduino Bridge] panel refresh skipped: {error}")

    # ============================================================
    # MAPS TAB
    # ============================================================
    #
    # Implements Prism_Flowchart.pdf steps 9-11:
    #   9.  Request permission for device GPS (in Tkinter, we fall
    #       back to public IP-based geolocation via ipinfo.io since
    #       Tk has no browser-style geolocation API).
    #   10. User picks a destination; we geocode via Nominatim
    #       (OpenStreetMap) and compute road distance via OSRM
    #       (both free, no API key). Google Maps alternative.
    #   11. Compare Range_safe (latest row of PRISM Monitor) with
    #       the calculated route distance. Optionally add a return
    #       trip so Distance_total = outbound + return.

    def create_maps_tab(self, parent):
        """Build the MAPS tab: GPS + destination + safe-range check
        with a real interactive map view (tkintermapview) or a
        stylised canvas fallback."""

        backdrop = GradientBackground(parent, top_hex=THEME["bg_panel"], bottom_hex=THEME["bg"])
        backdrop.place(relx=0, rely=0, relwidth=1, relheight=1)

        tab = backdrop.body
        tab_bg = tab["bg"]

        self.tab_frames["MAPS"] = backdrop

        # -------- header --------
        header_row = tk.Frame(tab, bg=tab_bg)
        header_row.pack(fill="x", padx=24, pady=(14, 6))

        tk.Label(
            header_row, text="\U0001f4cd  MAPS \u2014 GPS + SAFE-RANGE CHECK",
            font=("Arial", 18, "bold"), fg=THEME["accent"], bg=tab_bg
        ).pack(side="left")

        self.maps_status_dot = PulseDot(header_row, color=THEME["warn"])
        self.maps_status_dot.pack(side="right", padx=(0, 8))

        self.maps_status_label = tk.Label(
            header_row, text="READY", font=("Arial", 10, "bold"),
            fg=THEME["warn"], bg=tab_bg
        )
        self.maps_status_label.pack(side="right")

        # -------- info strip --------
        tk.Label(
            tab,
            text=(
                (
                    "Routing: OpenRouteService (API key loaded)"
                    if ORS_API_KEY else
                    "Routing: OSRM (no key \u2014 add ors_api_key.txt to use OpenRouteService)"
                )
                + "  \u00b7  Map: OpenStreetMap  \u00b7  Search: Photon  \u00b7  "
                "Press S anywhere to stop voice"
            ),
            font=("Consolas", 9), fg=THEME["text_dim"], bg=tab_bg,
            wraplength=1400, justify="left"
        ).pack(anchor="w", padx=24, pady=(0, 8))

        # -------- two-column layout: map (left) | controls (right) --------
        body = tk.Frame(tab, bg=tab_bg)
        body.pack(fill="both", expand=True, padx=24, pady=(0, 20))

        # LEFT COLUMN: big map view
        map_col = tk.Frame(body, bg=tab_bg)
        map_col.pack(side="left", fill="both", expand=True, padx=(0, 12))

        map_card = GlassPanel(
            map_col, fill_hex=THEME["bg_card"], radius=18, border_hex=THEME["accent"]
        )
        map_card.pack(fill="both", expand=True)

        map_head = tk.Frame(map_card.content, bg=THEME["bg_card"])
        map_head.pack(fill="x", padx=16, pady=(12, 6))

        tk.Label(
            map_head, text="\U0001f5fa\ufe0f  MAP VIEW",
            font=("Arial", 12, "bold"), fg=THEME["accent"], bg=THEME["bg_card"]
        ).pack(side="left")

        tk.Label(
            map_head,
            text=(
                "OpenStreetMap tiles" if TKINTERMAPVIEW_AVAILABLE
                else "Schematic route (install tkintermapview for real tiles)"
            ),
            font=("Consolas", 9), fg=THEME["text_dim"], bg=THEME["bg_card"]
        ).pack(side="left", padx=(12, 0))

        # actual map widget or fallback canvas
        map_holder = tk.Frame(map_card.content, bg=THEME["bg_card_alt"])
        map_holder.pack(fill="both", expand=True, padx=16, pady=(4, 16))

        self._maps_widget = None
        self._maps_fallback_canvas = None
        self._maps_origin_marker = None
        self._maps_dest_marker = None
        self._maps_path = None
        self._maps_map_holder = map_holder    # saved for deferred init
        self._maps_widget_ready = False

        # The map widget is NOT created here. tkintermapview downloads
        # tiles synchronously on the UI thread the moment its canvas
        # becomes visible, which freezes the entire app for several
        # seconds on first render. Instead, _maps_ensure_widget() is
        # called the first time the MAPS tab is shown, from a short
        # after() delay so Tkinter finishes the tab switch first.
        # A "Loading map…" label sits in the holder until then.
        self._maps_loading_label = tk.Label(
            map_holder, text="\U0001f5fa\ufe0f  Loading map\u2026",
            font=("Arial", 14), fg=THEME["text_dim"], bg=THEME["bg_card_alt"]
        )
        self._maps_loading_label.place(relx=0.5, rely=0.5, anchor="center")

        if not TKINTERMAPVIEW_AVAILABLE:
            # no tiles library: go straight to the fallback canvas
            self._maps_loading_label.destroy()
            self._maps_fallback_canvas = tk.Canvas(
                map_holder, bg=THEME["bg_card_alt"], highlightthickness=0
            )
            self._maps_fallback_canvas.pack(fill="both", expand=True)
            self._maps_widget_ready = True

            self._maps_fallback_canvas.bind(
                "<Configure>", lambda e: self._maps_redraw_fallback()
            )

        # -------- navigation HUD strip (below the map, inside the card) --------
        # Google-Maps style live readout: what's the next maneuver, how
        # far to it, current simulated speed, ETA to destination.
        # Populated per tick during navigation.
        hud_strip = tk.Frame(map_card.content, bg=THEME["bg_card_alt"], height=68)
        hud_strip.pack(fill="x", padx=16, pady=(0, 12))
        hud_strip.pack_propagate(False)

        # 4 equal info columns + 1 fixed column for nav buttons
        for i in range(4):
            hud_strip.grid_columnconfigure(i, weight=1, uniform="hud")

        hud_strip.grid_columnconfigure(4, weight=0)
        hud_strip.grid_rowconfigure(0, weight=1)

        # nav buttons live HERE (always visible under the map) instead
        # of at the bottom of the right column where they were hidden
        self._maps_hud_nav_slot = tk.Frame(hud_strip, bg=THEME["bg_card_alt"])
        self._maps_hud_nav_slot.grid(row=0, column=4, sticky="nse", padx=(4, 10), pady=10)

        # Google-Maps style turn banner — shown on top of the map only
        # while navigating (placed/hidden by the nav loop)
        self._maps_map_holder = map_holder

        self.maps_turn_banner = tk.Frame(map_holder, bg="#0f7a4a", cursor="arrow")

        self.maps_turn_arrow = tk.Label(
            self.maps_turn_banner, text="\u2b06",
            font=("Segoe UI Symbol", 30, "bold"),
            fg="#ffffff", bg="#0f7a4a", padx=14
        )
        self.maps_turn_arrow.pack(side="left", fill="y")

        banner_text_col = tk.Frame(self.maps_turn_banner, bg="#0f7a4a")
        banner_text_col.pack(side="left", fill="both", expand=True, padx=(0, 18), pady=8)

        self.maps_turn_dist = tk.Label(
            banner_text_col, text="",
            font=("Arial", 18, "bold"), fg="#ffffff", bg="#0f7a4a", anchor="w"
        )
        self.maps_turn_dist.pack(anchor="w")

        self.maps_turn_text = tk.Label(
            banner_text_col, text="",
            font=("Arial", 11, "bold"), fg="#d7ffe9", bg="#0f7a4a",
            anchor="w", justify="left", wraplength=520
        )
        self.maps_turn_text.pack(anchor="w")

        def make_hud_cell(col, title, initial="\u2014", value_color=None):

            cell = tk.Frame(hud_strip, bg=THEME["bg_card_alt"])
            cell.grid(row=0, column=col, sticky="nsew", padx=8, pady=8)

            tk.Label(
                cell, text=title,
                font=("Arial", 8, "bold"),
                fg=THEME["text_dim"], bg=THEME["bg_card_alt"]
            ).pack(anchor="w")

            value_label = tk.Label(
                cell, text=initial,
                font=("Consolas", 12, "bold"),
                fg=value_color or THEME["text"], bg=THEME["bg_card_alt"],
                anchor="w", justify="left"
            )
            value_label.pack(anchor="w", fill="x")

            return value_label

        self.maps_hud_next_label  = make_hud_cell(0, "NEXT MANEUVER", initial="Press START NAVIGATION",   value_color=THEME["text_dim"])
        self.maps_hud_dist_label  = make_hud_cell(1, "DISTANCE",      initial="\u2014",                    value_color=THEME["text_dim"])
        self.maps_hud_speed_label = make_hud_cell(2, "SPEED",         initial=f"{self.NAV_DEFAULT_SPEED_KMH} km/h", value_color=THEME["good"])
        self.maps_hud_eta_label   = make_hud_cell(3, "ETA",           initial="\u2014",                    value_color=THEME["text_dim"])

        # RIGHT COLUMN: controls + result
        controls_shell = tk.Frame(body, bg=tab_bg, width=440)
        controls_shell.pack(side="right", fill="y")
        controls_shell.pack_propagate(False)

        # scrollable so the lower cards (Range Assist, Route Analysis,
        # Directions) are always reachable even on shorter screens —
        # previously they were pushed off-screen with no way to scroll
        controls_scroll_outer, controls_col = make_scrollable_region(controls_shell, tab_bg)
        controls_scroll_outer.pack(fill="both", expand=True)

        # -------- MODE SWITCH --------
        # DRIVE        = normal car navigation: type where you want to go
        #                (e.g. "Technopark Phase 1") and follow the voice.
        # RANGE ASSIST = the PRISM overheat scenario: vehicle stopped,
        #                route to the nearest charger within safe range.
        mode_row = tk.Frame(controls_col, bg=tab_bg)
        mode_row.pack(fill="x", pady=(0, 10))

        mode_row.grid_columnconfigure(0, weight=1, uniform="mode")
        mode_row.grid_columnconfigure(1, weight=1, uniform="mode")

        self.maps_mode_drive_btn = tk.Label(
            mode_row, text="\U0001f9ed  DRIVE",
            font=("Arial", 11, "bold"), cursor="hand2", pady=10
        )
        self.maps_mode_drive_btn.grid(row=0, column=0, sticky="nsew", padx=(0, 4))
        self.maps_mode_drive_btn.bind("<Button-1>", lambda e: self._maps_set_mode("DRIVE"))

        self.maps_mode_range_btn = tk.Label(
            mode_row, text="\u26a0  RANGE ASSIST",
            font=("Arial", 11, "bold"), cursor="hand2", pady=10
        )
        self.maps_mode_range_btn.grid(row=0, column=1, sticky="nsew", padx=(4, 0))
        self.maps_mode_range_btn.bind("<Button-1>", lambda e: self._maps_set_mode("RANGE"))

        # -------- RANGE ASSIST card (the core PRISM scenario) --------
        # Battery overheats -> motor controller stops the vehicle ->
        # PRISM takes current GPS + Range_safe (from SoC/SoH) and routes
        # to the nearest EV charging station reachable within that range.
        range_card = GlassPanel(
            controls_col, fill_hex=THEME["bg_card"], radius=18, border_hex=THEME["warn"]
        )
        range_card.pack(fill="x", pady=(0, 10))
        self._maps_range_card = range_card

        range_inner = tk.Frame(range_card.content, bg=THEME["bg_card"])
        range_inner.pack(fill="x", padx=16, pady=16)

        tk.Label(
            range_inner, text="\U0001f50b RANGE ASSIST",
            font=("Arial", 11, "bold"), fg=THEME["warn"], bg=THEME["bg_card"]
        ).pack(anchor="w")

        tk.Label(
            range_inner,
            text="Overheat \u2192 safe range (SoC/SoH) \u2192 nearest\nservice centre reachable within that range",
            font=("Arial", 8), fg=THEME["text_dim"], bg=THEME["bg_card"],
            wraplength=330, justify="left"
        ).pack(anchor="w", pady=(2, 8))

        range_row = tk.Frame(range_inner, bg=THEME["bg_card"])
        range_row.pack(fill="x", pady=(0, 8))

        tk.Label(
            range_row, text="Live safe range:",
            font=("Arial", 9, "bold"), fg=THEME["text_dim"], bg=THEME["bg_card"]
        ).pack(side="left")

        self.maps_live_range_label = tk.Label(
            range_row, text="-- km",
            font=("Consolas", 11, "bold"), fg=THEME["text_dim"], bg=THEME["bg_card"]
        )
        self.maps_live_range_label.pack(side="left", padx=(6, 0))

        manual_row = tk.Frame(range_inner, bg=THEME["bg_card"])
        manual_row.pack(fill="x", pady=(0, 10))

        tk.Label(
            manual_row, text="Manual override (km):",
            font=("Arial", 9, "bold"), fg=THEME["text_dim"], bg=THEME["bg_card"]
        ).pack(side="left")

        self.maps_manual_range_entry = tk.Entry(
            manual_row, font=("Consolas", 11), width=8,
            bg=THEME["bg_card_alt"], fg=THEME["text"],
            insertbackground=THEME["text"], relief="flat"
        )
        self.maps_manual_range_entry.pack(side="left", padx=(6, 0), ipady=3)

        tk.Label(
            manual_row, text="(if no Arduino)",
            font=("Arial", 8), fg=THEME["text_dim"], bg=THEME["bg_card"]
        ).pack(side="left", padx=(6, 0))

        # automatic mode: react to CRITICAL status on its own
        self.maps_auto_assist_var = tk.BooleanVar(value=True)
        self._maps_auto_armed = True
        self._maps_auto_last_fire = 0.0

        tk.Checkbutton(
            range_inner,
            text="Auto: reroute by itself when PRISM detects overheating",
            variable=self.maps_auto_assist_var,
            font=("Arial", 9, "bold"), fg=THEME["good"], bg=THEME["bg_card"],
            activebackground=THEME["bg_card"], activeforeground=THEME["good"],
            selectcolor=THEME["bg_card_alt"], bd=0, highlightthickness=0
        ).pack(anchor="w", pady=(0, 10))

        GlowButton(
            range_inner, text="\u26a0  OVERHEAT STOP \u2192 SERVICE CENTRE",
            command=self._maps_range_assist,
            width=350, height=48,
            fill_hex=THEME["warn"], hover_hex=THEME["bad"],
            font=("Arial", 11, "bold")
        ).pack(anchor="w", pady=(0, 6))

        GlowButton(
            range_inner, text="\u25ef  SHOW REACHABLE AREA",
            command=self._maps_show_range_circle,
            width=350, height=40,
            fill_hex=THEME["bg_card_alt"], hover_hex=THEME["accent_dim"],
            text_color=THEME["warn"],
            font=("Arial", 10, "bold")
        ).pack(anchor="w")

        # -------- every reachable service centre, click one to go there --------
        tk.Label(
            range_inner, text="REACHABLE SERVICE CENTRES",
            font=("Arial", 9, "bold"), fg=THEME["warn"], bg=THEME["bg_card"]
        ).pack(anchor="w", pady=(14, 0))

        self.maps_assist_list_title = tk.Label(
            range_inner, text="Run OVERHEAT STOP to search \u2014 click a centre to navigate there.",
            font=("Arial", 8), fg=THEME["text_dim"], bg=THEME["bg_card"],
            wraplength=330, justify="left"
        )
        self.maps_assist_list_title.pack(anchor="w", pady=(0, 4))

        assist_wrap = tk.Frame(range_inner, bg=THEME["bg_card_alt"])
        assist_wrap.pack(fill="x")

        assist_scroll = ttk.Scrollbar(assist_wrap, orient="vertical")
        assist_scroll.pack(side="right", fill="y")

        self.maps_assist_list = tk.Listbox(
            assist_wrap, bg=THEME["bg_card_alt"], fg=THEME["text"],
            selectbackground=THEME["warn"], selectforeground="#031018",
            font=("Arial", 9), height=7, activestyle="none",
            relief="flat", borderwidth=0, highlightthickness=0,
            exportselection=False, yscrollcommand=assist_scroll.set
        )
        self.maps_assist_list.pack(side="left", fill="x", expand=True)
        assist_scroll.config(command=self.maps_assist_list.yview)

        self.maps_assist_list.bind("<<ListboxSelect>>", self._maps_on_assist_pick)

        self._maps_assist_items = []

        # periodically refresh the live range readout from the sheet
        self.root.after(1500, self._maps_refresh_live_range)

        # -------- GPS detection card (big, prominent) --------
        gps_card = GlassPanel(
            controls_col, fill_hex=THEME["bg_card"], radius=18, border_hex=THEME["accent"]
        )
        gps_card.pack(fill="x", pady=(0, 10))
        self._maps_gps_card = gps_card

        gps_inner = tk.Frame(gps_card.content, bg=THEME["bg_card"])
        gps_inner.pack(fill="x", padx=16, pady=16)

        tk.Label(
            gps_inner, text="\U0001f4cd CURRENT LOCATION",
            font=("Arial", 11, "bold"), fg=THEME["accent"], bg=THEME["bg_card"]
        ).pack(anchor="w")

        self.maps_current_label = tk.Label(
            gps_inner, text="Not detected", font=("Consolas", 10),
            fg=THEME["text_dim"], bg=THEME["bg_card"],
            wraplength=330, justify="left", anchor="w"
        )
        self.maps_current_label.pack(anchor="w", fill="x", pady=(6, 12))

        # BIG DETECT GPS button — properly sized this time
        GlowButton(
            gps_inner, text="\U0001f4e1  DETECT MY LOCATION",
            command=self._maps_detect_gps,
            width=350, height=48,
            fill_hex=THEME["accent"], hover_hex=THEME["accent2"],
            font=("Arial", 11, "bold")
        ).pack(anchor="w")

        # -------- destination card --------
        dest_card = GlassPanel(
            controls_col, fill_hex=THEME["bg_card"], radius=18, border_hex=THEME["accent2"]
        )
        dest_card.pack(fill="x", pady=(0, 10))
        self._maps_dest_card = dest_card

        dest_inner = tk.Frame(dest_card.content, bg=THEME["bg_card"])
        dest_inner.pack(fill="x", padx=16, pady=16)

        tk.Label(
            dest_inner, text="\U0001f3af DESTINATION",
            font=("Arial", 11, "bold"), fg=THEME["accent2"], bg=THEME["bg_card"]
        ).pack(anchor="w")

        self.maps_dest_entry = tk.Entry(
            dest_inner, font=("Consolas", 12),
            bg=THEME["bg_card_alt"], fg=THEME["text"],
            insertbackground=THEME["text"], relief="flat"
        )
        self.maps_dest_entry.pack(fill="x", pady=(6, 0), ipady=8)

        # autocomplete suggestion list (Photon-backed). Hidden until
        # the user starts typing; each key release re-triggers a
        # debounced lookup that populates this list.
        self.maps_suggest_frame = tk.Frame(dest_inner, bg=THEME["bg_card_alt"])

        self.maps_suggest_listbox = tk.Listbox(
            self.maps_suggest_frame,
            bg=THEME["bg_card_alt"], fg=THEME["text"],
            selectbackground=THEME["accent2"], selectforeground="#031018",
            font=("Arial", 10), height=5, activestyle="none",
            relief="flat", borderwidth=0, highlightthickness=0
        )
        self.maps_suggest_listbox.pack(fill="x", padx=1, pady=1)

        # stash lat/lon for each suggestion so selecting one skips
        # re-geocoding entirely
        self.maps_suggestions = []          # list of (display, lat, lon)
        self.maps_autocomplete_job = None
        self.maps_dest_locked = None        # (lat, lon) when a suggestion was picked

        self.maps_dest_entry.bind("<KeyRelease>", self._maps_on_dest_keypress)
        self.maps_suggest_listbox.bind("<<ListboxSelect>>", self._maps_on_suggestion_pick)
        self.maps_dest_entry.bind("<Return>", lambda e: self._maps_calculate_route())

        tk.Label(
            dest_inner, text="Type at least 3 characters \u2014 suggestions appear as you type",
            font=("Arial", 8), fg=THEME["text_dim"], bg=THEME["bg_card"]
        ).pack(anchor="w", pady=(6, 12))

        # round trip toggle
        self.maps_return_var = tk.BooleanVar(value=False)

        tk.Checkbutton(
            dest_inner, text="\u21c4  Round trip (include return journey)",
            variable=self.maps_return_var,
            font=("Arial", 10), fg=THEME["text"], bg=THEME["bg_card"],
            activebackground=THEME["bg_card"], activeforeground=THEME["text"],
            selectcolor=THEME["bg_card_alt"], bd=0, highlightthickness=0
        ).pack(anchor="w", pady=(0, 12))

        # calculate route button
        GlowButton(
            dest_inner, text="\u25b6  CALCULATE ROUTE",
            command=self._maps_calculate_route,
            width=350, height=48,
            fill_hex=THEME["accent2"], hover_hex=THEME["accent"],
            font=("Arial", 11, "bold")
        ).pack(anchor="w")

        # -------- CHARGING STOPS card (trip longer than the safe range) --------
        charge_card = GlassPanel(
            controls_col, fill_hex=THEME["bg_card"], radius=18, border_hex=THEME["good"]
        )
        charge_card.pack(fill="x", pady=(0, 10))
        self._maps_charge_card = charge_card

        charge_inner = tk.Frame(charge_card.content, bg=THEME["bg_card"])
        charge_inner.pack(fill="x", padx=16, pady=16)

        tk.Label(
            charge_inner, text="\u26a1 CHARGING STOPS",
            font=("Arial", 11, "bold"), fg=THEME["good"], bg=THEME["bg_card"]
        ).pack(anchor="w")

        tk.Label(
            charge_inner,
            text="Lists every charger near you or along your route, and plans the stops when the trip is longer than your safe range. Click a station to navigate to it.",
            font=("Arial", 8), fg=THEME["text_dim"], bg=THEME["bg_card"],
            wraplength=330, justify="left"
        ).pack(anchor="w", pady=(2, 8))

        full_row = tk.Frame(charge_inner, bg=THEME["bg_card"])
        full_row.pack(fill="x")

        tk.Label(
            full_row, text="Range after a full charge (km):",
            font=("Arial", 9, "bold"), fg=THEME["text_dim"], bg=THEME["bg_card"]
        ).pack(side="left")

        self.maps_full_range_entry = tk.Entry(
            full_row, font=("Consolas", 11), width=7,
            bg=THEME["bg_card_alt"], fg=THEME["text"],
            insertbackground=THEME["text"], relief="flat"
        )
        self.maps_full_range_entry.pack(side="left", padx=(6, 0), ipady=3)

        tk.Label(
            charge_inner, text="leave blank = same as your safe range",
            font=("Arial", 8), fg=THEME["text_dim"], bg=THEME["bg_card"]
        ).pack(anchor="w", pady=(2, 8))

        self.maps_charge_status = tk.Label(
            charge_inner, text="Calculate a route first.",
            font=("Arial", 9, "bold"), fg=THEME["text_dim"], bg=THEME["bg_card"],
            wraplength=330, justify="left"
        )
        self.maps_charge_status.pack(anchor="w", pady=(0, 6))

        charge_list_wrap = tk.Frame(charge_inner, bg=THEME["bg_card_alt"])
        charge_list_wrap.pack(fill="x")

        charge_scroll = ttk.Scrollbar(charge_list_wrap, orient="vertical")
        charge_scroll.pack(side="right", fill="y")

        self.maps_charge_list = tk.Listbox(
            charge_list_wrap, bg=THEME["bg_card_alt"], fg=THEME["text"],
            selectbackground=THEME["good"], selectforeground="#031018",
            font=("Arial", 9), height=8, activestyle="none",
            relief="flat", borderwidth=0, highlightthickness=0,
            exportselection=False, yscrollcommand=charge_scroll.set
        )
        self.maps_charge_list.pack(side="left", fill="x", expand=True)
        charge_scroll.config(command=self.maps_charge_list.yview)

        # clicking a station routes straight to it
        self.maps_charge_list.bind("<<ListboxSelect>>", self._maps_on_charge_pick)
        self._maps_charge_items = []

        GlowButton(
            charge_inner, text="\u26a1  FIND CHARGING STOPS",
            command=self._maps_plan_charging,
            width=350, height=42,
            fill_hex=THEME["good"], hover_hex=THEME["accent"],
            font=("Arial", 10, "bold")
        ).pack(anchor="w", pady=(10, 6))

        GlowButton(
            charge_inner, text="\U0001f9ed  ROUTE VIA THESE STOPS",
            command=self._maps_route_via_stops,
            width=350, height=42,
            fill_hex=THEME["bg_card_alt"], hover_hex=THEME["accent_dim"],
            text_color=THEME["good"],
            font=("Arial", 10, "bold")
        ).pack(anchor="w")

        self._maps_charge_plan = None
        self._maps_charge_markers = []

        # -------- result card --------
        result_card = GlassPanel(
            controls_col, fill_hex=THEME["bg_card"], radius=18, border_hex=THEME["good"]
        )
        result_card.pack(fill="both", expand=True)
        self._maps_result_card = result_card

        result_inner = tk.Frame(result_card.content, bg=THEME["bg_card"])
        result_inner.pack(fill="both", expand=True, padx=16, pady=16)

        tk.Label(
            result_inner, text="\U0001f4ca ROUTE ANALYSIS",
            font=("Arial", 11, "bold"), fg=THEME["good"], bg=THEME["bg_card"]
        ).pack(anchor="w", pady=(0, 10))

        def make_metric_row(parent_frame, label_text, initial="--"):

            row = tk.Frame(parent_frame, bg=THEME["bg_card"])
            row.pack(fill="x", pady=4)

            tk.Label(
                row, text=label_text, font=("Arial", 9, "bold"),
                fg=THEME["text_dim"], bg=THEME["bg_card"],
                anchor="w"
            ).pack(anchor="w")

            value_label = tk.Label(
                row, text=initial, font=("Consolas", 13, "bold"),
                fg=THEME["text"], bg=THEME["bg_card"], anchor="w"
            )
            value_label.pack(anchor="w")

            return value_label

        self.maps_route_distance_label = make_metric_row(result_inner, "Route distance (outbound)")
        self.maps_total_distance_label = make_metric_row(result_inner, "Total distance")
        self.maps_range_safe_label     = make_metric_row(result_inner, "Available safe range")
        self.maps_margin_label         = make_metric_row(result_inner, "Margin")

        # verdict banner
        self.maps_verdict_label = tk.Label(
            result_inner, text="",
            font=("Arial", 13, "bold"),
            fg=THEME["text_dim"], bg=THEME["bg_card"],
            wraplength=330, justify="left"
        )
        self.maps_verdict_label.pack(anchor="w", pady=(10, 0))

        # -------- turn-by-turn directions --------
        # Populated after CALCULATE ROUTE finishes. Two buttons on
        # top let F.R.I.D.A.Y. read them aloud or stop mid-speech.
        directions_head = tk.Frame(result_inner, bg=THEME["bg_card"])
        directions_head.pack(fill="x", pady=(14, 4))

        tk.Label(
            directions_head, text="\U0001f9ed  DIRECTIONS",
            font=("Arial", 10, "bold"), fg=THEME["accent"], bg=THEME["bg_card"]
        ).pack(side="left")

        # small speak/stop buttons in the header row
        speak_btn = tk.Label(
            directions_head, text=" \u25b6 SPEAK ",
            font=("Arial", 9, "bold"),
            fg="#031018", bg=THEME["good"], cursor="hand2",
            padx=8, pady=3
        )
        speak_btn.pack(side="right", padx=(4, 0))
        speak_btn.bind("<Button-1>", lambda e: self._maps_speak_directions())

        stop_speak_btn = tk.Label(
            directions_head, text=" \u25a0 QUIET ",
            font=("Arial", 9, "bold"),
            fg="#031018", bg=THEME["bad"], cursor="hand2",
            padx=8, pady=3
        )
        stop_speak_btn.pack(side="right")
        stop_speak_btn.bind("<Button-1>", lambda e: self._maps_stop_speaking())

        # scrollable listbox with the turn-by-turn steps
        dir_wrap = tk.Frame(result_inner, bg=THEME["bg_card_alt"])
        dir_wrap.pack(fill="both", expand=True, pady=(4, 8))

        dir_scroll = ttk.Scrollbar(dir_wrap, orient="vertical")
        dir_scroll.pack(side="right", fill="y")

        self.maps_dir_listbox = tk.Listbox(
            dir_wrap,
            bg=THEME["bg_card_alt"], fg=THEME["text"],
            selectbackground=THEME["accent"], selectforeground="#031018",
            font=("Arial", 10), height=6, activestyle="none",
            relief="flat", borderwidth=0, highlightthickness=0,
            yscrollcommand=dir_scroll.set
        )
        self.maps_dir_listbox.pack(side="left", fill="both", expand=True)
        dir_scroll.config(command=self.maps_dir_listbox.yview)

        # -------- LIVE NAVIGATION buttons --------
        # START (green) toggles with PAUSE/RESUME + STOP (red) once
        # a navigation session is running. Handled by
        # _nav_set_buttons_state which packs/unpacks the right ones.
        nav_btn_row = tk.Frame(self._maps_hud_nav_slot, bg=THEME["bg_card_alt"])
        nav_btn_row.pack(side="right")

        # simulation speed multiplier (1x / 5x / 20x) so long demo
        # routes don't take real-world time to drive
        self._nav_sim_mult = 1

        self.maps_sim_btn = tk.Label(
            nav_btn_row, text=" SIM 1\u00d7 ",
            font=("Arial", 9, "bold"),
            fg=THEME["text"], bg=THEME["bg_card"], cursor="hand2",
            padx=8, pady=8
        )
        self.maps_sim_btn.pack(side="right", padx=(6, 0))
        self.maps_sim_btn.bind("<Button-1>", lambda e: self._nav_cycle_sim_speed())

        self._nav_voice_muted = False

        self.maps_voice_btn = tk.Label(
            nav_btn_row, text=" \U0001f50a VOICE ON ",
            font=("Arial", 9, "bold"),
            fg=THEME["text"], bg=THEME["bg_card"], cursor="hand2",
            padx=8, pady=8
        )
        self.maps_voice_btn.pack(side="right", padx=(6, 0))
        self.maps_voice_btn.bind("<Button-1>", lambda e: self._nav_toggle_voice())

        self.maps_start_nav_btn = tk.Label(
            nav_btn_row, text="  \U0001f697  START NAVIGATION  ",
            font=("Arial", 11, "bold"),
            fg="#031018", bg=THEME["good"], cursor="hand2",
            padx=10, pady=8
        )
        self.maps_start_nav_btn.pack(side="left")
        self.maps_start_nav_btn.bind("<Button-1>", lambda e: self._maps_start_navigation())

        self.maps_pause_nav_btn = tk.Label(
            nav_btn_row, text=" \u23f8 PAUSE ",
            font=("Arial", 10, "bold"),
            fg="#031018", bg=THEME["warn"], cursor="hand2",
            padx=10, pady=8
        )
        # not packed initially — appears when nav is running
        self.maps_pause_nav_btn.bind("<Button-1>", lambda e: self._maps_pause_resume_navigation())

        self.maps_stop_nav_btn = tk.Label(
            nav_btn_row, text=" \u25a0 END ",
            font=("Arial", 10, "bold"),
            fg="#031018", bg=THEME["bad"], cursor="hand2",
            padx=10, pady=8
        )
        # not packed initially — appears when nav is running
        self.maps_stop_nav_btn.bind("<Button-1>", lambda e: self._maps_stop_navigation())

        # -------- state --------
        self.maps_current_lat = None
        self.maps_current_lon = None
        self.maps_current_name = None
        self.maps_dest_lat = None
        self.maps_dest_lon = None
        self.maps_dest_name = None
        self.maps_route_points = None      # list of (lat, lon) for the drawn path
        self.maps_directions = []          # list of {display, voice, dist_from_start, maneuver_type}
        self._maps_voice = None            # lazy VoiceEngine instance

        # navigation state (populated on START NAVIGATION)
        self._nav_running = False
        self._nav_paused = False
        self._nav_tick_job = None
        self._nav_vehicle_marker = None
        self._nav_segments = []
        self._nav_total_distance = 0.0
        self._nav_distance_covered = 0.0
        self._nav_last_position = None
        self._nav_announced = set()
        self._nav_start_wall = 0.0
        self._nav_pause_offset = 0.0
        self._nav_pause_started = None
        self._nav_speed_kmh = self.NAV_DEFAULT_SPEED_KMH
        self._nav_last_tick_wall = 0.0
        self._nav_announced_far = set()
        self._nav_announced_near = set()
        self._maps_range_circle = None     # reachable-area ring on the map
        self._maps_range_center = None

        # start in normal DRIVE mode; size every card to its content so
        # nothing gets clipped (they were stuck at Tk's default height)
        self._maps_mode = None
        self._maps_set_mode("DRIVE")

    # -------- CHARGING STOPS: GUI flow --------

    def _maps_charge_set_status(self, text, colour=None):

        try:
            self.maps_charge_status.config(text=text, fg=colour or THEME["text_dim"])
            self.root.after_idle(self._maps_resize_cards)
        except (tk.TclError, AttributeError):
            pass

    def _maps_charge_clear(self):

        self._maps_charge_plan = None
        self._maps_charge_items = []

        try:
            self.maps_charge_list.delete(0, tk.END)
        except (tk.TclError, AttributeError):
            pass

        for marker in getattr(self, "_maps_charge_markers", []):
            try:
                marker.delete()
            except Exception:
                pass

        self._maps_charge_markers = []

    def _maps_charge_after_route(self, range_safe, trip_km):
        """Called right after a route is calculated: decide whether the
        trip needs charging stops and, if so, plan them automatically."""

        # the driver just clicked a station in the list -> keep that list
        if getattr(self, "_maps_keep_charge_list", False):
            self._maps_keep_charge_list = False
            return

        self._maps_charge_clear()
        self._maps_via_active = False

        if getattr(self, "_maps_mode", "DRIVE") != "DRIVE":
            return

        if range_safe is None:
            self._maps_charge_set_status(
                "Needs a safe range (live Arduino data, or type one in Range Assist \u2192 Manual override). "
                "You can still press FIND CHARGING STOPS to list chargers on your route."
            )
            return

        if trip_km <= range_safe:
            self._maps_charge_set_status(
                f"\u2713 Trip ({trip_km:.1f} km) is within your safe range ({range_safe:.1f} km) \u2014 "
                f"no charging stops needed. Press FIND CHARGING STOPS to list chargers on your route anyway.",
                THEME["good"]
            )
            return

        self._maps_charge_set_status(
            f"Trip {trip_km:.1f} km is longer than your safe range {range_safe:.1f} km \u2014 looking for chargers\u2026",
            THEME["warn"]
        )

        self.root.after(300, lambda: self._maps_plan_charging(auto=True))

    def _maps_plan_charging(self, auto=False):
        """List EVERY charger and plan the stops. With a route: chargers
        along the road (+ the stop plan when the trip is longer than the
        range). Without a route: chargers around the current location."""

        if str(getattr(self, "_maps_last_overall_status", "")).upper() in self.AUTO_ASSIST_TRIGGER_STATUSES:
            self._maps_charge_set_status(
                "\u26a0 The battery is overheating \u2014 charging would add heat. "
                "Use RANGE ASSIST to reach a service centre instead.",
                THEME["bad"]
            )
            return

        pts = getattr(self, "maps_route_points", None)
        has_route = bool(pts and len(pts) >= 2)

        if not has_route and self.maps_current_lat is None:
            self._maps_charge_set_status(
                "Press DETECT MY LOCATION first \u2014 then this lists the chargers near you.",
                THEME["warn"]
            )
            return

        range_now, _source = self._maps_get_effective_range()
        have_range = range_now is not None and range_now > 0

        try:
            full_text = self.maps_full_range_entry.get().strip()
            full_range = float(full_text) if full_text else (range_now or 0.0)
        except ValueError:
            self._maps_charge_set_status("'Range after a full charge' must be a number.", THEME["bad"])
            return

        round_trip = bool(self.maps_return_var.get())

        self._maps_charge_set_status("Searching for charging stations\u2026", THEME["warn"])

        if has_route:

            segments = self._nav_compute_segments(pts)
            route_km = segments[-1] / 1000.0
            origin = None

        else:

            segments, route_km = None, 0.0
            origin = (self.maps_current_lat, self.maps_current_lon)

            # a sensible look-around radius: the safe range, kept between 5 and 30 km
            radius_km = min(max(range_now if have_range else 10.0, 5.0), 30.0)

        def worker():

            try:

                if has_route:

                    chargers = self._maps_find_chargers_along(pts, segments)

                    if have_range and full_range > 0:
                        plan = self._charge_plan(route_km, chargers, range_now, full_range, round_trip)
                    else:
                        plan = {"ok": True, "stops": [], "reason": "no range",
                                "trip_km": route_km * (2 if round_trip else 1)}

                    plan.update(mode="route", chargers=chargers)

                else:

                    chargers = self._maps_find_chargers_near(origin[0], origin[1], radius_km)

                    plan = {"ok": True, "stops": [], "reason": "near", "trip_km": 0.0,
                            "mode": "near", "chargers": chargers, "radius_km": radius_km}

                plan["found"] = len(chargers)
                plan["range_now"] = range_now or 0.0
                plan["full_range"] = full_range
                plan["round_trip"] = round_trip
                plan["have_range"] = have_range

                self.root.after(0, lambda: self._maps_charge_apply(plan))

            except Exception as error:

                def _fail(error=error):
                    self._maps_charge_set_status(f"Charger search failed: {error}", THEME["bad"])
                    self._nav_say("I could not search for charging stations right now.")

                self.root.after(0, _fail)

        threading.Thread(target=worker, daemon=True).start()

    def _maps_charge_render_list(self, plan):
        """One row per charger (ALL of them), planned stops marked \u26a1N.
        Rows are clickable: _maps_on_charge_pick routes to the one clicked."""

        chargers = list(plan.get("chargers") or [])
        mode = plan.get("mode", "route")

        stop_no = {}

        for i, st in enumerate(plan.get("stops") or [], start=1):
            stop_no.setdefault((round(st["lat"], 5), round(st["lon"], 5)), i)

        LIMIT = 80
        shown = chargers[:LIMIT]

        self._maps_charge_items = list(shown)

        try:

            self.maps_charge_list.delete(0, tk.END)

            for rank, c in enumerate(shown, start=1):

                name = c["name"] if len(c["name"]) <= 28 else c["name"][:27] + "\u2026"
                k = stop_no.get((round(c["lat"], 5), round(c["lon"], 5)))

                if mode == "near":
                    row = f"{rank}. {name} \u00b7 {c['dist_km']:.1f} km"
                else:
                    tail = f" \u00b7 +{c['detour_km']:.1f} km" if c["off_km"] >= 0.3 else ""
                    mark = f"\u26a1{k} " if k else "   "
                    row = f"{mark}{name} \u00b7 km {c['pos_km']:.0f}{tail}"

                self.maps_charge_list.insert(tk.END, row)

                if k:
                    self.maps_charge_list.itemconfig(tk.END, fg=THEME["good"])

            if len(chargers) > LIMIT:
                self.maps_charge_list.insert(tk.END, f"\u2026 and {len(chargers) - LIMIT} more not shown")
                self.maps_charge_list.itemconfig(tk.END, fg=THEME["text_dim"])

        except (tk.TclError, AttributeError):
            pass

    def _maps_charge_apply(self, plan):
        """Show the result: the full charger list, the stop plan, status, voice."""

        self._maps_charge_plan = plan
        stops = plan["stops"]
        found = plan.get("found", 0)

        self._maps_charge_render_list(plan)

        if plan.get("mode") == "near":

            if found:
                self._maps_charge_set_status(
                    f"\u26a1 {found} charging station{'s' if found != 1 else ''} within "
                    f"{plan['radius_km']:.0f} km of you, nearest first. Click one to navigate there.",
                    THEME["good"]
                )
            else:
                self._maps_charge_set_status(
                    f"No charging stations found within {plan['radius_km']:.0f} km on OpenStreetMap.",
                    THEME["warn"]
                )

            return

        trip_km = plan["trip_km"]
        click_hint = "Click any station to navigate straight to it."

        if plan["ok"] and stops:

            word = "stop" if len(stops) == 1 else "stops"

            self._maps_charge_set_status(
                f"\u2713 {len(stops)} charging {word} needed for this {trip_km:.0f} km trip "
                f"(safe range {plan['range_now']:.0f} km, {plan['full_range']:.0f} km after a full charge). "
                f"{found} charger{'s' if found != 1 else ''} on the route \u2014 \u26a1 marks the planned stops. {click_hint}",
                THEME["good"]
            )

            self._maps_draw_charge_markers(stops)

            self._nav_say(
                f"This trip is {trip_km:.0f} kilometers, longer than your safe range of "
                f"{plan['range_now']:.0f}. I found {len(stops)} charging {word}. "
                f"First: {stops[0]['name']}, at kilometer {stops[0]['pos_km']:.0f}. "
                f"Press route via these stops to navigate through them, or pick any station from the list."
            )

        elif plan["ok"] and not plan.get("have_range", True):

            self._maps_charge_set_status(
                f"{found} charger{'s' if found != 1 else ''} along your route "
                f"{'are' if found != 1 else 'is'} listed. The safe range is unknown (no Arduino data or manual value), "
                f"so no stop plan was made. {click_hint}",
                THEME["warn"]
            )

        elif plan["ok"]:

            if found:
                msg = (
                    f"\u2713 No charging stops needed \u2014 the trip is within your safe range. "
                    f"{found} charger{'s' if found != 1 else ''} along your route are listed anyway. {click_hint}"
                )
            else:
                msg = "\u2713 No charging stops needed, and no chargers are listed on OpenStreetMap along this route."

            self._maps_charge_set_status(msg, THEME["good"])

        else:

            partial = f" ({len(stops)} stop{'s' if len(stops) != 1 else ''} planned before the gap)" if stops else ""

            self._maps_charge_set_status(
                f"\u2717 Can't complete this trip on your range: {plan['reason']}.{partial} "
                f"{found} charger{'s' if found != 1 else ''} found along the road (listed below). "
                f"Pick a nearer destination, or charge before leaving.",
                THEME["bad"]
            )

            if stops:
                self._maps_draw_charge_markers(stops)

            self._nav_say(
                "I could not find enough chargers along this route to complete the trip "
                "on your current range. Please charge before leaving or choose a nearer destination."
            )

    def _maps_on_charge_pick(self, event=None):
        """A charger was clicked: route to it."""

        try:
            sel = self.maps_charge_list.curselection()
        except (tk.TclError, AttributeError):
            return

        if not sel:
            return

        items = getattr(self, "_maps_charge_items", [])

        if sel[0] >= len(items):
            return                              # the "... and N more" footer row

        c = items[sel[0]]

        # keep this list on screen while the new route is calculated
        self._maps_keep_charge_list = True

        self._nav_say(f"Routing to {c['name']}.")
        self._maps_go_to_place(c["lat"], c["lon"], c["name"], autostart=False)

    def _maps_draw_charge_markers(self, stops):

        # markers are decoration: a map-widget problem must never break the list/status
        if getattr(self, "_maps_widget", None) is None:
            return

        for i, st in enumerate(stops, start=1):

            try:
                marker = self._maps_widget.set_marker(
                    st["lat"], st["lon"],
                    text=f"\u26a1 {i}. {st['name']}",
                    marker_color_circle="#4ade80",
                    marker_color_outside="#22c55e",
                )
                self._maps_charge_markers.append(marker)
            except Exception as error:
                print(f"[CHARGING] marker skipped: {error}")

    def _maps_route_via_stops(self):
        """Re-route origin -> charging stop(s) -> destination."""

        plan = getattr(self, "_maps_charge_plan", None)

        if not plan or not plan.get("stops"):
            messagebox.showinfo(
                "No Charging Stops",
                "Plan the charging stops first (FIND CHARGING STOPS)."
            )
            return

        outbound = sorted(
            [s for s in plan["stops"] if s["leg"] == "outbound"],
            key=lambda s: s["pos_km"]
        )

        if not outbound:
            messagebox.showinfo(
                "Return Trip Only",
                "All planned charging happens on the way back. The outbound route needs no stop."
            )
            return

        if self.maps_current_lat is None or getattr(self, "maps_dest_lat", None) is None:
            messagebox.showinfo("Route Needed", "Calculate a route first.")
            return

        if getattr(self, "_nav_running", False):
            self._maps_stop_navigation()

        via = [(s["lat"], s["lon"]) for s in outbound]
        names = [s["name"] for s in outbound]

        olat, olon = self.maps_current_lat, self.maps_current_lon
        dlat, dlon = self.maps_dest_lat, self.maps_dest_lon

        self._maps_set_status("ROUTING VIA STOPS\u2026", THEME["warn"])

        def worker():

            try:

                distance_m, points, directions, engine = self._maps_fetch_route(
                    olat, olon, dlat, dlon, via=via, via_names=names
                )

                self.root.after(0, lambda: self._maps_via_apply(distance_m, points, directions, outbound))

            except Exception as error:

                def _fail(error=error):
                    self._maps_set_status("ROUTE FAILED", THEME["bad"])
                    self._maps_charge_set_status(f"Could not route via the stops: {error}", THEME["bad"])

                self.root.after(0, _fail)

        threading.Thread(target=worker, daemon=True).start()

    def _maps_via_apply(self, distance_m, points, directions, stops):

        self.maps_route_points = points
        self.maps_directions = directions
        self._maps_via_active = True

        km = distance_m / 1000.0

        try:
            self.maps_route_distance_label.config(
                text=f"{km:.2f} km  \u2014  via {len(stops)} charging stop{'s' if len(stops) != 1 else ''}",
                fg=THEME["text"]
            )
        except (tk.TclError, AttributeError):
            pass

        if self._maps_widget is not None and self.maps_dest_lat is not None:
            self._maps_place_dest_marker_and_path(
                self.maps_dest_lat, self.maps_dest_lon, self.maps_dest_name or "", points
            )

        self._maps_render_directions(directions)
        self._maps_set_status("ROUTE VIA STOPS", THEME["good"])

        self._maps_charge_set_status(
            f"\u2713 Route updated: {km:.1f} km via {len(stops)} charging "
            f"stop{'s' if len(stops) != 1 else ''}. Press START NAVIGATION \u2014 PRISM pauses at each stop.",
            THEME["good"]
        )

    def _nav_hit_charging_stop(self, index, entry):
        """Navigation reached a charging stop: pause until the driver
        has charged and presses RESUME."""

        self._nav_paused = True

        self._nav_say(
            f"You have reached charging stop {index + 1}. "
            f"Charge the battery, then press resume to continue."
        )

        self._maps_set_status("AT CHARGING STOP \u2014 PRESS RESUME", THEME["good"])
        self._nav_set_buttons_state(navigating=True)

        try:
            self.maps_hud_next_label.config(text=entry.get("voice", "Charging stop"), fg=THEME["good"])
        except (tk.TclError, AttributeError):
            pass

    # -------- clickable lists: go straight to the place that was clicked --------

    def _maps_go_to_place(self, lat, lon, label, autostart):
        """Set a place as the destination and route to it from the current
        location (same as picking it from the destination suggestions)."""

        if self.maps_current_lat is None:
            messagebox.showinfo("Location Needed", "Press DETECT MY LOCATION first.")
            return

        if getattr(self, "_nav_running", False):
            self._maps_stop_navigation()

        self.maps_dest_entry.delete(0, tk.END)
        self.maps_dest_entry.insert(0, label)
        self.maps_dest_locked = (lat, lon, label)
        self.maps_return_var.set(False)

        self._maps_autostart_nav = bool(autostart)
        self._maps_calculate_route()

    def _maps_assist_list_clear(self, message=None):

        self._maps_assist_items = []

        try:
            self.maps_assist_list.delete(0, tk.END)
            if message is not None:
                self.maps_assist_list_title.config(text=message)
        except (tk.TclError, AttributeError):
            pass

    def _maps_assist_list_fill(self, r):
        """Fill the Range Assist list with EVERY reachable centre, nearest
        first; the one PRISM chose is starred."""

        items = list(r["reachable"])
        best = r["best"]

        self._maps_assist_items = items

        try:

            self.maps_assist_list.delete(0, tk.END)

            for i, c in enumerate(items, start=1):

                name = c["name"] if len(c["name"]) <= 26 else c["name"][:25] + "\u2026"
                ev = " (EV)" if c.get("ev") else ""
                star = "\u2605" if c is best else "  "

                self.maps_assist_list.insert(tk.END, f"{star} {i}. {name}{ev} \u00b7 {c['road_km']:.1f} km")

                if c is best:
                    self.maps_assist_list.itemconfig(tk.END, fg=THEME["warn"])

            where = str(r["name"]).split(",")[0]

            self.maps_assist_list_title.config(
                text=(
                    f"{len(items)} service centre{'s' if len(items) != 1 else ''} within "
                    f"{r['range_km']:.1f} km{self._maps_assumed_note()} of {where} (by road, nearest first). "
                    "\u2605 = chosen. Click any to navigate there instead."
                )
            )

        except (tk.TclError, AttributeError):
            pass

    def _maps_on_assist_pick(self, event=None):

        try:
            sel = self.maps_assist_list.curselection()
        except (tk.TclError, AttributeError):
            return

        if not sel:
            return

        items = getattr(self, "_maps_assist_items", [])

        if sel[0] >= len(items):
            return

        c = items[sel[0]]

        label = c["name"] + ("  (EV)" if c.get("ev") else "")

        self._nav_say(f"Navigating to {c['name']}, {c['road_km']:.1f} kilometers away.")

        # emergency list: start guidance straight away
        self._maps_go_to_place(c["lat"], c["lon"], label, autostart=True)

    # -------- DRIVE / RANGE ASSIST mode switch --------

    def _maps_set_mode(self, mode):
        """DRIVE: current location + destination search + route/nav.
        RANGE: overheat Range Assist + current location + route/nav.
        Cards are re-packed in a fixed order for each mode."""

        self._maps_mode = mode

        cards = {
            "range":  getattr(self, "_maps_range_card", None),
            "gps":    getattr(self, "_maps_gps_card", None),
            "dest":   getattr(self, "_maps_dest_card", None),
            "charge": getattr(self, "_maps_charge_card", None),
            "result": getattr(self, "_maps_result_card", None),
        }

        order = ["gps", "dest", "charge", "result"] if mode == "DRIVE" else ["range", "gps", "result"]

        try:

            for card in cards.values():
                if card is not None:
                    card.pack_forget()

            for key in order:
                card = cards[key]
                if card is not None:
                    card.pack(fill="x", pady=(0, 10))

            on_drive = mode == "DRIVE"

            self.maps_mode_drive_btn.config(
                bg=THEME["accent"] if on_drive else THEME["bg_card"],
                fg="#031018" if on_drive else THEME["text_dim"],
            )
            self.maps_mode_range_btn.config(
                bg=THEME["warn"] if not on_drive else THEME["bg_card"],
                fg="#031018" if not on_drive else THEME["text_dim"],
            )

        except (tk.TclError, AttributeError):
            pass

        self._maps_resize_cards()

    def _maps_resize_cards(self):
        """Size each right-column card to fit its content. Without this
        the cards kept Tk's default canvas height and clipped their
        bottom rows (e.g. the SHOW REACHABLE AREA button)."""

        extras = {
            "_maps_range_card": 8,
            "_maps_gps_card": 8,
            "_maps_dest_card": 8,
            "_maps_charge_card": 8,
            "_maps_result_card": 24,
        }

        for attr, extra in extras.items():

            card = getattr(self, attr, None)

            if card is None:
                continue

            try:
                card.autosize(extra=extra)
            except (tk.TclError, AttributeError):
                pass

    def _maps_set_status(self, text, color=None):
        try:
            if color:
                self.maps_status_dot.color = color
                self.maps_status_label.config(text=text, fg=color)
            else:
                self.maps_status_label.config(text=text)
        except Exception:
            pass

        try:
            self.root.after_idle(self._maps_resize_cards)
        except Exception:
            pass

    # -------- Photon autocomplete (Google Places-style suggestions) --------
    #
    # OpenStreetMap's Nominatim (used for the actual geocoding of a
    # picked place) is NOT built for as-you-type search — it can't
    # find partial names like "mar" -> "Mar Baselios College".
    # Photon (photon.komoot.io) is a companion free service built
    # exactly for that: it indexes OSM data specifically for
    # autocomplete, biases results by lat/lon when supplied, and
    # returns rich place data (name + city + country) per suggestion.
    # We debounce keystrokes so we don't spam the server on every
    # letter typed.

    def _maps_on_dest_keypress(self, event=None):
        """Schedule a debounced Photon lookup for the current entry text."""

        # any real typing invalidates a previously-locked suggestion
        # (user is editing again) — force a fresh geocode next time
        self.maps_dest_locked = None

        if self.maps_autocomplete_job is not None:
            try:
                self.root.after_cancel(self.maps_autocomplete_job)
            except Exception:
                pass

        self.maps_autocomplete_job = self.root.after(350, self._maps_do_autocomplete)

    def _maps_do_autocomplete(self):
        """Query Photon in a background thread with the current entry text."""

        self.maps_autocomplete_job = None

        query = self.maps_dest_entry.get().strip()

        if len(query) < 3:
            self._maps_hide_suggestions()
            return

        origin_lat = self.maps_current_lat
        origin_lon = self.maps_current_lon

        def worker():

            try:

                import urllib.request
                import urllib.parse
                import json as json_module

                params = {"q": query, "limit": "5"}

                # bias results toward the user's detected GPS location
                # so local places rank first (city colleges, hospitals,
                # nearby streets) instead of famous places worldwide
                if origin_lat is not None and origin_lon is not None:
                    params["lat"] = str(origin_lat)
                    params["lon"] = str(origin_lon)

                url = "https://photon.komoot.io/api/?" + urllib.parse.urlencode(params)

                req = urllib.request.Request(
                    url, headers={"User-Agent": "PRISM/1.0 (educational project)"}
                )

                with urllib.request.urlopen(req, timeout=6) as response:
                    payload = json_module.loads(response.read().decode("utf-8"))

                suggestions = []

                for feat in payload.get("features", []):

                    props = feat.get("properties", {}) or {}
                    coords = feat.get("geometry", {}).get("coordinates", []) or []

                    if len(coords) < 2:
                        continue

                    lon, lat = float(coords[0]), float(coords[1])

                    # human-readable label: e.g. "Mar Baselios College, Thiruvananthapuram, IN"
                    name_parts = [
                        props.get("name"),
                        props.get("city") or props.get("town") or props.get("village"),
                        props.get("state"),
                        props.get("country"),
                    ]
                    name_parts = [p for p in name_parts if p]

                    display = ", ".join(name_parts) if name_parts else f"{lat:.3f}, {lon:.3f}"

                    suggestions.append((display, lat, lon))

                self.root.after(0, lambda s=suggestions: self._maps_show_suggestions(s))

            except Exception as error:
                print(f"[MAPS] autocomplete failed: {error}")
                self.root.after(0, self._maps_hide_suggestions)

        threading.Thread(target=worker, daemon=True).start()

    def _maps_show_suggestions(self, suggestions):
        """Populate the suggestion listbox with Photon results."""

        try:

            self.maps_suggestions = suggestions

            self.maps_suggest_listbox.delete(0, tk.END)

            if not suggestions:
                self._maps_hide_suggestions()
                return

            for display, _lat, _lon in suggestions:

                # truncate very long OSM names so the list stays readable
                text = display if len(display) < 60 else display[:57] + "\u2026"
                self.maps_suggest_listbox.insert(tk.END, text)

            # show the suggestion frame if hidden
            if not self.maps_suggest_frame.winfo_ismapped():
                self.maps_suggest_frame.pack(fill="x", pady=(2, 0), after=self.maps_dest_entry)

            self.root.after_idle(self._maps_resize_cards)

        except Exception as error:
            print(f"[MAPS] show suggestions failed: {error}")

    def _maps_hide_suggestions(self):

        try:
            if self.maps_suggest_frame.winfo_ismapped():
                self.maps_suggest_frame.pack_forget()
                self.root.after_idle(self._maps_resize_cards)
        except Exception:
            pass

    def _maps_on_suggestion_pick(self, event=None):
        """User clicked a suggestion — fill the entry and lock the
        coordinates so CALCULATE ROUTE skips re-geocoding."""

        try:

            selection = self.maps_suggest_listbox.curselection()

            if not selection:
                return

            idx = selection[0]

            if idx >= len(self.maps_suggestions):
                return

            display, lat, lon = self.maps_suggestions[idx]

            self.maps_dest_entry.delete(0, tk.END)
            self.maps_dest_entry.insert(0, display)

            # remember these coords so _maps_calculate_route uses them
            # directly instead of asking Nominatim again
            self.maps_dest_locked = (lat, lon, display)

            self._maps_hide_suggestions()

            # move focus back to the entry so Enter fires the calc
            self.maps_dest_entry.focus_set()

            # like Google Maps: choosing a place shows its route at once
            if self.maps_current_lat is not None:
                self._maps_calculate_route()

        except Exception as error:
            print(f"[MAPS] pick failed: {error}")

    # -------- map view helpers (real map or fallback canvas) --------

    def _maps_place_origin_marker(self, lat, lon, name):
        """Drop an origin marker on the map at (lat, lon) and centre
        the view. If a marker was already placed, remove the old one."""

        if self._maps_widget is not None:

            try:
                # remove old origin marker if any
                if self._maps_origin_marker is not None:
                    try:
                        self._maps_origin_marker.delete()
                    except Exception:
                        pass

                self._maps_origin_marker = self._maps_widget.set_marker(
                    lat, lon, text=f"You are here\n{name.split(',')[0]}",
                    marker_color_circle="#2f8fff",
                    marker_color_outside="#5fc4ff",
                )
                self._maps_widget.set_position(lat, lon)
                self._maps_widget.set_zoom(11)

            except Exception as error:
                print(f"[MAPS] origin marker failed: {error}")

        else:
            # fallback canvas will re-render everything from state
            self._maps_redraw_fallback()

    def _maps_place_dest_marker_and_path(self, dest_lat, dest_lon, dest_name, route_points):
        """Drop a destination marker and draw the driving route path
        connecting origin -> destination on the map view."""

        if self._maps_widget is not None:

            try:
                # remove old destination + path if any
                if self._maps_dest_marker is not None:
                    try:
                        self._maps_dest_marker.delete()
                    except Exception:
                        pass

                if self._maps_path is not None:
                    try:
                        self._maps_path.delete()
                    except Exception:
                        pass

                self._maps_dest_marker = self._maps_widget.set_marker(
                    dest_lat, dest_lon,
                    text=f"Destination\n{dest_name.split(',')[0]}",
                    marker_color_circle="#c084fc",
                    marker_color_outside="#e0b7ff",
                )

                if route_points and len(route_points) >= 2:
                    self._maps_path = self._maps_widget.set_path(
                        route_points,
                        color="#4ade80",
                        width=4,
                    )

                # fit view roughly between the two markers
                mid_lat = (route_points[0][0] + route_points[-1][0]) / 2
                mid_lon = (route_points[0][1] + route_points[-1][1]) / 2
                self._maps_widget.set_position(mid_lat, mid_lon)

                # pick a reasonable zoom based on distance
                lat_span = abs(route_points[0][0] - route_points[-1][0])
                lon_span = abs(route_points[0][1] - route_points[-1][1])
                span = max(lat_span, lon_span)

                if span > 5:
                    zoom = 5
                elif span > 2:
                    zoom = 7
                elif span > 0.5:
                    zoom = 9
                elif span > 0.1:
                    zoom = 11
                else:
                    zoom = 13

                self._maps_widget.set_zoom(zoom)

            except Exception as error:
                print(f"[MAPS] destination/path draw failed: {error}")

        else:
            self._maps_redraw_fallback()

    def _maps_redraw_fallback(self):
        """Re-render the fallback canvas whenever origin / destination
        / route changes. Just a schematic: two labelled pins with a
        connecting line, scaled to fit inside the canvas."""

        canvas = self._maps_fallback_canvas

        if canvas is None or not canvas.winfo_exists():
            return

        canvas.delete("all")

        w = canvas.winfo_width()
        h = canvas.winfo_height()

        if w < 20 or h < 20:
            return

        # subtle grid
        step = 40
        for x in range(0, w, step):
            canvas.create_line(x, 0, x, h, fill=THEME["border"])
        for y in range(0, h, step):
            canvas.create_line(0, y, w, y, fill=THEME["border"])

        # centered message when we have no data yet
        if self.maps_current_lat is None and self.maps_dest_lat is None:
            canvas.create_text(
                w / 2, h / 2 - 12,
                text="Detect your location to see it on the map",
                fill=THEME["text_dim"],
                font=("Arial", 11, "bold")
            )
            canvas.create_text(
                w / 2, h / 2 + 12,
                text="Install tkintermapview (pip install tkintermapview) for real OSM tiles",
                fill=THEME["text_dim"],
                font=("Arial", 9)
            )
            return

        # helper: convert (lat, lon) to canvas (x, y). We normalise
        # by min/max of the two points so both fit with a margin.
        pts = []
        if self.maps_current_lat is not None:
            pts.append(("origin", self.maps_current_lat, self.maps_current_lon))
        if self.maps_dest_lat is not None:
            pts.append(("dest", self.maps_dest_lat, self.maps_dest_lon))

        if len(pts) < 1:
            return

        lats = [p[1] for p in pts]
        lons = [p[2] for p in pts]

        min_lat, max_lat = min(lats), max(lats)
        min_lon, max_lon = min(lons), max(lons)

        # pad the bounds so a single point still shows sensibly
        if max_lat - min_lat < 0.01:
            min_lat -= 0.01
            max_lat += 0.01
        if max_lon - min_lon < 0.01:
            min_lon -= 0.01
            max_lon += 0.01

        margin = 60

        def to_canvas(lat, lon):
            x = margin + (lon - min_lon) / (max_lon - min_lon) * (w - 2 * margin)
            # invert y because canvas y grows downward
            y = margin + (max_lat - lat) / (max_lat - min_lat) * (h - 2 * margin)
            return x, y

        # if we have both, draw the connecting line first
        if self.maps_current_lat is not None and self.maps_dest_lat is not None:

            ox, oy = to_canvas(self.maps_current_lat, self.maps_current_lon)
            dx, dy = to_canvas(self.maps_dest_lat, self.maps_dest_lon)

            canvas.create_line(
                ox, oy, dx, dy,
                fill=THEME["good"], width=3, arrow="last",
                arrowshape=(16, 20, 6)
            )

        # origin pin
        if self.maps_current_lat is not None:

            ox, oy = to_canvas(self.maps_current_lat, self.maps_current_lon)

            canvas.create_oval(
                ox - 10, oy - 10, ox + 10, oy + 10,
                fill=THEME["accent"], outline="#ffffff", width=2
            )
            canvas.create_text(
                ox, oy - 22, text="\U0001f4cd YOU",
                fill=THEME["accent"], font=("Arial", 10, "bold")
            )

            if self.maps_current_name:
                canvas.create_text(
                    ox, oy + 22,
                    text=self.maps_current_name.split(",")[0],
                    fill=THEME["text"], font=("Consolas", 9)
                )

        # destination pin
        if self.maps_dest_lat is not None:

            dx, dy = to_canvas(self.maps_dest_lat, self.maps_dest_lon)

            canvas.create_oval(
                dx - 10, dy - 10, dx + 10, dy + 10,
                fill=THEME["accent2"], outline="#ffffff", width=2
            )
            canvas.create_text(
                dx, dy - 22, text="\U0001f3af DEST",
                fill=THEME["accent2"], font=("Arial", 10, "bold")
            )

            if self.maps_dest_name:
                canvas.create_text(
                    dx, dy + 22,
                    text=self.maps_dest_name.split(",")[0],
                    fill=THEME["text"], font=("Consolas", 9)
                )

        # vehicle marker (during navigation) — a green pulsing dot on
        # top of everything else, at whatever route position the nav
        # tick last computed
        vehicle = getattr(self, "_nav_vehicle_marker", None)

        if isinstance(vehicle, tuple) and len(vehicle) == 2:

            vx, vy = to_canvas(vehicle[0], vehicle[1])

            # outer glow ring
            canvas.create_oval(
                vx - 16, vy - 16, vx + 16, vy + 16,
                outline=THEME["good"], width=1
            )

            canvas.create_oval(
                vx - 10, vy - 10, vx + 10, vy + 10,
                fill=THEME["good"], outline="#ffffff", width=2
            )

            canvas.create_text(
                vx, vy, text="\U0001f697", font=("Segoe UI Emoji", 10)
            )

    def _maps_get_range_safe(self):
        """Latest Range Safe value. Uses the value PRISM wrote a moment ago
        (no Excel call at all); only when that is stale does it read the LAST
        few rows of the PRISM Monitor sheet - never the whole sheet (that was
        re-read every few seconds and got slower the longer the app ran)."""

        cached = getattr(self, "_live_last_range_safe", None)

        if cached is not None and time.time() - cached[0] < 120:
            return cached[1]

        try:
            rows = self.read_prism_monitor_tail(5) or []
        except Exception:
            rows = []

        if not rows:
            return None

        # walk from newest backwards until we find a numeric value
        for r in reversed(rows):
            val = r.get("Range Safe (km)")
            if isinstance(val, (int, float)) and val > 0:
                return float(val)
            try:
                fv = float(val)
                if fv > 0:
                    return fv
            except (TypeError, ValueError):
                pass

        return None

    # -------- turn-by-turn directions (from OSRM steps) --------

    def _maps_build_directions_from_osrm(self, route):
        """
        Turn OSRM's raw maneuver objects into structured direction
        entries. Each entry has:
            - display:         text shown in the listbox (with distance)
            - voice:           text spoken by F.R.I.D.A.Y. (no distance)
            - dist_from_start: meters from the route's origin to this maneuver
            - maneuver_type:   OSRM maneuver type (used by nav logic)
        OSRM doesn't provide human-readable instructions itself, only
        structured maneuver data (type + modifier + street + distance).
        """

        # phrases for each maneuver type; keys match OSRM's maneuver.type
        type_phrases = {
            "depart":       "Head",
            "turn":         "Turn",
            "new name":     "Continue",
            "continue":     "Continue",
            "merge":        "Merge",
            "on ramp":      "Take the on-ramp",
            "off ramp":     "Take the off-ramp",
            "fork":         "Keep",
            "end of road":  "At the end of the road, turn",
            "roundabout":   "Enter the roundabout",
            "rotary":       "Enter the rotary",
            "roundabout turn": "At the roundabout, turn",
            "notification": "Continue",
            "exit roundabout": "Exit the roundabout",
            "exit rotary": "Exit the rotary",
            "arrive":       "Arrive at",
        }

        modifiers = {
            "left":        "left",
            "right":       "right",
            "sharp left":  "sharp left",
            "sharp right": "sharp right",
            "slight left": "slight left",
            "slight right":"slight right",
            "straight":    "straight",
            "uturn":       "make a U-turn",
        }

        def fmt_distance(meters):
            if meters is None:
                return ""
            if meters < 1000:
                return f"({int(round(meters))} m)"
            return f"({meters / 1000:.1f} km)"

        directions = []
        cumulative = 0.0

        for leg in route.get("legs", []):

            for step in leg.get("steps", []):

                maneuver = step.get("maneuver", {}) or {}
                m_type = str(maneuver.get("type", "")).lower()
                m_mod = str(maneuver.get("modifier", "")).lower()

                name = step.get("name", "") or ""
                ref = step.get("ref", "") or ""
                distance_m = step.get("distance", 0) or 0

                street = name if name else ref
                street_txt = f" onto {street}" if street else ""

                # build voice-ready instruction (no trailing distance)
                if m_type == "depart":
                    dir_txt = modifiers.get(m_mod, m_mod)
                    voice = f"Head {dir_txt}{street_txt}" if dir_txt else f"Head out{street_txt}"

                elif m_type == "arrive":
                    voice = "Arrive at your destination"

                elif m_type in ("turn", "end of road", "on ramp", "off ramp", "merge", "fork"):
                    verb = type_phrases.get(m_type, "Turn")
                    dir_txt = modifiers.get(m_mod, m_mod)
                    voice = f"{verb} {dir_txt}{street_txt}".strip()

                elif m_type in ("continue", "new name", "notification"):
                    voice = f"Continue{street_txt}" if street else "Continue straight"

                elif m_type in ("roundabout", "rotary", "roundabout turn"):
                    exit_num = maneuver.get("exit")
                    if exit_num:
                        voice = f"At the roundabout, take exit {int(exit_num)}{street_txt}"
                    else:
                        voice = f"Enter the roundabout{street_txt}"

                elif m_type in ("exit roundabout", "exit rotary"):
                    voice = f"Exit the roundabout{street_txt}"

                else:
                    verb = type_phrases.get(m_type, m_type.title() or "Continue")
                    dir_txt = modifiers.get(m_mod, m_mod)
                    voice = f"{verb} {dir_txt}{street_txt}".strip()

                voice = " ".join(voice.split())

                # display line adds the "(250 m)" suffix
                dist_txt = fmt_distance(distance_m)
                display = voice

                if dist_txt and m_type != "arrive":
                    display = f"{voice} {dist_txt}"

                directions.append({
                    "display":         display,
                    "voice":           voice,
                    "dist_from_start": cumulative,
                    "maneuver_type":   m_type,
                    "modifier":        m_mod,
                })

                cumulative += distance_m

        return directions

    def _maps_render_directions(self, directions):
        """Populate the directions listbox with the built instructions."""

        if not hasattr(self, "maps_dir_listbox"):
            return

        try:

            self.maps_dir_listbox.delete(0, tk.END)

            if not directions:
                self.maps_dir_listbox.insert(tk.END, "No turn-by-turn steps available.")
                return

            for i, entry in enumerate(directions, start=1):
                self.maps_dir_listbox.insert(tk.END, f"{i}.  {entry['display']}")

        except Exception as error:
            print(f"[MAPS] render directions failed: {error}")

    def _maps_speak_directions(self):
        """Read the current directions aloud via F.R.I.D.A.Y.'s voice
        engine, one continuous message so the TTS engine handles them
        as a single utterance."""

        directions = getattr(self, "maps_directions", None) or []

        if not directions:
            messagebox.showinfo(
                "No Directions",
                "Calculate a route first \u2014 then F.R.I.D.A.Y. can read the "
                "directions aloud."
            )
            return

        self._maps_ensure_voice_engine()

        if not self._maps_voice or not self._maps_voice.enabled:
            messagebox.showinfo(
                "Voice Unavailable",
                "Voice output isn't available. Install edge-tts + pygame, or "
                "pyttsx3, to enable spoken directions."
            )
            return

        preamble = "Starting navigation. "

        if self.maps_dest_name:
            preamble += f"Destination: {self.maps_dest_name.split(',')[0]}. "

        body = ". ".join(entry["voice"] for entry in directions)

        self._maps_voice.speak(preamble + body + ".")

    def _maps_stop_speaking(self):
        """Interrupt the voice AND discard any queued sentences."""

        VoiceEngine.stop_all()

    def _maps_ensure_voice_engine(self):
        """Lazily construct a VoiceEngine on first use so app startup
        stays fast — the engine's __init__ can be slow (pygame mixer,
        pyttsx3 SAPI). Silently no-ops on any failure so the maps tab
        still works without voice."""

        if getattr(self, "_maps_voice", None) is not None:
            return

        try:
            self._maps_voice = VoiceEngine()
        except Exception as error:
            print(f"[MAPS] voice engine init failed: {error}")
            self._maps_voice = None

    # ============================================================
    # LIVE NAVIGATION  (simulated, ~40 km/h along the OSRM route)
    # ============================================================
    #
    # We already have everything a nav experience needs:
    #   * fine road-following polyline (route_points)
    #   * per-maneuver cumulative distance (maps_directions)
    #   * F.R.I.D.A.Y.'s voice engine
    #
    # What the nav loop does per tick (~12 fps):
    #   1. Advance a "distance travelled" counter by
    #      simulated_speed_mps * dt.
    #   2. Interpolate the vehicle's (lat, lon) along the polyline
    #      at that cumulative distance.
    #   3. Move the vehicle marker on the map and re-centre.
    #   4. Check if we're within announcement distance of any
    #      not-yet-announced upcoming maneuver; if so, ask
    #      F.R.I.D.A.Y. to say "In X meters, turn ...".
    #   5. Update the HUD strip below the map with next-maneuver
    #      info + ETA.

    NAV_TICK_MS = 100            # physics + voice timing: 10 per second
    NAV_UI_INTERVAL_S = 0.25     # map + HUD redraws: 4 per second (they are the expensive part)
    NAV_DEFAULT_SPEED_KMH = 40   # simulated speed (adjustable via slider later)
    NAV_ANNOUNCE_DISTANCE_M = 200  # start voicing turn when within this range
    NAV_ARRIVAL_DISTANCE_M = 30  # count as "arrived" when within this range

    @staticmethod
    def _nav_haversine(lat1, lon1, lat2, lon2):
        """Great-circle distance between two lat/lon points, in meters."""
        R = 6371000.0  # earth radius, meters
        p1 = math.radians(lat1)
        p2 = math.radians(lat2)
        dp = math.radians(lat2 - lat1)
        dl = math.radians(lon2 - lon1)
        a = (math.sin(dp / 2) ** 2 +
             math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2)
        return 2 * R * math.asin(math.sqrt(a))

    def _nav_compute_segments(self, points):
        """Cumulative distance-from-start at each polyline vertex."""

        cumulative = [0.0]

        for i in range(1, len(points)):
            d = self._nav_haversine(
                points[i - 1][0], points[i - 1][1],
                points[i][0], points[i][1]
            )
            cumulative.append(cumulative[-1] + d)

        return cumulative

    def _nav_interpolate_along_route(self, distance_covered):
        """Return (lat, lon) at `distance_covered` meters along the
        route polyline. Clamps to endpoints."""

        pts = self.maps_route_points
        segs = self._nav_segments

        if not pts:
            return (0.0, 0.0)

        if distance_covered <= 0:
            return pts[0]

        total = segs[-1] if segs else 0

        if distance_covered >= total:
            return pts[-1]

        # binary search: a long route has thousands of points
        i = bisect.bisect_left(segs, distance_covered, 1)

        if i >= len(segs):
            return pts[-1]

        seg_start = segs[i - 1]
        seg_len = segs[i] - seg_start

        if seg_len <= 0:
            return pts[i]

        t = (distance_covered - seg_start) / seg_len

        lat1, lon1 = pts[i - 1]
        lat2, lon2 = pts[i]

        return (lat1 + (lat2 - lat1) * t,
                lon1 + (lon2 - lon1) * t)

    def _maps_start_navigation(self):
        """Kick off simulated live navigation along the calculated route."""

        pts = getattr(self, "maps_route_points", None)

        if not pts or len(pts) < 2:
            messagebox.showwarning(
                "No Route",
                "Calculate a route first (or use OVERHEAT STOP \u2192 SERVICE CENTRE), "
                "then start navigation."
            )
            return

        if getattr(self, "_nav_running", False):
            return

        # ---- precompute route geometry ----
        self._nav_segments = self._nav_compute_segments(pts)
        self._nav_total_distance = self._nav_segments[-1] if self._nav_segments else 0

        self._maps_ensure_voice_engine()

        # ---- reset per-run state ----
        self._nav_running = True
        self._nav_paused = False
        self._nav_last_tick_wall = time.time()
        self._nav_speed_kmh = self.NAV_DEFAULT_SPEED_KMH
        self._nav_stops_done = set()       # charging stops already reached
        self._nav_announced_far = set()    # "In 300 meters, turn left..."
        self._nav_announced_near = set()   # "Turn left now"
        self._nav_distance_covered = 0.0
        self._nav_last_position = pts[0]

        self._nav_place_vehicle_marker(pts[0][0], pts[0][1])

        # ---- opening announcement ----
        if self._maps_voice and self._maps_voice.enabled:

            dest_name = self.maps_dest_name or ""
            total_km = self._nav_total_distance / 1000.0

            preamble = "Starting navigation. "

            if dest_name:
                preamble += f"Destination, {dest_name.split(',')[0]}, {total_km:.1f} kilometers. "

            if self.maps_directions:
                preamble += self.maps_directions[0].get("voice", "") + "."
                self._nav_announced_far.add(0)
                self._nav_announced_near.add(0)

            self._nav_say(preamble)

        self._nav_show_banner(True)
        self._nav_set_buttons_state(navigating=True)
        self._maps_set_status("NAVIGATING", THEME["good"])

        self._nav_tick()

    def _maps_pause_resume_navigation(self):
        """Toggle pause on the running navigation."""

        if not getattr(self, "_nav_running", False):
            return

        self._nav_paused = not self._nav_paused

        # reset the tick clock so the paused time isn't counted as driving
        self._nav_last_tick_wall = time.time()

        if self._nav_paused:
            VoiceEngine.stop_all()
            self._maps_set_status("PAUSED", THEME["warn"])
        else:
            self._maps_set_status("NAVIGATING", THEME["good"])

        self._nav_set_buttons_state(navigating=True)

    def _maps_stop_navigation(self):
        """Terminate navigation and clean up map/UI state."""

        if not getattr(self, "_nav_running", False) and self._nav_vehicle_marker is None:
            return

        self._nav_running = False
        self._nav_paused = False

        self._maps_stop_speaking()
        self._nav_remove_vehicle_marker()
        self._nav_show_banner(False)

        self._nav_reset_hud()

        self._nav_set_buttons_state(navigating=False)
        self._maps_set_status("READY", THEME["warn"])

    def _nav_dest_short(self):
        """Short destination name for banners and voice (first part, max 30 chars)."""

        name = str(self.maps_dest_name or "your destination").split(",")[0].strip() or "your destination"

        return name if len(name) <= 30 else name[:29] + "\u2026"

    def _nav_reset_hud(self):

        if not hasattr(self, "maps_hud_next_label"):
            return

        try:
            self.maps_hud_next_label.config(text="Press START NAVIGATION", fg=THEME["text_dim"])
            self.maps_hud_dist_label.config(text="\u2014", fg=THEME["text_dim"])
            self.maps_hud_eta_label.config(text="\u2014", fg=THEME["text_dim"])
            self.maps_hud_speed_label.config(text=f"{self.NAV_DEFAULT_SPEED_KMH} km/h")
        except tk.TclError:
            pass

    def _nav_clear_finished_trip(self):
        """After ARRIVED (or END) the green banner and the parked car icon
        stay on screen. Clear them as soon as a NEW route is planned - without
        touching the voice (a spoken announcement may be in progress)."""

        if getattr(self, "_nav_running", False):
            return

        banner = getattr(self, "maps_turn_banner", None)

        try:
            banner_up = banner is not None and banner.winfo_ismapped()
        except tk.TclError:
            banner_up = False

        if getattr(self, "_nav_vehicle_marker", None) is None and not banner_up:
            return

        self._nav_remove_vehicle_marker()
        self._nav_show_banner(False)
        self._nav_reset_hud()
        self._nav_set_buttons_state(navigating=False)

    def _nav_arrived(self):
        """Handle arrival at the destination."""

        if self._maps_voice and self._maps_voice.enabled:
            dest = (self.maps_dest_name or "").split(",")[0]
            if dest:
                self._nav_say(f"You have arrived at {dest}.")
            else:
                self._nav_say("You have arrived at your destination.")

        short = self._nav_dest_short()

        try:
            self._nav_show_banner(True)           # make sure it is on top of the map
            self.maps_turn_arrow.config(text="\U0001f3c1")
            self.maps_turn_dist.config(text=f"Arrived at {short}")
            self.maps_turn_text.config(text="You have reached your destination")
            self.maps_hud_next_label.config(text=f"Arrived at {short}", fg=THEME["good"])
            self.maps_hud_dist_label.config(text="0 m", fg=THEME["good"])
            self.maps_hud_eta_label.config(text="0s", fg=THEME["good"])
        except tk.TclError:
            pass

        self._maps_set_status(f"ARRIVED \u2014 {short}", THEME["good"])

        self._nav_running = False
        self._nav_set_buttons_state(navigating=False)

    def _nav_say(self, text):
        """All automatic navigation speech goes through here so the
        driver's mute choice (voice button / S key) is respected."""

        if getattr(self, "_nav_voice_muted", False):
            return

        voice = getattr(self, "_maps_voice", None)

        if voice is not None and voice.enabled:
            voice.speak(text)

    def _nav_set_voice_muted(self, muted):

        self._nav_voice_muted = bool(muted)

        if muted:
            VoiceEngine.stop_all()

        try:
            self.maps_voice_btn.config(
                text=" \U0001f507 VOICE OFF " if muted else " \U0001f50a VOICE ON ",
                bg=THEME["bad"] if muted else THEME["bg_card"],
                fg="#031018" if muted else THEME["text"],
            )
        except (tk.TclError, AttributeError):
            pass

    def _nav_toggle_voice(self):
        self._nav_set_voice_muted(not getattr(self, "_nav_voice_muted", False))

    def _nav_cycle_sim_speed(self):
        """Cycle the simulation speed multiplier 1x -> 5x -> 20x -> 1x.
        Lets long demo routes finish in reasonable time."""

        order = [1, 5, 20]

        try:
            idx = order.index(self._nav_sim_mult)
        except ValueError:
            idx = 0

        self._nav_sim_mult = order[(idx + 1) % len(order)]

        try:
            self.maps_sim_btn.config(
                text=f" SIM {self._nav_sim_mult}\u00d7 ",
                bg=THEME["bg_card"] if self._nav_sim_mult == 1 else THEME["accent_dim"]
            )
        except tk.TclError:
            pass

    def _nav_tick(self):
        """One frame of the simulated-navigation loop. Distance is
        integrated per tick (speed x multiplier x dt) so pausing and
        changing sim speed mid-route both behave correctly."""

        if not getattr(self, "_nav_running", False):
            return

        try:

            now = time.time()
            dt = now - self._nav_last_tick_wall
            self._nav_last_tick_wall = now

            if not self._nav_paused:

                speed_mps = (self._nav_speed_kmh / 3.6) * self._nav_sim_mult

                self._nav_distance_covered = min(
                    self._nav_total_distance,
                    self._nav_distance_covered + speed_mps * dt
                )

                distance = self._nav_distance_covered

                lat, lon = self._nav_interpolate_along_route(distance)
                self._nav_last_position = (lat, lon)

                # moving the map / redrawing the HUD is the expensive part:
                # 4 times a second is smooth, and the voice + physics below
                # still run on every tick
                ui_due = (now - getattr(self, "_nav_last_ui", 0.0)) >= self.NAV_UI_INTERVAL_S

                if ui_due:
                    self._nav_last_ui = now
                    self._nav_update_vehicle_marker(lat, lon)

                self._nav_check_announcements(distance)

                # charging stops (route via stops): pause when we reach one
                for _i, _entry in enumerate(
                    [e for e in (getattr(self, "maps_directions", None) or [])
                     if e.get("maneuver_type") == "stop"]
                ):
                    if _i not in self._nav_stops_done and distance >= _entry.get("dist_from_start", 0) - 15:
                        self._nav_stops_done.add(_i)
                        self._nav_hit_charging_stop(_i, _entry)
                        break

                if ui_due:
                    self._nav_update_hud(distance)

                if self._nav_total_distance - distance <= self.NAV_ARRIVAL_DISTANCE_M:
                    self._nav_arrived()
                    return

            self._nav_tick_job = self.root.after(self.NAV_TICK_MS, self._nav_tick)

        except Exception as error:
            print(f"[NAV] tick failed: {error}")
            self._nav_running = False

    NAV_FAR_ANNOUNCE_M = 300     # "In 300 meters, turn left onto ..."
    NAV_NEAR_ANNOUNCE_M = 40     # "Turn left now"

    def _nav_check_announcements(self, distance_covered):
        """Google-Maps style two-stage voice prompts for each maneuver:
        an early heads-up (~300 m) and a 'now' prompt (~40 m). Each
        stage fires once per maneuver."""

        directions = getattr(self, "maps_directions", None) or []

        if not directions or not self._maps_voice or not self._maps_voice.enabled:
            return

        if getattr(self, "_nav_voice_muted", False):
            # still mark prompts as passed so un-muting doesn't replay old turns
            for i, entry in enumerate(directions):
                if entry.get("dist_from_start", 0) - distance_covered <= self.NAV_FAR_ANNOUNCE_M:
                    self._nav_announced_far.add(i)
                if entry.get("dist_from_start", 0) - distance_covered <= self.NAV_NEAR_ANNOUNCE_M:
                    self._nav_announced_near.add(i)
            return

        for i, entry in enumerate(directions):

            if entry.get("maneuver_type") == "arrive":
                continue

            d_to = entry.get("dist_from_start", 0) - distance_covered

            if d_to < 0:
                continue

            voice_text = entry.get("voice", "")

            if not voice_text:
                continue

            # near stage
            if d_to <= self.NAV_NEAR_ANNOUNCE_M and i not in self._nav_announced_near:

                self._nav_announced_near.add(i)
                self._nav_announced_far.add(i)   # don't fire far after near

                self._nav_say(f"{voice_text}, now.")
                break

            # far stage (only if there's real distance left, and the
            # previous step was long enough for a heads-up to be useful)
            if (
                self.NAV_NEAR_ANNOUNCE_M < d_to <= self.NAV_FAR_ANNOUNCE_M
                and i not in self._nav_announced_far
            ):
                self._nav_announced_far.add(i)

                rounded = int(round(d_to / 50.0) * 50) or 50
                spoken = voice_text[:1].lower() + voice_text[1:]
                self._nav_say(f"In {rounded} meters, {spoken}.")
                break

    @staticmethod
    def _nav_arrow_for(entry):
        """Pick a big arrow glyph for the turn banner."""

        if entry is None:
            return "\u2b06"

        m_type = entry.get("maneuver_type", "")
        mod = entry.get("modifier", "")

        if m_type == "stop":
            return "\u26a1"

        if m_type == "arrive":
            return "\U0001f3c1"

        if m_type in ("roundabout", "rotary", "roundabout turn", "exit roundabout", "exit rotary"):
            return "\u21bb"

        return {
            "left":         "\u2b05",
            "right":        "\u27a1",
            "sharp left":   "\u21b0",
            "sharp right":  "\u21b1",
            "slight left":  "\u2196",
            "slight right": "\u2197",
            "uturn":        "\u21b6",
            "straight":     "\u2b06",
        }.get(mod, "\u2b06")

    def _nav_show_banner(self, show):
        """Place / hide the green Google-Maps-style turn banner on top
        of the map. Placing here is safe: by nav time the map holder
        already has its real size."""

        banner = getattr(self, "maps_turn_banner", None)

        if banner is None:
            return

        try:
            if show:
                banner.place(relx=0.5, y=12, anchor="n", relwidth=0.9)
                banner.lift()
            else:
                banner.place_forget()
        except tk.TclError:
            pass

    def _nav_update_hud(self, distance_covered, elapsed=None):
        """Refresh the turn banner (on the map) and the HUD strip
        (below the map): next maneuver, distance to it, speed, ETA."""

        if not hasattr(self, "maps_hud_next_label"):
            return

        directions = getattr(self, "maps_directions", None) or []

        try:

            next_entry = None
            next_distance = 0

            for entry in directions:

                d_to = entry.get("dist_from_start", 0) - distance_covered

                if d_to > 5:
                    next_entry = entry
                    next_distance = d_to
                    break

            if next_distance < 1000:
                dist_text = f"{int(round(next_distance / 10.0) * 10)} m"
            else:
                dist_text = f"{next_distance / 1000:.1f} km"

            if next_entry is not None:

                instr = next_entry.get("voice", "\u2014")

                if next_entry.get("maneuver_type") == "arrive":
                    instr = f"Arrive at {self._nav_dest_short()}"

                self.maps_hud_next_label.config(text=instr, fg=THEME["accent"])
                self.maps_hud_dist_label.config(
                    text=f"in {dist_text}",
                    fg=THEME["warn"] if next_distance <= 100 else THEME["accent"]
                )

                # Google-style banner on the map
                self.maps_turn_arrow.config(text=self._nav_arrow_for(next_entry))
                self.maps_turn_dist.config(text=dist_text)
                self.maps_turn_text.config(text=instr)

            else:

                self.maps_hud_next_label.config(text=f"Arriving at {self._nav_dest_short()}", fg=THEME["good"])
                self.maps_hud_dist_label.config(text="\u2014")
                self.maps_turn_arrow.config(text="\U0001f3c1")
                self.maps_turn_dist.config(text="Arriving")
                self.maps_turn_text.config(text=self._nav_dest_short())

            # ETA based on real (not simulated) speed, like a real car
            remaining = max(0.0, self._nav_total_distance - distance_covered)
            speed_mps = self._nav_speed_kmh / 3.6
            eta_seconds = int(remaining / max(1e-6, speed_mps))

            if eta_seconds < 60:
                eta_text = f"{eta_seconds}s"
            elif eta_seconds < 3600:
                eta_text = f"{eta_seconds // 60} min"
            else:
                eta_text = f"{eta_seconds // 3600}h {(eta_seconds % 3600) // 60}m"

            self.maps_hud_eta_label.config(
                text=f"{eta_text} \u00b7 {remaining / 1000:.1f} km",
                fg=THEME["accent2"]
            )

            mult_txt = f" (sim {self._nav_sim_mult}\u00d7)" if self._nav_sim_mult != 1 else ""
            self.maps_hud_speed_label.config(text=f"{int(self._nav_speed_kmh)} km/h{mult_txt}")

        except tk.TclError:
            pass

    def _nav_place_vehicle_marker(self, lat, lon):
        """Create the vehicle marker at (lat, lon). Called once at
        navigation start."""

        # remove any leftover marker from a previous run
        self._nav_remove_vehicle_marker()

        if self._maps_widget is not None:

            try:
                self._nav_vehicle_marker = self._maps_widget.set_marker(
                    lat, lon,
                    text="\U0001f697",     # small car emoji
                    marker_color_circle="#4ade80",
                    marker_color_outside="#22c55e",
                    text_color="#031018",
                )
                self._maps_widget.set_position(lat, lon)
                self._maps_widget.set_zoom(15)
            except Exception as error:
                print(f"[NAV] place vehicle marker failed: {error}")
                self._nav_vehicle_marker = None

        else:
            # fallback canvas: store position, redraw handles it
            self._nav_vehicle_marker = (lat, lon)
            self._maps_redraw_fallback()

    def _nav_update_vehicle_marker(self, lat, lon):
        """Move the existing vehicle marker to (lat, lon)."""

        if self._maps_widget is not None and self._nav_vehicle_marker is not None:

            try:
                self._nav_vehicle_marker.set_position(lat, lon)
                # gently pan the map to keep the vehicle visible
                self._maps_widget.set_position(lat, lon)
            except Exception as error:
                print(f"[NAV] update vehicle marker failed: {error}")

        elif self._maps_fallback_canvas is not None:

            self._nav_vehicle_marker = (lat, lon)
            self._maps_redraw_fallback()

    def _nav_remove_vehicle_marker(self):
        """Delete the vehicle marker from the map."""

        marker = getattr(self, "_nav_vehicle_marker", None)

        if marker is None:
            return

        if getattr(self, "_maps_widget", None) is not None:
            try:
                marker.delete()
            except Exception:
                pass

        self._nav_vehicle_marker = None

        if getattr(self, "_maps_fallback_canvas", None) is not None:
            self._maps_redraw_fallback()

    def _nav_set_buttons_state(self, navigating):
        """Swap START/PAUSE/STOP button visibility depending on nav state."""

        if not hasattr(self, "maps_start_nav_btn"):
            return

        try:

            if navigating:

                # hide START, show PAUSE + STOP
                self.maps_start_nav_btn.pack_forget()
                self.maps_pause_nav_btn.pack(side="left", padx=(0, 6))
                self.maps_stop_nav_btn.pack(side="left")

                # update PAUSE label based on current state
                if self._nav_paused:
                    self.maps_pause_nav_btn.config(text=" \u25b6 RESUME ")
                else:
                    self.maps_pause_nav_btn.config(text=" \u23f8 PAUSE ")

            else:

                # show START, hide PAUSE + STOP
                self.maps_pause_nav_btn.pack_forget()
                self.maps_stop_nav_btn.pack_forget()
                self.maps_start_nav_btn.pack(side="left")

        except tk.TclError:
            pass

    # ============================================================
    # ROUTING ENGINES  (OpenRouteService with OSRM fallback)
    # ============================================================
    #
    # Both are called from background threads — no Tk calls in here.
    # Each returns: (distance_m, [(lat, lon), ...], directions, engine)
    # where `directions` uses the same dict format the nav loop reads:
    #   {display, voice, dist_from_start, maneuver_type, modifier}

    # ORS numeric step type -> (maneuver_type, modifier) in OSRM terms
    ORS_STEP_TYPES = {
        0:  ("turn", "left"),
        1:  ("turn", "right"),
        2:  ("turn", "sharp left"),
        3:  ("turn", "sharp right"),
        4:  ("turn", "slight left"),
        5:  ("turn", "slight right"),
        6:  ("continue", "straight"),
        7:  ("roundabout", ""),
        8:  ("exit roundabout", ""),
        9:  ("turn", "uturn"),
        10: ("arrive", ""),
        11: ("depart", "straight"),
        12: ("fork", "slight left"),
        13: ("fork", "slight right"),
    }

    def _maps_fetch_route(self, olat, olon, dlat, dlon, via=None, via_names=None):
        """Route with ORS when a key is configured, else OSRM. `via` is an
        optional list of (lat, lon) waypoints (charging stops) to pass
        through, in order."""

        via = list(via or [])

        result = None

        if ORS_API_KEY:
            try:
                result = self._maps_fetch_route_ors(olat, olon, dlat, dlon, via)
            except Exception as error:
                print(f"[MAPS] ORS failed, falling back to OSRM: {error}")

        if result is None:
            result = self._maps_fetch_route_osrm(olat, olon, dlat, dlon, via)

        if via:
            self._maps_label_via_stops(result[2], list(via_names or []))

        return result

    def _maps_fetch_route_ors(self, olat, olon, dlat, dlon, via=None):

        import urllib.request
        import json as json_module

        url = "https://api.openrouteservice.org/v2/directions/driving-car/geojson"

        body = json_module.dumps({
            "coordinates": [[olon, olat]] + [[v[1], v[0]] for v in (via or [])] + [[dlon, dlat]],
            "instructions": True,
            "language": "en",
            "units": "m",
        }).encode("utf-8")

        req = urllib.request.Request(
            url, data=body, method="POST",
            headers={
                "Authorization": ORS_API_KEY,
                "Content-Type": "application/json",
                "Accept": "application/geo+json",
                "User-Agent": "PRISM/1.0",
            }
        )

        with urllib.request.urlopen(req, timeout=10) as response:
            payload = json_module.loads(response.read().decode("utf-8"))

        features = payload.get("features") or []

        if not features:
            raise ValueError("ORS returned no route.")

        feat = features[0]
        props = feat.get("properties", {}) or {}

        distance_m = float((props.get("summary") or {}).get("distance", 0.0))

        coords = (feat.get("geometry") or {}).get("coordinates", []) or []
        points = [(c[1], c[0]) for c in coords if len(c) >= 2]

        directions = []
        cumulative = 0.0

        for seg in props.get("segments", []) or []:

            for st in seg.get("steps", []) or []:

                st_type = int(st.get("type", 6))
                m_type, m_mod = self.ORS_STEP_TYPES.get(st_type, ("continue", "straight"))

                instr = str(st.get("instruction", "")).strip() or "Continue"
                step_dist = float(st.get("distance", 0.0) or 0.0)

                if m_type == "arrive":
                    display = "Arrive at your destination"
                    voice = "Arrive at your destination"
                elif step_dist < 1000:
                    display = f"{instr} ({int(round(step_dist))} m)"
                    voice = instr
                else:
                    display = f"{instr} ({step_dist / 1000:.1f} km)"
                    voice = instr

                directions.append({
                    "display":         display,
                    "voice":           voice,
                    "dist_from_start": cumulative,
                    "maneuver_type":   m_type,
                    "modifier":        m_mod,
                })

                cumulative += step_dist

        return distance_m, points, directions, "OpenRouteService"

    def _maps_fetch_route_osrm(self, olat, olon, dlat, dlon, via=None):

        import urllib.request
        import json as json_module

        stops = "".join(f"{v[1]},{v[0]};" for v in (via or []))

        url = (
            f"https://router.project-osrm.org/route/v1/driving/"
            f"{olon},{olat};{stops}{dlon},{dlat}"
            "?overview=full&geometries=geojson&steps=true"
        )

        req = urllib.request.Request(url, headers={"User-Agent": "PRISM/1.0"})

        with urllib.request.urlopen(req, timeout=10) as response:
            payload = json_module.loads(response.read().decode("utf-8"))

        if payload.get("code") != "Ok" or not payload.get("routes"):
            raise ValueError("OSRM could not compute a driving route.")

        route = payload["routes"][0]
        distance_m = float(route["distance"])

        coords = route.get("geometry", {}).get("coordinates", []) or []
        points = [(c[1], c[0]) for c in coords if len(c) >= 2]

        directions = self._maps_build_directions_from_osrm(route)

        return distance_m, points, directions, "OSRM"

    # ============================================================
    # CHARGING STOPS  (trip longer than the safe range)
    # ============================================================
    #
    # Normal driving only - NOT used when the pack is overheating
    # (charging adds heat; Range Assist sends the driver to a service
    # centre instead).
    #
    # 1. find chargers within CHARGE_MAX_OFF_ROUTE_KM of the road
    # 2. place each one at a distance ALONG the route
    # 3. greedy plan: always drive to the FARTHEST charger that can be
    #    reached with CHARGE_REACH_RESERVE spare, charge to full range,
    #    repeat until the destination is within range
    # The safe range already contains the SafetyFactor margin, so the
    # destination check uses the plain range (consistent with the
    # WITHIN / EXCEEDS verdict); the extra reserve only protects the
    # legs that END at a charger (it may be busy / slightly off-route).

    CHARGE_MAX_OFF_ROUTE_KM = 2.0
    CHARGE_REACH_RESERVE = 0.10        # keep 10 % of a leg's range spare when targeting a charger
    CHARGE_MAX_STOPS = 8

    @staticmethod
    def _maps_label_via_stops(directions, names):
        """OSRM/ORS end every leg with an 'arrive' step. For a route with
        waypoints, every one except the last is a CHARGING STOP, not the
        destination - relabel it so the voice and banner say so."""

        arrives = [i for i, d in enumerate(directions) if d.get("maneuver_type") == "arrive"]

        for k, idx in enumerate(arrives[:-1]):

            label = names[k] if k < len(names) and names[k] else f"stop {k + 1}"
            text = f"Arrive at charging stop {k + 1}: {label}"

            directions[idx].update({
                "display": text, "voice": text,
                "maneuver_type": "stop", "modifier": "",
            })

        return directions

    def _maps_sample_route(self, points, segments, max_points=80):
        """A short polyline (<= max_points) that follows the route, for
        the Overpass 'around' search."""

        if len(points) <= max_points:
            return list(points)

        total = segments[-1] if segments else 0.0
        step = max(1500.0, total / max_points)

        sampled = [points[0]]
        next_at = step

        for i in range(1, len(points) - 1):
            if segments[i] >= next_at:
                sampled.append(points[i])
                next_at += step

        sampled.append(points[-1])

        return sampled

    @staticmethod
    def _maps_parse_charger(el):
        """One Overpass element -> {lat, lon, name, info}, or None when it
        is not usable by a car (private / bikes only / no position)."""

        clat = el.get("lat") or (el.get("center") or {}).get("lat")
        clon = el.get("lon") or (el.get("center") or {}).get("lon")

        if clat is None or clon is None:
            return None

        tags = el.get("tags", {}) or {}

        if str(tags.get("access", "")).lower() in ("private", "no"):
            return None

        if str(tags.get("motorcar", "")).lower() == "no":
            return None

        name = tags.get("name") or tags.get("operator") or tags.get("brand") or "EV charging station"

        info_bits = []

        if tags.get("operator") and tags.get("operator") != name:
            info_bits.append(str(tags["operator"]))
        if tags.get("capacity"):
            info_bits.append(f"{tags['capacity']} points")

        return {"lat": float(clat), "lon": float(clon), "name": str(name), "info": ", ".join(info_bits)}

    def _maps_find_chargers_near(self, lat, lon, radius_km):
        """Worker-thread safe. EV chargers within radius_km of (lat, lon),
        nearest first: {lat, lon, name, info, dist_km}."""

        r = int(radius_km * 1000)

        query = (
            "[out:json][timeout:30];("
            f'nwr["amenity"="charging_station"](around:{r},{lat},{lon});'
            ");out center 400;"
        )

        elements, host, errors, ok = self._maps_overpass_run(query, request_timeout=40)

        if not ok:
            raise RuntimeError(
                "charger search failed - map data servers are busy or unreachable ("
                + "; ".join(errors[-2:]) + ")"
            )

        chargers = []
        seen = set()

        for el in elements:

            parsed = self._maps_parse_charger(el)

            if parsed is None:
                continue

            key = (round(parsed["lat"], 5), round(parsed["lon"], 5))

            if key in seen:
                continue

            seen.add(key)

            d = self._nav_haversine(lat, lon, parsed["lat"], parsed["lon"]) / 1000.0

            if d > radius_km:
                continue

            chargers.append(dict(parsed, dist_km=d))

        chargers.sort(key=lambda c: c["dist_km"])

        print(f"[CHARGING] {len(chargers)} charger(s) within {radius_km:.0f} km of you via {host}")

        return chargers

    def _maps_find_chargers_along(self, points, segments):
        """
        Worker-thread safe. EV chargers within CHARGE_MAX_OFF_ROUTE_KM of
        the route, each with its position ALONG the route:
            {lat, lon, name, info, pos_km, off_km, detour_km}
        sorted by pos_km. Raises RuntimeError if no map server answered.
        """

        sampled = self._maps_sample_route(points, segments)

        coords = ",".join(f"{lat:.5f},{lon:.5f}" for lat, lon in sampled)
        radius = int(self.CHARGE_MAX_OFF_ROUTE_KM * 1000)

        query = (
            "[out:json][timeout:60];("
            f'nwr["amenity"="charging_station"](around:{radius},{coords});'
            ");out center 600;"
        )

        elements, host, errors, ok = self._maps_overpass_run(query, request_timeout=70)

        if not ok:
            raise RuntimeError(
                "charger search failed - map data servers are busy or unreachable ("
                + "; ".join(errors[-2:]) + ")"
            )

        # route vertices to measure against (thinned so long routes stay fast)
        stride = max(1, len(points) // 1500)
        verts = [(points[i], segments[i]) for i in range(0, len(points), stride)]

        if verts[-1][0] != points[-1]:
            verts.append((points[-1], segments[-1]))

        chargers = []
        seen = set()

        for el in elements:

            parsed = self._maps_parse_charger(el)

            if parsed is None:
                continue

            key = (round(parsed["lat"], 5), round(parsed["lon"], 5))

            if key in seen:
                continue

            seen.add(key)

            best_d, best_pos = None, 0.0

            for (vlat, vlon), pos_m in verts:
                d = self._nav_haversine(parsed["lat"], parsed["lon"], vlat, vlon)
                if best_d is None or d < best_d:
                    best_d, best_pos = d, pos_m

            off_km = best_d / 1000.0

            if off_km > self.CHARGE_MAX_OFF_ROUTE_KM:
                continue

            chargers.append(dict(
                parsed,
                pos_km=best_pos / 1000.0,
                off_km=off_km,
                detour_km=2.0 * off_km,
            ))

        chargers.sort(key=lambda c: c["pos_km"])

        print(f"[CHARGING] {len(chargers)} charger(s) within {self.CHARGE_MAX_OFF_ROUTE_KM:.0f} km of the route via {host}")

        return chargers

    def _charge_plan(self, route_km, chargers, range_now_km, full_range_km, round_trip=False):
        """
        Pure planning logic (no GUI / network). Returns
            {"ok": bool, "stops": [...], "reason": str, "trip_km": float}
        Each stop = the charger dict plus: leg ('outbound'/'return'),
        trip_pos_km (distance driven when arriving), arrive_left_km
        (range still left on arrival).
        """

        trip_km = route_km * (2 if round_trip else 1)

        if range_now_km >= trip_km:
            return {"ok": True, "stops": [], "reason": "within range", "trip_km": trip_km}

        if full_range_km <= 0 or range_now_km < 0:
            return {"ok": False, "stops": [], "reason": "range unknown", "trip_km": trip_km}

        cands = []

        for c in chargers:
            cands.append(dict(c, leg="outbound", trip_pos_km=c["pos_km"]))
            if round_trip:
                cands.append(dict(c, leg="return", trip_pos_km=2 * route_km - c["pos_km"]))

        pos = 0.0
        leg_range = float(range_now_km)
        stops = []

        while True:

            if trip_km - pos <= leg_range:                 # destination reachable
                return {"ok": True, "stops": stops, "reason": "ok", "trip_km": trip_km}

            if len(stops) >= self.CHARGE_MAX_STOPS:
                return {"ok": False, "stops": stops, "trip_km": trip_km,
                        "reason": f"more than {self.CHARGE_MAX_STOPS} stops needed"}

            budget = leg_range * (1.0 - self.CHARGE_REACH_RESERVE)

            reachable = [
                c for c in cands
                if c["trip_pos_km"] > pos + 0.05
                and (c["trip_pos_km"] - pos) + c["off_km"] <= budget
            ]

            if not reachable:
                return {"ok": False, "stops": stops, "trip_km": trip_km,
                        "reason": f"no charger within reach after km {pos:.0f} "
                                  f"(next {leg_range:.0f} km of road has none)"}

            best = max(reachable, key=lambda c: c["trip_pos_km"])

            used = (best["trip_pos_km"] - pos) + best["off_km"]

            stops.append(dict(best, arrive_left_km=max(0.0, leg_range - used)))

            pos = best["trip_pos_km"]
            leg_range = float(full_range_km)

    # ============================================================
    # RANGE ASSIST  (overheat stop -> safe range -> nearest charger)
    # ============================================================

    ROAD_DETOUR_FACTOR = 1.3     # road km vs straight-line km, rough rule of thumb

    def _maps_get_effective_range(self):
        """Safe range in km: live value from the PRISM Monitor sheet
        (Arduino V/I -> SoC/SoH -> Range_safe) if present, else the
        manual override entry. Returns (km or None, source)."""

        try:
            live = self._maps_get_range_safe()
        except Exception:
            live = None

        if live is not None and live > 0:
            return float(live), "live"

        try:
            manual = float(self.maps_manual_range_entry.get().strip())
            if manual > 0:
                return manual, "manual"
        except (ValueError, AttributeError, tk.TclError):
            pass

        return None, None

    def _maps_refresh_live_range(self):
        """Refresh the 'Live safe range' readout. Only reads Excel while
        the MAPS tab is visible, so it doesn't slow other tabs down."""

        try:

            if not self.maps_live_range_label.winfo_exists():
                return

            if self.active_tab == "MAPS":

                live = None

                try:
                    live = self._maps_get_range_safe()
                except Exception:
                    live = None

                if live is not None:
                    self.maps_live_range_label.config(
                        text=f"{live:.1f} km", fg=THEME["good"]
                    )
                else:
                    self.maps_live_range_label.config(
                        text="no Arduino data", fg=THEME["text_dim"]
                    )

        except tk.TclError:
            return

        self.root.after(4000, self._maps_refresh_live_range)

    @staticmethod
    def _maps_circle_points(lat, lon, radius_km, n=72):
        """Points of a circle of `radius_km` around (lat, lon)."""

        R = 6371.0
        pts = []

        for i in range(n + 1):

            brg = math.radians(i * 360.0 / n)
            lat1 = math.radians(lat)
            lon1 = math.radians(lon)
            d = radius_km / R

            lat2 = math.asin(
                math.sin(lat1) * math.cos(d) + math.cos(lat1) * math.sin(d) * math.cos(brg)
            )
            lon2 = lon1 + math.atan2(
                math.sin(brg) * math.sin(d) * math.cos(lat1),
                math.cos(d) - math.sin(lat1) * math.sin(lat2)
            )

            pts.append((math.degrees(lat2), math.degrees(lon2)))

        return pts

    def _maps_draw_range_circle(self, lat, lon, range_km):
        """Draw the reachable-area ring on the map. Radius is the safe
        range divided by a road-detour allowance, since roads are never
        a straight line."""

        if self._maps_widget is None:
            return

        try:

            if self._maps_range_circle is not None:
                try:
                    self._maps_range_circle.delete()
                except Exception:
                    pass

            radius_km = range_km / self.ROAD_DETOUR_FACTOR

            ring = self._maps_circle_points(lat, lon, radius_km)

            self._maps_range_circle = self._maps_widget.set_path(
                ring, color="#facc15", width=3
            )

            if radius_km < 2:
                zoom = 13
            elif radius_km < 5:
                zoom = 12
            elif radius_km < 10:
                zoom = 11
            elif radius_km < 25:
                zoom = 10
            elif radius_km < 50:
                zoom = 9
            elif radius_km < 100:
                zoom = 8
            else:
                zoom = 7

            self._maps_widget.set_position(lat, lon)
            self._maps_widget.set_zoom(zoom)

        except Exception as error:
            print(f"[MAPS] range circle failed: {error}")

    def _maps_show_range_circle(self):
        """Button: show the reachable area around the current location."""

        if self.maps_current_lat is None:
            messagebox.showinfo("Location Needed", "Press DETECT MY LOCATION first.")
            return

        range_km, source = self._maps_get_effective_range()

        if range_km is None:
            messagebox.showinfo(
                "Safe Range Unknown",
                "No live range yet from the Arduino Bridge. Enter a value in "
                "'Manual override (km)' to preview the reachable area."
            )
            return

        self._maps_draw_range_circle(self.maps_current_lat, self.maps_current_lon, range_km)

        self._maps_set_status(f"RANGE {range_km:.1f} KM ({source.upper()})", THEME["warn"])

    @staticmethod
    def _maps_ipinfo_lookup():
        """IP-based location (worker-thread safe). Returns (lat, lon, name)."""

        import urllib.request
        import json as json_module

        req = urllib.request.Request("https://ipinfo.io/json", headers={"User-Agent": "PRISM/1.0"})

        with urllib.request.urlopen(req, timeout=8) as response:
            payload = json_module.loads(response.read().decode("utf-8"))

        lat_str, lon_str = payload.get("loc", "").split(",", 1)

        parts = [p for p in (payload.get("city"), payload.get("region"), payload.get("country")) if p]

        return float(lat_str), float(lon_str), ", ".join(parts) or f"{lat_str}, {lon_str}"

    # ============================================================
    # RANGE ASSIST  v2
    #   overheat detected -> live safe range -> nearest SERVICE CENTRE
    #   reachable by road within that range -> route + voice guidance
    # ============================================================

    # Overall Status values that mean "battery overheating, stop and
    # get the vehicle serviced". Add "WARNING" to react earlier.
    AUTO_ASSIST_TRIGGER_STATUSES = ("CRITICAL", "FAULT")

    AUTO_ASSIST_COOLDOWN_S = 90        # never re-trigger faster than this
    # Used ONLY when an overheat happens and no safe range exists at all (no voltage
    # data, no manual override). A cautious short distance, always announced as
    # "assumed" - never presented as a real measurement.
    ASSIST_FALLBACK_RANGE_KM = 3.0
    # A battery pack cannot really be hotter than this (or colder than the low limit):
    # such a reading almost certainly means a faulty / disconnected thermocouple.
    IMPLAUSIBLE_TEMP_HIGH_C = 120.0
    IMPLAUSIBLE_TEMP_LOW_C = -20.0
    EV_PREFER_EXTRA_KM = 2.0           # an EV centre may be at most this much farther than the nearest
    ASSIST_MAX_CANDIDATES = 25         # places checked by real road distance

    EV_HINT_WORDS = (
        "EV", "ELECTRIC", "E-MOBILITY", "TATA", "MG ", "ATHER", "OLA ",
        "HYUNDAI", "MAHINDRA", "BYD", "KIA", "TESLA", "REVOLT", "TVS",
    )

    # ------------------------------------------------------------------
    # OVERHEAT BANNER  (red bar across the top of every tab)
    # ------------------------------------------------------------------

    def _overheat_banner_update(self, latest, overheating):
        """Show / refresh / hide the red alert bar. Independent of the MAPS
        tab and of the Auto checkbox: an overheating pack is ALWAYS shown."""

        banner = getattr(self, "overheat_banner", None)

        if banner is None:
            return

        try:

            if not overheating:

                self._overheat_active = False
                self._overheat_note = ""
                self._overheat_spoken = False

                if banner.winfo_ismapped():
                    banner.pack_forget()

                return

            self._overheat_active = True
            self._overheat_last_latest = latest

            hottest = latest.get("hottest_sensor", "")
            max_temp = latest.get("max_temp")
            status = str(latest.get("overall_status", "")).upper()

            text = f"\u26a0  BATTERY OVERHEATING ({status})"

            if hottest and max_temp is not None:

                text += f" \u2014 {hottest} at {float(max_temp):.1f}\u00b0C"

                if not (self.IMPLAUSIBLE_TEMP_LOW_C <= float(max_temp) <= self.IMPLAUSIBLE_TEMP_HIGH_C):
                    text += " (impossible value: check the thermocouple)"

            text += ".  Slow down and stop safely."

            if self._overheat_note:
                text += f"\n{self._overheat_note}"

            banner.config(text=text)

            if not banner.winfo_ismapped():

                try:
                    banner.pack(fill="x", before=self._body_frame)
                except (tk.TclError, AttributeError):
                    banner.pack(fill="x")

        except (tk.TclError, AttributeError, TypeError, ValueError) as error:
            print(f"[OVERHEAT BANNER] skipped: {error}")

    def _overheat_banner_set_note(self, text):
        """Second line of the banner: what PRISM is doing about it."""

        self._overheat_note = text

        if getattr(self, "_overheat_active", False) and getattr(self, "_overheat_last_latest", None):
            self._overheat_banner_update(self._overheat_last_latest, True)

    def _maps_auto_assist_check(self, latest):
        self._maps_last_overall_status = str(latest.get("overall_status", "")).upper()

        # the alert bar first: it must show even if everything below is skipped
        self._overheat_banner_update(
            latest, self._maps_last_overall_status in self.AUTO_ASSIST_TRIGGER_STATUSES
        )

        """
        Called for every new processed Arduino row. When the ML +
        aggregate status says the pack is overheating, PRISM plans the
        safe stop by itself: no button press needed. Fires once per
        overheat episode, re-arms when the status drops back down.
        """

        if not hasattr(self, "maps_dest_entry"):
            return                                   # MAPS tab not built

        status = str(latest.get("overall_status", "")).upper()
        range_safe = latest.get("range_safe")

        # keep the MAPS 'Live safe range' readout in sync with the sheet
        try:
            if range_safe is not None:
                self.maps_live_range_label.config(text=f"{range_safe:.2f} km", fg=THEME["good"])
        except (tk.TclError, AttributeError, TypeError, ValueError):
            pass

        overheating = status in self.AUTO_ASSIST_TRIGGER_STATUSES

        if not overheating:
            self._maps_auto_armed = True              # episode over -> re-arm
            return

        if not getattr(self, "_maps_auto_armed", True):
            return                                    # already handled this episode

        try:
            if not self.maps_auto_assist_var.get():

                # auto-reroute is off, but the driver must still be warned (once)
                if not getattr(self, "_overheat_spoken", False):
                    self._overheat_spoken = True
                    self._maps_ensure_voice_engine()
                    self._nav_say("Warning. Battery overheating. Slow down and stop safely.")

                return                                # driver switched auto off
        except (AttributeError, tk.TclError):
            pass

        now = time.time()

        if now - getattr(self, "_maps_auto_last_fire", 0.0) < self.AUTO_ASSIST_COOLDOWN_S:
            return

        # No safe range in this row (e.g. no voltage data yet)? Do NOT give up
        # silently - that left an overheating pack with no alert at all.
        #   1) last known range from the sheet, or the driver's manual override
        #   2) otherwise a cautious assumed range, clearly announced as assumed
        assumed = False

        if range_safe is None or range_safe <= 0:

            known, _source = self._maps_get_effective_range()

            if known is not None and known > 0:
                range_safe = known
            else:
                range_safe = self.ASSIST_FALLBACK_RANGE_KM
                assumed = True

        self._maps_auto_armed = False
        self._maps_auto_last_fire = now

        hottest = latest.get("hottest_sensor", "")
        max_temp = latest.get("max_temp")

        print(f"[RANGE ASSIST] AUTO: status={status}, hottest={hottest} "
              f"{max_temp}, range_safe={range_safe:.2f} km"
              f"{' (ASSUMED: no voltage data and no manual override)' if assumed else ''}")

        # bring the driver to the map and plan the stop automatically
        try:
            self.show_tab("MAPS")
            self._maps_set_mode("RANGE")
        except Exception:
            pass

        self._maps_range_assist(
            range_override=float(range_safe),
            auto=True,
            reason=(hottest, max_temp),
            assumed=assumed,
        )

    # ---- service-centre search: resilient to busy public servers ----

    OVERPASS_ENDPOINTS = (
        "https://overpass-api.de/api/interpreter",
        "https://overpass.kumi.systems/api/interpreter",
        "https://overpass.private.coffee/api/interpreter",
        "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
    )

    SEARCH_CACHE_SECONDS = 600          # reuse an identical search for 10 min

    # OSM tags that mean "a place that services/repairs cars"
    SERVICE_TAG_PAIRS = {
        ("shop", "car_repair"), ("shop", "car"), ("amenity", "car_repair"),
    }

    @staticmethod
    def _maps_bbox(lat, lon, radius_m):
        """(west, south, east, north) box that contains the search circle."""

        dlat = radius_m / 111320.0
        dlon = radius_m / (111320.0 * max(0.2, math.cos(math.radians(lat))))

        return (lon - dlon, lat - dlat, lon + dlon, lat + dlat)

    OVERPASS_HEDGE_DELAY_S = 1.5       # first mirror slower than this -> ask the next one too
    SEARCH_CACHE_SAME_SPOT_M = 300     # a cached search counts for any point this close
    PREFETCH_RADIUS_M = 10000          # service centres are pre-loaded this far around you

    # one lock for the shared search cache / in-flight table (worker threads)
    _MAPS_CACHE_LOCK = threading.Lock()

    def _maps_overpass_run(self, query, request_timeout=10):
        """
        Run one Overpass query and return (elements, host, errors, ok).

        FAST: the mirrors are not tried one after another any more (that
        meant up to 30 s of waiting per busy server). The first mirror is
        asked at once; if it has not answered within OVERPASS_HEDGE_DELAY_S
        - or has already failed - the next mirror is asked too, and the
        first CLEAN answer wins. A reply of "runtime error: Query timed out"
        (HTTP 200, empty list) is a failure, not "no results".
        """

        import queue
        import urllib.request
        import urllib.parse
        import json as json_module

        endpoints = list(self.OVERPASS_ENDPOINTS)
        payload = urllib.parse.urlencode({"data": query}).encode("utf-8")
        results = queue.Queue()

        def attempt(endpoint):

            host = endpoint.split("/")[2]

            try:

                req = urllib.request.Request(
                    endpoint, data=payload,
                    headers={"User-Agent": "PRISM/1.0 (educational EV project)"}
                )

                with urllib.request.urlopen(req, timeout=request_timeout) as response:
                    data = json_module.loads(response.read().decode("utf-8"))

                elements = data.get("elements", []) or []
                remark = str(data.get("remark", "") or "").strip()

                if not elements and "runtime error" in remark.lower():
                    raise RuntimeError(remark)

                note = f"{host}: partial answer ({remark[:50]})" if (remark and elements) else None

                results.put((host, True, elements, note))

            except Exception as error:
                results.put((host, False, [], f"{host}: {error}"))

        errors = []
        started = 0
        failed = 0
        hard_end = time.time() + request_timeout + self.OVERPASS_HEDGE_DELAY_S * len(endpoints) + 2.0

        def launch():
            nonlocal started
            threading.Thread(target=attempt, args=(endpoints[started],), daemon=True).start()
            started += 1

        launch()

        while True:

            remaining = hard_end - time.time()

            if remaining <= 0:
                errors.append("no mirror answered in time")
                return [], None, errors, False

            wait = min(remaining, self.OVERPASS_HEDGE_DELAY_S) if started < len(endpoints) else remaining

            try:
                host, ok, elements, note = results.get(timeout=wait)
            except queue.Empty:
                if started < len(endpoints):
                    launch()                    # still waiting -> ask the next mirror as well
                continue

            if note:
                errors.append(note)

            if ok:
                return elements, host, errors, True

            failed += 1

            if failed >= started:               # everything asked so far has failed
                if started < len(endpoints):
                    launch()
                else:
                    return [], None, errors, False

    # ---------- cache (a search for a bigger area answers a smaller one) ----------

    def _maps_cache_lookup(self, lat, lon, radius_m):
        """A fresh earlier search that covers this spot and radius, or None.
        Returns {"found": [...], "report": {...}}."""

        now = time.time()

        with self._MAPS_CACHE_LOCK:

            entries = getattr(self, "_maps_search_cache", None)

            if not isinstance(entries, list):
                entries = self._maps_search_cache = []

            entries[:] = [e for e in entries if now - e["ts"] < self.SEARCH_CACHE_SECONDS]

            for e in entries:

                if self._nav_haversine(lat, lon, e["lat"], e["lon"]) > self.SEARCH_CACHE_SAME_SPOT_M:
                    continue

                if e["radius_m"] < radius_m:
                    continue

                # a capped answer may be missing the nearest places: only reuse it as-is
                if not e["complete"] and e["radius_m"] != radius_m:
                    continue

                found = []

                for c in e["found"]:
                    d = self._nav_haversine(lat, lon, c["lat"], c["lon"])
                    if d <= radius_m:
                        found.append(dict(c, straight_km=d / 1000.0))

                found.sort(key=lambda f: f["straight_km"])

                return {"found": found, "report": dict(e["report"])}

        return None

    def _maps_cache_store(self, lat, lon, radius_m, found, report, complete):

        with self._MAPS_CACHE_LOCK:

            entries = getattr(self, "_maps_search_cache", None)

            if not isinstance(entries, list):
                entries = self._maps_search_cache = []

            entries.append({
                "ts": time.time(), "lat": lat, "lon": lon, "radius_m": radius_m,
                "found": [dict(c) for c in found], "report": dict(report), "complete": complete,
            })

            del entries[:-8]                    # keep the 8 newest

    def _maps_prefetch_service_centres(self, lat, lon):
        """Load the service centres around a known location in the
        background, so Range Assist can answer instantly in an emergency."""

        if self._maps_cache_lookup(lat, lon, self.PREFETCH_RADIUS_M) is not None:
            return

        key = (round(lat, 3), round(lon, 3))

        with self._MAPS_CACHE_LOCK:

            inflight = getattr(self, "_maps_inflight", None)

            if inflight is None:
                inflight = self._maps_inflight = {}

            if key in inflight:
                return

            done = threading.Event()
            inflight[key] = done

        def worker():

            try:
                self._maps_find_service_centres(lat, lon, self.PREFETCH_RADIUS_M, fallbacks=False, prefetch=True)
            except Exception as error:
                print(f"[PREFETCH] service centres skipped: {error}")
            finally:
                with self._MAPS_CACHE_LOCK:
                    self._maps_inflight.pop(key, None)
                done.set()

        threading.Thread(target=worker, daemon=True).start()

    # ---------- backup searches, all at once ----------

    def _maps_fallback_search(self, lat, lon, radius_m):
        """Photon (3 queries) and Nominatim (1 query) at the same time,
        each capped at 8 s. Returns (raw, tried, errors, any_ok, source)."""

        import urllib.request
        import urllib.parse
        import json as json_module

        west, south, east, north = self._maps_bbox(lat, lon, radius_m)

        guard = threading.Lock()
        raw = []
        errors = []
        state = {"photon_ok": False, "nominatim_ok": False, "photon_n": 0, "nominatim_n": 0}

        def photon(q):

            try:

                url = "https://photon.komoot.io/api/?" + urllib.parse.urlencode({
                    "q": q, "lat": f"{lat}", "lon": f"{lon}", "limit": "50",
                    "bbox": f"{west},{south},{east},{north}",
                })

                req = urllib.request.Request(url, headers={"User-Agent": "PRISM/1.0"})

                with urllib.request.urlopen(req, timeout=8) as response:
                    payload = json_module.loads(response.read().decode("utf-8"))

                with guard:
                    state["photon_ok"] = True

                    for feat in payload.get("features", []):

                        props = feat.get("properties", {}) or {}
                        coords = (feat.get("geometry") or {}).get("coordinates") or []

                        if (props.get("osm_key"), props.get("osm_value")) not in self.SERVICE_TAG_PAIRS:
                            continue

                        if len(coords) >= 2:
                            raw.append((float(coords[1]), float(coords[0]), props))
                            state["photon_n"] += 1

            except Exception as error:
                with guard:
                    errors.append(f"photon: {error}")

        def nominatim(q):

            try:

                url = "https://nominatim.openstreetmap.org/search?" + urllib.parse.urlencode({
                    "q": q, "format": "jsonv2", "limit": "40",
                    "viewbox": f"{west},{north},{east},{south}", "bounded": "1",
                })

                req = urllib.request.Request(url, headers={"User-Agent": "PRISM/1.0 (educational EV project)"})

                with urllib.request.urlopen(req, timeout=8) as response:
                    items = json_module.loads(response.read().decode("utf-8"))

                with guard:
                    state["nominatim_ok"] = True

                    for it in items or []:

                        cat = it.get("category") or it.get("class")
                        typ = it.get("type")

                        if (cat, typ) not in self.SERVICE_TAG_PAIRS:
                            continue

                        raw.append((
                            float(it["lat"]), float(it["lon"]),
                            {"name": it.get("name") or str(it.get("display_name", "")).split(",")[0],
                             "osm_key": cat, "osm_value": typ}
                        ))
                        state["nominatim_n"] += 1

            except Exception as error:
                with guard:
                    errors.append(f"nominatim: {error}")

        workers = [threading.Thread(target=photon, args=(q,), daemon=True)
                   for q in ("car repair", "car service centre", "car dealer")]
        workers.append(threading.Thread(target=nominatim, args=("car repair",), daemon=True))

        for t in workers:
            t.start()

        deadline = time.time() + 10.0

        for t in workers:
            t.join(max(0.1, deadline - time.time()))

        with guard:
            tried = []
            if state["photon_ok"]:
                tried.append("Photon")
            if state["nominatim_ok"]:
                tried.append("Nominatim")

            source = None
            if state["photon_n"]:
                source = "Photon search"
            elif state["nominatim_n"]:
                source = "Nominatim search"

            return list(raw), tried, list(errors), bool(tried), source

    def _maps_find_service_centres(self, lat, lon, radius_m, fallbacks=True, prefetch=False):
        """
        Worker-thread safe. Car service centres within radius_m of
        (lat, lon) as a list of {straight_km, lat, lon, name, ev},
        nearest first. Sets self._maps_last_search_report so "none found"
        can be explained honestly (not for background prefetches).

        Order: (1) cache / a running prefetch for this spot, (2) Overpass
        race across mirrors, (3) Photon + Nominatim in parallel - only if
        Overpass returned nothing and fallbacks are allowed.
        """

        # 1) already known?
        hit = self._maps_cache_lookup(lat, lon, radius_m)

        if hit is None and not prefetch:

            with self._MAPS_CACHE_LOCK:
                pending = (getattr(self, "_maps_inflight", None) or {}).get((round(lat, 3), round(lon, 3)))

            if pending is not None:
                self._maps_assist_stage = "Using the pre-loaded search\u2026"
                pending.wait(8.0)
                hit = self._maps_cache_lookup(lat, lon, radius_m)

        if hit is not None:

            if not prefetch:
                self._maps_last_search_report = dict(hit["report"], cached=True)
                print(f"[RANGE ASSIST] search {radius_m / 1000:.1f} km: {len(hit['found'])} place(s) from cache (instant)")

            return hit["found"]

        r = int(radius_m)
        around = f"(around:{r},{lat},{lon})"

        query = (
            "[out:json][timeout:15];("
            f'nwr["shop"~"(^|;)(car_repair|car)(;|$)"]{around};'
            f'nwr["amenity"="car_repair"]{around};'
            f'nwr["service:vehicle:car_repair"="yes"]{around};'
            ");out center 400;"
        )

        raw = []
        tried = []
        source = None

        # 2) Overpass, mirrors raced
        self._maps_assist_stage = "Asking OpenStreetMap\u2026"

        elements, host, errors, overpass_clean = self._maps_overpass_run(query)

        for el in elements:
            clat = el.get("lat") or (el.get("center") or {}).get("lat")
            clon = el.get("lon") or (el.get("center") or {}).get("lon")
            if clat is not None and clon is not None:
                raw.append((float(clat), float(clon), el.get("tags", {}) or {}))

        if overpass_clean:
            source = f"Overpass ({host})"
            tried.append("Overpass")

        complete = overpass_clean and len(elements) < 380      # the query is capped at 400

        # 3) backups, only when Overpass found nothing
        fallback_ok = False

        if not raw and fallbacks:

            self._maps_assist_stage = "Trying backup search\u2026"

            fb_raw, fb_tried, fb_errors, fb_ok, fb_source = self._maps_fallback_search(lat, lon, radius_m)

            raw.extend(fb_raw)
            tried.extend(fb_tried)
            errors.extend(fb_errors)
            fallback_ok = fb_ok

            if fb_raw:
                source = fb_source
                complete = False

        if not raw and not overpass_clean and not fallback_ok:
            raise RuntimeError(
                "map data servers unreachable - check the internet connection ("
                + "; ".join(errors[-3:]) + ")"
            )

        found = []
        seen = set()

        for clat, clon, tags in raw:

            key = (round(clat, 5), round(clon, 5))

            if key in seen:
                continue

            seen.add(key)

            straight_km = self._nav_haversine(lat, lon, clat, clon) / 1000.0

            if straight_km * 1000.0 > radius_m:
                continue

            cname = tags.get("name") or tags.get("brand") or tags.get("operator") or "Car service centre"

            blob = " ".join([str(cname).upper()] + [f"{k}={v}".upper() for k, v in tags.items()]) + " "
            is_ev = "ELECTRIC" in blob or any(w in blob for w in self.EV_HINT_WORDS)

            found.append({
                "straight_km": straight_km, "lat": clat, "lon": clon,
                "name": str(cname), "ev": is_ev,
            })

        found.sort(key=lambda f: f["straight_km"])

        report = {
            "source": source or "OpenStreetMap",
            "tried": tried,
            "found": len(found),
            "errors": errors,
            "radius_m": radius_m,
            "confirmed_empty": not found,
        }

        if not prefetch:
            self._maps_last_search_report = report

        print(
            f"[{'PREFETCH' if prefetch else 'RANGE ASSIST'}] search {radius_m / 1000:.1f} km: {len(found)} place(s) "
            f"via {report['source']}" + (f" | issues: {'; '.join(errors[:3])}" if errors else "")
        )

        if found:
            self._maps_cache_store(lat, lon, radius_m, found, report, complete)

        return found

    @staticmethod
    def _maps_route_ahead(points, segments, distance_covered):
        """Part of the route polyline still ahead of the vehicle."""

        if not points:
            return []

        if not segments or distance_covered <= 0:
            return list(points)

        for i, d in enumerate(segments):
            if d >= distance_covered:
                return list(points[max(0, i - 1):])

        return [points[-1]]

    def _maps_distance_to_route_km(self, lat, lon, route_points):
        """Shortest straight-line distance from a place to the route."""

        if not route_points:
            return float("inf")

        step = max(1, len(route_points) // 400)     # cap the work
        best = float("inf")

        for i in range(0, len(route_points), step):
            p = route_points[i]
            d = self._nav_haversine(lat, lon, p[0], p[1])
            if d < best:
                best = d

        return best / 1000.0

    def _maps_assumed_note(self):
        """' (assumed: no voltage data)' while an emergency runs on the fallback range."""
        return " (ASSUMED: no voltage data)" if getattr(self, "_maps_assist_assumed", False) else ""

    def _maps_range_assist(self, range_override=None, auto=False, reason=None, assumed=False):
        """
        The PRISM emergency flow:
          1. battery overheat detected (automatically, or button press)
          2. current location
          3. Range_safe from SoC/SoH (live sheet / override / manual entry)
          4. car service centres from OpenStreetMap near us
          5. keep only those reachable BY ROAD within Range_safe
          6. route to the nearest one and start voice navigation
        """

        if range_override is not None:
            range_km, source = float(range_override), "live"
        else:
            range_km, source = self._maps_get_effective_range()

        if range_km is None or range_km <= 0:

            # manual button press with no range at all: use the assumed
            # fallback rather than showing a popup and doing nothing
            range_km = self.ASSIST_FALLBACK_RANGE_KM
            assumed = True

        # ---- one search at a time ----
        # (button double-clicks, or auto-trigger + manual press, used to start
        # several searches that fought each other)
        now = time.time()

        if getattr(self, "_maps_assist_busy", False) and now - getattr(self, "_maps_assist_t0", 0.0) < 45.0:
            print("[RANGE ASSIST] a search is already running - repeat request ignored")
            return

        self._maps_assist_busy = True
        self._maps_assist_assumed = bool(assumed)
        self._maps_assist_t0 = now
        self._maps_assist_gen = getattr(self, "_maps_assist_gen", 0) + 1
        gen = self._maps_assist_gen
        self._maps_assist_stage = "Starting\u2026"

        # ---- snapshot the trip BEFORE the emergency overrides it ----
        # If the driver is mid-trip, search from where the VEHICLE is now
        # (not where the trip started) and prefer service centres along
        # the road still ahead toward their destination.
        trip_active = bool(getattr(self, "_nav_running", False))
        trip_dest = (
            (self.maps_dest_name or "").split(",")[0]
            if (trip_active and self.maps_route_points) else ""
        )

        known_lat = self.maps_current_lat
        known_lon = self.maps_current_lon
        known_name = self.maps_current_name

        route_ahead = []

        if trip_active and getattr(self, "_nav_last_position", None):

            known_lat, known_lon = self._nav_last_position
            known_name = "Vehicle position (on trip)"

            route_ahead = self._maps_route_ahead(
                self.maps_route_points, self._nav_segments, self._nav_distance_covered
            )

        # NOTE: a route that is merely STORED (calculated earlier, maybe from
        # another place, maybe already finished) is NOT "the road ahead". It
        # used to be treated as such, so the centre at the end of an old route
        # kept winning from every new location. Only a trip actually being
        # driven (navigation running) counts.

        # an emergency overrides any trip in progress
        if trip_active:
            self._maps_stop_navigation()

        self._maps_ensure_voice_engine()

        opener = "Battery overheat detected. " if auto else ""

        if reason and reason[0] and reason[1] is not None:
            try:
                opener += f"Sensor {reason[0]} is at {float(reason[1]):.0f} degrees. "
            except (TypeError, ValueError):
                pass

        if assumed:
            range_phrase = (
                f"The safe range is unknown because no voltage data is coming in, "
                f"so I am assuming {range_km:.1f} kilometers. "
            )
        else:
            range_phrase = f"Estimated safe range is {range_km:.1f} kilometers. "

        sensor_phrase = ""

        try:
            if reason and reason[1] is not None and not (
                self.IMPLAUSIBLE_TEMP_LOW_C <= float(reason[1]) <= self.IMPLAUSIBLE_TEMP_HIGH_C
            ):
                sensor_phrase = (
                    "That reading is beyond any real battery temperature, "
                    "so please also check the thermocouple. "
                )
        except (TypeError, ValueError):
            pass

        self._nav_say(
            f"{opener}Please slow down and prepare to stop. "
            f"{range_phrase}{sensor_phrase}"
            f"Searching for the nearest service centre within that range."
        )

        self._maps_assist_list_clear("Searching service centres\u2026")

        self._overheat_banner_set_note(
            f"Searching for a service centre within {range_km:.1f} km{self._maps_assumed_note()}\u2026"
        )

        self._maps_set_status("RANGE ASSIST\u2026", THEME["warn"])
        self.maps_verdict_label.config(
            text=f"Searching service centres within {range_km:.1f} km{self._maps_assumed_note()}\u2026",
            fg=THEME["warn"]
        )

        def deliver(fn, *args):
            """Hand a result to the UI thread - unless a newer search has
            started in the meantime, then the old result is dropped."""

            def run():
                if gen != self._maps_assist_gen:
                    print("[RANGE ASSIST] older search result ignored")
                    return
                self._maps_assist_busy = False
                fn(*args)

            self.root.after(0, run)

        self._maps_assist_tick()            # live "Asking OpenStreetMap... 3 s" readout

        def worker():

            try:

                import urllib.request
                import urllib.parse
                import json as json_module

                # ---- 1) location ----
                if known_lat is None:
                    lat, lon, name, _acc, _src = self._maps_locate()
                    self.maps_location_source = _src
                else:
                    lat, lon, name = known_lat, known_lon, known_name

                # ---- 2) service centres from OpenStreetMap ----
                # Anything reachable within X km by ROAD must lie inside an
                # X km straight-line circle, so that circle is the search area.
                # (mirrors + Photon fallback live in _maps_find_service_centres)
                def query_service_centres(radius_m, fallbacks=True):
                    return self._maps_find_service_centres(lat, lon, radius_m, fallbacks=fallbacks)

                search_m = max(500.0, min(range_km * 1000.0, 50000.0))
                candidates = query_service_centres(search_m)

                # remember what the search covered so "none" can be explained
                report = dict(getattr(self, "_maps_last_search_report", {}) or {})

                nearest_outside = None

                if not candidates:
                    # nothing inside range: look wider only to REPORT the nearest
                    try:
                        # only to REPORT the nearest one: Overpass only, no slow backups
                        wider = query_service_centres(min(search_m * 3, 80000.0), fallbacks=False)
                        nearest_outside = wider[0] if wider else None
                    except Exception as error:
                        print(f"[RANGE ASSIST] wider search skipped: {error}")

                    deliver(self._maps_range_assist_none,
                            lat, lon, name, range_km, nearest_outside, 0, report)
                    return

                top = candidates[:self.ASSIST_MAX_CANDIDATES]

                # ---- 3) real road distance to every candidate, ONE request ----
                self._maps_assist_stage = "Measuring road distances\u2026"

                for c in top:
                    c["road_km"] = c["straight_km"] * self.ROAD_DETOUR_FACTOR   # fallback
                    c["road_known"] = False

                try:
                    coords = f"{lon},{lat};" + ";".join(f"{c['lon']},{c['lat']}" for c in top)
                    url = (
                        "https://router.project-osrm.org/table/v1/driving/"
                        f"{coords}?sources=0&annotations=distance"
                    )
                    req = urllib.request.Request(url, headers={"User-Agent": "PRISM/1.0"})
                    with urllib.request.urlopen(req, timeout=10) as response:
                        table = json_module.loads(response.read().decode("utf-8"))

                    row = (table.get("distances") or [[]])[0]

                    for i, c in enumerate(top):
                        d = row[i + 1] if i + 1 < len(row) else None
                        if d is not None:
                            c["road_km"] = float(d) / 1000.0
                            c["road_known"] = True

                except Exception as error:
                    print(f"[RANGE ASSIST] OSRM table failed, using detour estimate: {error}")

                # ---- 4) ONLY places reachable within the safe range ----
                reachable = sorted(
                    [c for c in top if c["road_km"] <= range_km],
                    key=lambda c: c["road_km"]
                )

                if not reachable:
                    nearest_outside = min(top, key=lambda c: c["road_km"])
                    deliver(self._maps_range_assist_none,
                            lat, lon, name, range_km, nearest_outside, len(top), report)
                    return

                # mid-trip: prefer centres close to the road still ahead
                # (a quick stop on the way), else the nearest reachable one
                ON_ROUTE_KM = 0.7

                for c in reachable:
                    c["route_km"] = (
                        self._maps_distance_to_route_km(c["lat"], c["lon"], route_ahead)
                        if route_ahead else float("inf")
                    )

                on_route = [c for c in reachable if c["route_km"] <= ON_ROUTE_KM]
                pool = on_route or reachable

                # nearest wins. An EV specialist is preferred only when it is
                # about as close (within EV_PREFER_EXTRA_KM of the nearest) -
                # a far-away EV centre must not beat a close one.
                nearest = pool[0]
                ev_pool = [
                    c for c in pool
                    if c["ev"] and c["road_km"] <= nearest["road_km"] + self.EV_PREFER_EXTRA_KM
                ]
                best = ev_pool[0] if ev_pool else nearest

                result = {
                    "lat": lat, "lon": lon, "name": name,
                    "best": best, "reachable": reachable,
                    "range_km": range_km, "auto": auto,
                    "on_route": bool(on_route) and best in on_route,
                    "trip_dest": trip_dest if route_ahead else "",
                }

                deliver(self._maps_range_assist_apply, result)

            except Exception as error:

                import traceback
                traceback.print_exc()

                def _fail(err=error):
                    self._maps_set_status("RANGE ASSIST FAILED", THEME["bad"])
                    self._overheat_banner_set_note(
                        "Service-centre search failed. Stop safely and let the pack cool. Retrying shortly."
                    )
                    # re-arm so the next critical row (after the cooldown) tries again,
                    # instead of staying silent for the rest of the overheat
                    self._maps_auto_armed = True
                    self.maps_verdict_label.config(
                        text=f"Range assist failed: {err}", fg=THEME["bad"]
                    )
                    self._nav_say(
                        "I could not search for service centres right now. "
                        "Please stop safely and let the battery cool."
                    )
                    try:
                        messagebox.showwarning("Range Assist", f"Range assist failed:\n\n{err}")
                    except Exception:
                        pass

                deliver(_fail)

        threading.Thread(target=worker, daemon=True).start()

    def _maps_assist_tick(self):
        """While a Range Assist search runs, show what it is doing and for
        how long, so a slow server looks like progress and not a freeze."""

        if not getattr(self, "_maps_assist_busy", False):
            return

        try:
            elapsed = time.time() - self._maps_assist_t0
            stage = getattr(self, "_maps_assist_stage", "Searching")
            self.maps_assist_list_title.config(text=f"{stage}  {elapsed:.0f} s")
        except (tk.TclError, AttributeError):
            return

        self.root.after(400, self._maps_assist_tick)

    def _maps_range_assist_none(self, lat, lon, name, range_km, nearest_outside, checked, report=None):
        """No service centre is reachable within the safe range: do NOT send
        the driver past their range - say exactly why and tell them to stay
        parked. Three different situations get three different messages."""

        self.maps_current_lat, self.maps_current_lon, self.maps_current_name = lat, lon, name
        self.maps_current_label.config(text=f"{name}\n({lat:.4f}, {lon:.4f})", fg=THEME["good"])

        self._maps_place_origin_marker(lat, lon, name)
        self._maps_draw_range_circle(lat, lon, range_km)

        self._maps_set_status("NO SERVICE CENTRE IN RANGE", THEME["bad"])
        self._overheat_banner_set_note(
            f"No service centre is reachable within {range_km:.1f} km{self._maps_assumed_note()}. "
            f"Stay parked, let the pack cool, call roadside assistance."
        )
        self._maps_assist_list_clear("No reachable service centre \u2014 see the message below.")

        report = report or {}
        tried = " + ".join(report.get("tried") or []) or "OpenStreetMap"

        if nearest_outside is not None:

            dist = nearest_outside.get("road_km", nearest_outside["straight_km"] * self.ROAD_DETOUR_FACTOR)

            if checked:
                detail = (
                    f"{checked} service centre{'s lie' if checked != 1 else ' lies'} within {range_km:.1f} km{self._maps_assumed_note()} "
                    f"in a straight line, but none is reachable by ROAD within the safe range. "
                    f"Nearest by road: '{nearest_outside['name']}' at {dist:.1f} km."
                )
            else:
                detail = (
                    f"No service centre within {range_km:.1f} km{self._maps_assumed_note()}. Nearest on the map: "
                    f"'{nearest_outside['name']}', about {dist:.1f} km away."
                )

            spoken = (
                f"No service centre is reachable within your safe range of "
                f"{range_km:.1f} kilometers. The nearest one is {dist:.1f} kilometers away. "
            )

        else:

            detail = (
                f"OpenStreetMap lists no car service centre within {range_km:.1f} km of "
                f"this location (searched via {tried})."
            )
            spoken = "No service centre was found nearby. "

        # a city-centre (IP-based) start point makes a small circle miss everything
        if str(getattr(self, "maps_location_source", "") or "").upper().startswith("IP"):
            detail += (
                "\nYour location is only city-level accurate (IP-based). Right-click the map "
                "\u2192 'Set my location here' for a precise start point, then retry."
            )

        self.maps_verdict_label.config(
            text=f"\u2717 {detail}\nStay parked, let the pack cool, and call roadside assistance.",
            fg=THEME["bad"]
        )

        self._nav_say(
            spoken + "Please stay parked, let the battery cool down, "
            "and call roadside assistance."
        )

    def _maps_range_assist_apply(self, r):
        """Route to the chosen reachable service centre and navigate."""

        self.maps_current_lat, self.maps_current_lon, self.maps_current_name = r["lat"], r["lon"], r["name"]
        self.maps_current_label.config(
            text=f"{r['name']}\n({r['lat']:.4f}, {r['lon']:.4f})", fg=THEME["good"]
        )

        self._maps_place_origin_marker(r["lat"], r["lon"], r["name"])
        self._maps_draw_range_circle(r["lat"], r["lon"], r["range_km"])

        best = r["best"]
        label = best["name"] + ("  (EV)" if best["ev"] else "")

        self._overheat_banner_set_note(
            f"Heading to {best['name']} \u2014 {best['road_km']:.1f} km by road, within the safe range."
        )

        # fill the destination as if the driver had picked it
        self.maps_dest_entry.delete(0, tk.END)
        self.maps_dest_entry.insert(0, label)
        self.maps_dest_locked = (best["lat"], best["lon"], label)
        self.maps_return_var.set(False)

        self._maps_assist_list_fill(r)

        others = len(r["reachable"]) - 1
        extra = (
            f" {others} other{'s' if others != 1 else ''} also within range \u2014 "
            f"pick one from the list to go there instead."
        ) if others > 0 else ""

        if r.get("on_route") and r.get("trip_dest"):
            where = f"on your way to {r['trip_dest']}"
        else:
            where = "near you"

        trip_note = (
            f" Your trip to {r['trip_dest']} is paused." if r.get("trip_dest") else ""
        )

        self._nav_say(
            f"Found {best['name']} {where}, {best['road_km']:.1f} kilometers away, "
            f"within your safe range.{extra}{trip_note} Starting navigation."
        )

        # route there, then start voice navigation automatically
        self._maps_autostart_nav = True
        self._maps_calculate_route()

    # ============================================================
    # LOCATION  (accurate first, approximate fallback)
    # ============================================================
    #
    # 1) Windows Location service (Wi-Fi positioning, like Google Maps
    #    on a laptop) - typically 20-50 m. Needs:
    #       pip install winrt-Windows.Devices.Geolocation winrt-Windows.Foundation
    #    (or: pip install winsdk), plus Windows Settings -> Privacy ->
    #    Location ON and "Let desktop apps access your location" ON.
    # 2) IP geolocation (ipinfo.io) - only city-level; your ISP's
    #    location, usually the city centre. Clearly labelled as approx.
    # 3) Manual: right-click the map -> "Set my location here".

    @staticmethod
    def _maps_windows_location(timeout_s=12):
        """Returns (lat, lon, accuracy_m) from the Windows Location API."""

        geo = None

        try:
            from winrt.windows.devices import geolocation as geo          # pywinrt
        except Exception:
            try:
                from winsdk.windows.devices import geolocation as geo     # winsdk
            except Exception:
                raise RuntimeError(
                    "Windows Location module not installed "
                    "(pip install winrt-Windows.Devices.Geolocation winrt-Windows.Foundation)"
                )

        async def _get():

            try:
                access = await geo.Geolocator.request_access_async()
                if int(access) != int(geo.GeolocationAccessStatus.ALLOWED):
                    raise RuntimeError(
                        "Windows location access is off (Settings > Privacy > Location)"
                    )
            except AttributeError:
                pass

            locator = geo.Geolocator()

            try:
                locator.desired_accuracy = geo.PositionAccuracy.HIGH
            except Exception:
                pass

            pos = await asyncio.wait_for(locator.get_geoposition_async(), timeout_s)

            coord = pos.coordinate
            p = coord.point.position

            return float(p.latitude), float(p.longitude), float(coord.accuracy)

        return asyncio.run(_get())

    @staticmethod
    def _maps_reverse_geocode(lat, lon):
        """Street / area name for a coordinate (OpenStreetMap Nominatim)."""

        import urllib.request
        import urllib.parse
        import json as json_module

        url = "https://nominatim.openstreetmap.org/reverse?" + urllib.parse.urlencode({
            "lat": f"{lat:.6f}", "lon": f"{lon:.6f}",
            "format": "json", "zoom": "17", "addressdetails": "1",
        })

        req = urllib.request.Request(url, headers={"User-Agent": "PRISM/1.0 (educational EV project)"})

        with urllib.request.urlopen(req, timeout=8) as response:
            payload = json_module.loads(response.read().decode("utf-8"))

        addr = payload.get("address", {}) or {}

        local = (
            addr.get("road") or addr.get("neighbourhood") or addr.get("suburb")
            or addr.get("quarter") or addr.get("village")
        )
        area = addr.get("suburb") or addr.get("neighbourhood") or addr.get("quarter")
        city = addr.get("city") or addr.get("town") or addr.get("county") or addr.get("state_district")

        parts = []
        for p in (local, area, city):
            if p and p not in parts:
                parts.append(p)

        return ", ".join(parts) if parts else payload.get("display_name", f"{lat:.4f}, {lon:.4f}")

    def _maps_locate(self):
        """Worker-thread safe. Returns (lat, lon, name, accuracy_m, source)."""

        win_error = None

        try:

            lat, lon, acc = self._maps_windows_location()

            try:
                name = self._maps_reverse_geocode(lat, lon)
            except Exception:
                name = f"{lat:.5f}, {lon:.5f}"

            return lat, lon, name, acc, "Windows Location"

        except Exception as error:
            win_error = error
            print(f"[MAPS] Windows Location unavailable ({error}) - falling back to IP location")

        lat, lon, name = self._maps_ipinfo_lookup()

        self._maps_last_locate_note = f"Approximate (IP-based). Accurate location failed: {win_error}"

        return lat, lon, name, None, "IP address (approx.)"

    def _maps_set_location(self, lat, lon, name, accuracy_m=None, source="Manual"):
        """Main-thread: store the location and update label + map."""

        self.maps_current_lat = lat
        self.maps_current_lon = lon
        self.maps_current_name = name
        self.maps_location_source = source
        self.maps_location_accuracy = accuracy_m

        if accuracy_m is not None:
            quality = f"\u00b1{accuracy_m:.0f} m \u00b7 {source}"
            colour = THEME["good"]
        elif source == "Manual":
            quality = "set on map"
            colour = THEME["good"]
        else:
            quality = f"city-level only \u00b7 {source} \u00b7 right-click map to correct"
            colour = THEME["warn"]

        try:
            self.maps_current_label.config(
                text=f"{name}\n({lat:.5f}, {lon:.5f})  {quality}",
                fg=colour
            )
        except (tk.TclError, AttributeError):
            pass

        self._maps_place_origin_marker(lat, lon, name)

        # warm the cache now, so Range Assist answers instantly in an emergency
        try:
            self._maps_prefetch_service_centres(lat, lon)
        except Exception as error:
            print(f"[PREFETCH] skipped: {error}")

    def _maps_set_location_from_click(self, coords):
        """Right-click map menu: 'Set my location here'."""

        lat, lon = float(coords[0]), float(coords[1])

        self._maps_set_location(lat, lon, f"{lat:.5f}, {lon:.5f}", None, "Manual")
        self._maps_set_status("LOCATION SET", THEME["good"])

        def worker():
            try:
                name = self._maps_reverse_geocode(lat, lon)
                self.root.after(0, lambda: self._maps_set_location(lat, lon, name, None, "Manual"))
            except Exception:
                pass

        threading.Thread(target=worker, daemon=True).start()

    def _maps_set_dest_from_click(self, coords):
        """Right-click map menu: 'Navigate here'."""

        lat, lon = float(coords[0]), float(coords[1])
        label = f"Pinned point ({lat:.4f}, {lon:.4f})"

        self.maps_dest_entry.delete(0, tk.END)
        self.maps_dest_entry.insert(0, label)
        self.maps_dest_locked = (lat, lon, label)

        if self.maps_current_lat is not None:
            self._maps_calculate_route()

    def _maps_ensure_widget(self):
        """Create the tkintermapview widget on first use. Called from
        show_tab('MAPS') via after() so the tab switch completes first
        and the user sees 'Loading map…' instead of a frozen window."""

        if self._maps_widget_ready:
            return

        self._maps_widget_ready = True

        holder = self._maps_map_holder

        if not TKINTERMAPVIEW_AVAILABLE:
            return

        try:

            self._maps_widget = tkintermapview.TkinterMapView(
                holder, corner_radius=10
            )

            # remove the loading label and show the real map
            try:
                self._maps_loading_label.destroy()
            except Exception:
                pass

            self._maps_widget.pack(fill="both", expand=True)

            self._maps_widget.set_tile_server(
                "https://mt0.google.com/vt/lyrs=m&hl=en&x={x}&y={y}&z={z}&s=Ga"
            )
            self._maps_widget.set_position(12.9716, 77.5946)
            self._maps_widget.set_zoom(6)

            self._maps_widget.add_right_click_menu_command(
                label="\U0001f4cd Set my location here",
                command=self._maps_set_location_from_click,
                pass_coords=True,
            )
            self._maps_widget.add_right_click_menu_command(
                label="\U0001f3af Navigate here",
                command=self._maps_set_dest_from_click,
                pass_coords=True,
            )

        except Exception as error:

            print(f"[MAPS] tkintermapview init failed: {error}")
            self._maps_widget = None

            # fall back to the schematic canvas
            try:
                self._maps_loading_label.destroy()
            except Exception:
                pass

            self._maps_fallback_canvas = tk.Canvas(
                holder, bg=THEME["bg_card_alt"], highlightthickness=0
            )
            self._maps_fallback_canvas.pack(fill="both", expand=True)

    def _maps_detect_gps(self):
        """DETECT MY LOCATION: Windows Location (accurate) first, then IP."""

        self._maps_set_status("DETECTING LOCATION\u2026", THEME["warn"])
        self.maps_current_label.config(text="Detecting\u2026", fg=THEME["warn"])

        def worker():

            try:

                lat, lon, name, acc, source = self._maps_locate()

                def _apply():
                    self._maps_set_location(lat, lon, name, acc, source)
                    if acc is not None:
                        self._maps_set_status("LOCATION OK", THEME["good"])
                    else:
                        self._maps_set_status("APPROX LOCATION", THEME["warn"])

                self.root.after(0, _apply)

            except Exception as error:

                def _fail(error=error):
                    self.maps_current_label.config(
                        text=f"Detection failed: {error}\nRight-click the map \u2192 'Set my location here'",
                        fg=THEME["bad"]
                    )
                    self._maps_set_status("LOCATION FAILED", THEME["bad"])

                self.root.after(0, _fail)

        threading.Thread(target=worker, daemon=True).start()

    def _maps_calculate_route(self):
        """Geocode destination + fetch driving distance + compare."""

        destination = self.maps_dest_entry.get().strip()

        if not destination:
            messagebox.showwarning(
                "Destination Required",
                "Enter a destination place name or address."
            )
            return

        if self.maps_current_lat is None or self.maps_current_lon is None:
            messagebox.showwarning(
                "Location Required",
                "Detect your current GPS location first."
            )
            return

        # a finished trip (arrived banner / parked car icon) must not linger
        # once a new route is being planned
        self._nav_clear_finished_trip()

        # every request gets a number: if the driver asks again before this
        # one answers, the older answer is dropped instead of overwriting
        self._maps_route_gen = getattr(self, "_maps_route_gen", 0) + 1
        route_gen = self._maps_route_gen

        self._maps_set_status("CALCULATING\u2026", THEME["warn"])

        # reset result labels while working
        for label in (
            self.maps_route_distance_label,
            self.maps_total_distance_label,
            self.maps_range_safe_label,
            self.maps_margin_label,
        ):
            label.config(text="\u2026", fg=THEME["text_dim"])

        self.maps_verdict_label.config(text="", fg=THEME["text_dim"])

        include_return = bool(self.maps_return_var.get())
        origin_lat = self.maps_current_lat
        origin_lon = self.maps_current_lon
        # live Range_safe from the sheet, else the manual override
        range_safe, _range_source = self._maps_get_effective_range()

        # if the user picked a Photon suggestion, we already know
        # exact coordinates — skip Nominatim (which often fails on
        # local place names like colleges/hospitals)
        preresolved_dest = self.maps_dest_locked

        def worker():

            try:

                import urllib.request
                import urllib.parse
                import json as json_module

                # 1) resolve destination coordinates
                if preresolved_dest is not None:

                    dest_lat, dest_lon, dest_name = preresolved_dest

                else:

                    # user typed but didn't pick a suggestion — try
                    # Nominatim biased by GPS (using viewbox), then a
                    # plain lookup as a last resort
                    dest_lat = None
                    dest_lon = None
                    dest_name = None

                    lookup_urls = []

                    if origin_lat is not None and origin_lon is not None:
                        # bounding box roughly +/- 0.5 degrees around GPS
                        # to favour local results first
                        vb = f"{origin_lon - 0.5},{origin_lat + 0.5},{origin_lon + 0.5},{origin_lat - 0.5}"
                        lookup_urls.append(
                            "https://nominatim.openstreetmap.org/search?"
                            + urllib.parse.urlencode({
                                "q": destination,
                                "format": "json",
                                "limit": 1,
                                "viewbox": vb,
                                "bounded": "1",
                            })
                        )

                    lookup_urls.append(
                        "https://nominatim.openstreetmap.org/search?"
                        + urllib.parse.urlencode({
                            "q": destination,
                            "format": "json",
                            "limit": 1,
                        })
                    )

                    for url in lookup_urls:

                        try:
                            req = urllib.request.Request(
                                url, headers={"User-Agent": "PRISM/1.0 (educational battery project)"}
                            )
                            with urllib.request.urlopen(req, timeout=12) as response:
                                geo_payload = json_module.loads(response.read().decode("utf-8"))

                            if geo_payload:
                                dest = geo_payload[0]
                                dest_lat = float(dest["lat"])
                                dest_lon = float(dest["lon"])
                                dest_name = dest.get("display_name", destination)
                                break

                        except Exception:
                            continue

                    if dest_lat is None:
                        raise ValueError(
                            "Destination not found. Try picking a suggestion from "
                            "the dropdown, or use a nearby landmark's name."
                        )

                # 2) road route: OpenRouteService if a key is set,
                # otherwise OSRM. Both return real road distance, the
                # road-following coordinate list, and turn-by-turn steps.
                distance_m, route_points, directions, engine = self._maps_fetch_route(
                    origin_lat, origin_lon, dest_lat, dest_lon
                )

                outbound_km = distance_m / 1000.0
                total_km = outbound_km * 2 if include_return else outbound_km

                if not route_points:
                    route_points = [(origin_lat, origin_lon), (dest_lat, dest_lon)]

                print(f"[MAPS] route via {engine}: {outbound_km:.2f} km, {len(directions)} steps")

                def _apply():
                    self.maps_route_distance_label.config(
                        text=f"{outbound_km:.2f} km  \u2014  {dest_name.split(',')[0]}",
                        fg=THEME["text"]
                    )

                    if include_return:
                        self.maps_total_distance_label.config(
                            text=f"{total_km:.2f} km  (outbound + return)",
                            fg=THEME["text"]
                        )
                    else:
                        self.maps_total_distance_label.config(
                            text=f"{total_km:.2f} km",
                            fg=THEME["text"]
                        )

                    # place destination marker + draw route path on map
                    self.maps_dest_lat = dest_lat
                    self.maps_dest_lon = dest_lon
                    self.maps_dest_name = dest_name
                    self.maps_route_points = route_points
                    self.maps_directions = directions

                    self._maps_place_dest_marker_and_path(
                        dest_lat, dest_lon, dest_name, route_points
                    )

                    # populate the directions panel
                    self._maps_render_directions(directions)

                    if range_safe is None:
                        self.maps_range_safe_label.config(
                            text="Not available \u2014 waiting for Arduino data",
                            fg=THEME["text_dim"]
                        )
                        self.maps_margin_label.config(text="--", fg=THEME["text_dim"])
                        self.maps_verdict_label.config(
                            text="\u26a0  RUN ARDUINO BRIDGE FIRST TO COMPUTE RANGE",
                            fg=THEME["warn"]
                        )
                    else:
                        margin = range_safe - total_km

                        self.maps_range_safe_label.config(
                            text=f"{range_safe:.2f} km",
                            fg=THEME["accent"]
                        )
                        self.maps_margin_label.config(
                            text=f"{margin:+.2f} km",
                            fg=THEME["good"] if margin >= 0 else THEME["bad"]
                        )

                        if margin >= 0:
                            self.maps_verdict_label.config(
                                text=f"\u2713  WITHIN SAFE RANGE  ({margin:.1f} km spare)",
                                fg=THEME["good"]
                            )
                        else:
                            self.maps_verdict_label.config(
                                text=f"\u2717  EXCEEDS SAFE RANGE  (short by {-margin:.1f} km)",
                                fg=THEME["bad"]
                            )

                    self._maps_set_status("ROUTE OK", THEME["good"])

                    # trip longer than the safe range? -> plan charging stops
                    try:
                        self._maps_charge_after_route(range_safe, total_km)
                    except Exception as error:
                        print(f"[CHARGING] skipped: {error}")

                    # Range Assist asked for hands-free navigation
                    if getattr(self, "_maps_autostart_nav", False):
                        self._maps_autostart_nav = False
                        self.root.after(1500, self._maps_start_navigation)

                self.root.after(0, lambda: _apply() if route_gen == self._maps_route_gen
                                else print("[MAPS] older route result ignored"))

            except Exception as error:

                def _fail(error=error):
                    for label in (
                        self.maps_route_distance_label,
                        self.maps_total_distance_label,
                        self.maps_range_safe_label,
                        self.maps_margin_label,
                    ):
                        label.config(text="--", fg=THEME["text_dim"])

                    self.maps_verdict_label.config(
                        text=f"Route calculation failed: {error}",
                        fg=THEME["bad"]
                    )
                    self._maps_set_status("ROUTE FAILED", THEME["bad"])
                    self._maps_autostart_nav = False
                    self._maps_keep_charge_list = False

                self.root.after(0, lambda: _fail() if route_gen == self._maps_route_gen
                                else print("[MAPS] older route error ignored"))

        threading.Thread(target=worker, daemon=True).start()


# ============================================================
# START PROGRAM
# ============================================================

if __name__ == "__main__":

    root = tk.Tk()

    app = PRISMApp(root)

    root.mainloop()
