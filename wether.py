"""
╔══════════════════════════════════════════════════════════════════════╗
║          WEATHER FORECASTING USING MACHINE LEARNING                 ║
║          Datasets : Europe 18-City CSV (65k+ rows) &                ║
║                     All-India 26-City SQLite DB (~199k rows)        ║
╚══════════════════════════════════════════════════════════════════════╝
"""

import pathlib
import re
import sqlite3
import sys
import warnings

import colorama
import joblib
import numpy as np
import pandas as pd
from colorama import Fore, Style
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
colorama.init(autoreset=True)

# ─────────────────────────────────────────────────────────────────────────────
#  PATHS
# ─────────────────────────────────────────────────────────────────────────────
BASE_DIR = pathlib.Path(__file__).resolve().parent
EUROPE_CSV_PATH = BASE_DIR / "weather_prediction_dataset.csv"
INDIA_DB_PATH = BASE_DIR / "india_weather.db"
MODEL_PATH = BASE_DIR / "saved_model.pkl"

# ─────────────────────────────────────────────────────────────────────────────
#  DATASET CONFIGURATIONS
# ─────────────────────────────────────────────────────────────────────────────
FEATURES = [
    "month",
    "humidity",
    "pressure",
    "wind_speed",
    "global_radiation",
    "precipitation",
]
TARGET = "temp_mean"

DATASET_PROFILES = {
    "india": {
        "name": "All-India Weather SQLite DB (26 Cities, 2015–2025)",
        "labels": {
            "month":            "Month (1-12)",
            "humidity":         "Humidity (%)",
            "pressure":         "Surface Pressure (hPa)",
            "wind_speed":       "Wind Speed (m/s)",
            "global_radiation": "Solar Radiation (MJ/m²)",
            "precipitation":    "Precipitation (mm)",
        },
        "defaults": [6, 68.0, 995.0, 3.2, 18.5, 2.0],
        "humidity_high": (80.0, 90.0),
        "precip_high": 5.0,
    },
    "europe": {
        "name": "Europe Multi-City CSV (18 Cities, 2000–2010)",
        "labels": {
            "month":            "Month (1-12)",
            "humidity":         "Humidity (0-1 fraction)",
            "pressure":         "Sea-Level Pressure (1000 hPa)",
            "wind_speed":       "Wind Speed (m/s)",
            "global_radiation": "Global Radiation (100 W/m²)",
            "precipitation":    "Precipitation (cm)",
        },
        "defaults": [6, 0.78, 1.017, 3.5, 1.2, 0.0],
        "humidity_high": (0.80, 0.90),
        "precip_high": 0.5,
    },
}

# ─────────────────────────────────────────────────────────────────────────────
#  DISPLAY HELPERS
# ─────────────────────────────────────────────────────────────────────────────
C = Fore.CYAN
G = Fore.GREEN
Y = Fore.YELLOW
R = Fore.RED
B = Fore.BLUE
W = Fore.WHITE
BD = Style.BRIGHT
RS = Style.RESET_ALL


def banner():
    print(f"\n{C}{BD}{'═' * 72}")
    print("       ⛅  WEATHER FORECASTING  ·  MULTI-DATABASE ML SUITE  ⛅")
    print(f"{'═' * 72}{RS}\n")


def section(title: str):
    print(f"\n{B}{BD}{'─' * 64}")
    print(f"  {title}")
    print(f"{'─' * 64}{RS}")


def ok(msg):   print(f"  {G}✅  {msg}{RS}")
def warn(msg): print(f"  {Y}⚠️   {msg}{RS}")
def err(msg):  print(f"  {R}❌  {msg}{RS}")


# ─────────────────────────────────────────────────────────────────────────────
#  DATA LOADERS
# ─────────────────────────────────────────────────────────────────────────────
def load_europe_multicity() -> pd.DataFrame:
    """Reshape the 18-city European CSV into a unified long DataFrame."""
    if not EUROPE_CSV_PATH.exists():
        err(f"Dataset not found:\n     {EUROPE_CSV_PATH}")
        sys.exit(1)

    raw = pd.read_csv(EUROPE_CSV_PATH)
    value_cols = [c for c in raw.columns if c not in ("DATE", "MONTH")]
    cities = sorted({
        "DE_BILT" if c.startswith("DE_BILT_") else c.split("_")[0]
        for c in value_cols
    })

    frames = []
    for city in cities:
        prefix = f"{city}_"
        row_df = pd.DataFrame({
            "city": city,
            "region": "Europe",
            "date": raw["DATE"].astype(str),
            "month": raw["MONTH"].astype(int),
        })
        for col in ["humidity", "pressure", "wind_speed", "global_radiation", "precipitation", "temp_mean"]:
            src = f"{prefix}{col}"
            row_df[col] = raw[src] if src in raw.columns else np.nan
        frames.append(row_df)

    df = pd.concat(frames, ignore_index=True)
    df = df.dropna(subset=[TARGET]).reset_index(drop=True)
    return df


def load_india_db(region: str | None = None, city: str | None = None) -> pd.DataFrame:
    """Load All-India weather observations from the local SQLite database."""
    if not INDIA_DB_PATH.exists():
        err(
            f"All-India SQLite database not found:\n     {INDIA_DB_PATH}\n"
            "     Run 'python build_india_db.py' first to create it."
        )
        sys.exit(1)

    query = """
        SELECT city, region, date, month,
               humidity, pressure, wind_speed, global_radiation, precipitation, temp_mean
        FROM weather_daily
        WHERE temp_mean IS NOT NULL
    """
    params: list[str] = []
    if region:
        query += " AND region = ?"
        params.append(region)
    if city:
        query += " AND city = ?"
        params.append(city)

    with sqlite3.connect(INDIA_DB_PATH) as conn:
        df = pd.read_sql_query(query, conn, params=params)
    return df


def choose_dataset() -> tuple[str, pd.DataFrame]:
    """Prompt user to choose between All-India SQLite DB and Europe Multi-City CSV."""
    section("🗄️  Select Weather Database")
    india_ready = INDIA_DB_PATH.exists()
    india_tag = f"{G}(Ready){RS}" if india_ready else f"{R}(Run build_india_db.py){RS}"

    print(f"  {BD}1.{RS}  🇮🇳  All-India SQLite DB (26 cities, ~104k rows)  {india_tag}")
    print(f"  {BD}2.{RS}  🇪🇺  Europe Multi-City CSV (18 cities, ~65k rows)  {G}(Ready){RS}")

    default_choice = "1" if india_ready else "2"
    choice = input(f"\n  {C}Select dataset [1/2, default {default_choice}]: {RS}").strip() or default_choice

    if choice == "1" and india_ready:
        return "india", load_india_db()
    if choice == "1" and not india_ready:
        warn("India DB not found yet; falling back to Europe Multi-City CSV.")
    return "europe", load_europe_multicity()


# ─────────────────────────────────────────────────────────────────────────────
#  SUMMARIES
# ─────────────────────────────────────────────────────────────────────────────
def data_summary(df: pd.DataFrame, profile_key: str):
    profile = DATASET_PROFILES[profile_key]
    section(f"📊 Dataset Overview — {profile['name']}")
    print(f"  {'Total Records':<32} {len(df):,}")
    print(f"  {'Cities Covered':<32} {df['city'].nunique()}")
    print(f"  {'Regions Covered':<32} {', '.join(sorted(df['region'].unique()))}")

    section("📈 Feature Statistics")
    stats = df[FEATURES + [TARGET]].describe().round(3)
    stats.index = [i.upper() for i in stats.index]
    print(stats.to_string())


def city_summary(df: pd.DataFrame):
    section("🏙️  City-Wise Average Temperature & Records")
    grouped = (
        df.groupby(["region", "city"])[TARGET]
        .agg(["count", "mean", "min", "max"])
        .round(2)
        .sort_values(["region", "mean"], ascending=[True, False])
    )
    print(f"  {BD}{'Region':<11} {'City':<20} {'Rows':>7} {'Mean':>8} {'Min':>8} {'Max':>8}{RS}")
    print("  " + "─" * 66)
    for (region, city), row in grouped.iterrows():
        color = _temp_color(row["mean"])
        print(
            f"  {region:<11} {city:<20} {int(row['count']):>7,} "
            f"{color}{row['mean']:>7.2f}°C{RS} {row['min']:>7.2f}°C {row['max']:>7.2f}°C"
        )


def monthly_averages(df: pd.DataFrame):
    section("📅 Monthly Average Temperature")
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
              "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    grouped = df.groupby("month")[TARGET].mean().round(2)
    for m, avg in grouped.items():
        bar = "█" * max(1, int((avg + 5) / 1.5))
        label = months[m - 1] if 1 <= m <= 12 else str(m)
        color = _temp_color(avg)
        print(f"  {label:>4}  {color}{bar:<32}  {avg:>6.2f} °C{RS}")


# ─────────────────────────────────────────────────────────────────────────────
#  MODEL TRAINING & EVALUATION
# ─────────────────────────────────────────────────────────────────────────────
def build_models() -> dict[str, Pipeline]:
    return {
        "Linear Regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("reg", LinearRegression()),
        ]),
        "Ridge Regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("reg", Ridge(alpha=1.0)),
        ]),
        "Random Forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("reg", RandomForestRegressor(
                n_estimators=120, max_depth=16, random_state=42, n_jobs=-1
            )),
        ]),
        "Gradient Boosting": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("reg", GradientBoostingRegressor(
                n_estimators=150, max_depth=5, random_state=42
            )),
        ]),
    }


def train_all(X_train, y_train) -> dict[str, Pipeline]:
    section(f"⚙️  Training Models on {len(X_train):,} Samples")
    trained = {}
    for name, pipe in build_models().items():
        pipe.fit(X_train, y_train)
        trained[name] = pipe
        ok(f"{name} trained")
    return trained


def evaluate_all(models: dict[str, Pipeline], X_test, y_test):
    section(f"🏆 Model Performance Comparison ({len(X_test):,} Test Samples)")
    results = {}

    for name, model in models.items():
        preds = model.predict(X_test)
        r2 = r2_score(y_test, preds)
        mae = mean_absolute_error(y_test, preds)
        rmse = mean_squared_error(y_test, preds) ** 0.5
        # Cap CV sample size for speed on very large datasets
        cv_x = X_test.iloc[:15000]
        cv_y = y_test.iloc[:15000]
        cv = cross_val_score(model, cv_x, cv_y, cv=3, scoring="r2").mean()
        results[name] = dict(r2=r2, mae=mae, rmse=rmse, cv=cv, model=model)

    best_name = max(results, key=lambda n: results[n]["r2"])

    print(f"{BD}  {'Model':<24} {'R²':>8} {'MAE':>8} {'RMSE':>8} {'CV R²':>8}{RS}")
    print("  " + "─" * 60)
    for name, m in results.items():
        star = " ★" if name == best_name else "  "
        color = G if name == best_name else W
        print(
            f"  {color}{BD}{name:<24}{RS}"
            f"{color}{m['r2']:>8.4f}{RS}"
            f"  {m['mae']:>6.4f}"
            f"  {m['rmse']:>6.4f}"
            f"  {m['cv']:>6.4f}"
            f"  {color}{star}{RS}"
        )

    best_model = results[best_name]["model"]
    print(f"\n  {G}{BD}Best Model → {best_name}  (R² = {results[best_name]['r2']:.4f}){RS}")
    return best_model, best_name, results


# ─────────────────────────────────────────────────────────────────────────────
#  FEATURE IMPORTANCE
# ─────────────────────────────────────────────────────────────────────────────
def show_feature_importance(model: Pipeline, model_name: str, profile_key: str):
    section(f"🔬 Feature Importance — {model_name}")
    labels = DATASET_PROFILES[profile_key]["labels"]
    reg = model.named_steps.get("reg", model)

    if hasattr(reg, "feature_importances_"):
        pairs = sorted(zip(FEATURES, reg.feature_importances_), key=lambda x: x[1], reverse=True)
        for feat, imp in pairs:
            bar = "█" * max(1, int(imp * 60))
            print(f"  {labels[feat]:<32}  {G}{bar:<40}{RS}  {imp:.4f}")
    elif hasattr(reg, "coef_"):
        pairs = sorted(zip(FEATURES, reg.coef_), key=lambda x: abs(x[1]), reverse=True)
        for feat, coef in pairs:
            sign = "+" if coef >= 0 else "-"
            bar = "█" * max(1, int(min(abs(coef), 8) * 5))
            color = G if coef >= 0 else R
            print(f"  {labels[feat]:<32}  {color}{sign}{bar:<40}{RS}  {coef:+.4f}")
    else:
        warn("This model type doesn't expose feature weights.")


# ─────────────────────────────────────────────────────────────────────────────
#  CLASSIFIERS & INPUT HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def _temp_color(temp: float) -> str:
    if   temp < 0:   return Fore.CYAN
    elif temp < 10:  return Fore.BLUE
    elif temp < 20:  return Fore.YELLOW
    elif temp < 30:  return Fore.GREEN
    else:            return Fore.RED


def classify_temp(temp: float) -> str:
    if   temp < 0:   return f"{Fore.CYAN}❄️   Freezing  (<0°C){RS}"
    elif temp < 10:  return f"{Fore.BLUE}🧥  Cold       (0-10°C){RS}"
    elif temp < 20:  return f"{Fore.YELLOW}🌤  Mild       (10-20°C){RS}"
    elif temp < 30:  return f"{Fore.GREEN}☀️   Warm       (20-30°C){RS}"
    else:            return f"{Fore.RED}🔥  Hot        (>30°C){RS}"


def classify_rain(precipitation: float, humidity: float, profile_key: str) -> str:
    profile = DATASET_PROFILES[profile_key]
    h_mod, h_high = profile["humidity_high"]
    p_high = profile["precip_high"]

    score = 0
    if precipitation > p_high: score += 2
    if humidity > h_mod:       score += 1
    if humidity > h_high:      score += 1

    if   score >= 3: return f"{Fore.BLUE}🌧️   High Rain Risk{RS}"
    elif score >= 1: return f"{Fore.YELLOW}🌦️   Moderate Rain Risk{RS}"
    else:            return f"{Fore.GREEN}🌤  Low Rain Risk{RS}"


def classify_wind(wind: float) -> str:
    if   wind < 1:   return f"{Fore.GREEN}🍃  Calm{RS}"
    elif wind < 5:   return f"{Fore.YELLOW}💨  Light Breeze{RS}"
    elif wind < 10:  return f"{Fore.YELLOW}🌬️   Moderate Wind{RS}"
    elif wind < 20:  return f"{Fore.RED}💨  Strong Wind{RS}"
    else:            return f"{Fore.RED}🌀  Very Strong Wind{RS}"


def ask_float(prompt: str, default: float) -> float:
    while True:
        try:
            raw = input(f"  {prompt} [{default}]: ").strip()
            return float(raw) if raw else default
        except ValueError:
            warn("Please enter a valid number.")


# ─────────────────────────────────────────────────────────────────────────────
#  PREDICTION ACTIONS
# ─────────────────────────────────────────────────────────────────────────────
def predict_single(model: Pipeline, profile_key: str):
    profile = DATASET_PROFILES[profile_key]
    section("🔮 Predict a Single Day")
    print(f"  {Y}Press Enter to use the default value shown in [ ]{RS}\n")

    prompts = [(profile["labels"][f], d) for f, d in zip(FEATURES, profile["defaults"])]
    values = [ask_float(label, default) for label, default in prompts]
    temp = model.predict([values])[0]

    _, hum, _, wind, _, precip = values
    print(f"\n  {BD}{'─' * 48}{RS}")
    print(f"  🌡️   Predicted Temperature  : {BD}{temp:+.2f} °C{RS}")
    print(f"  🏷️   Condition              : {classify_temp(temp)}")
    print(f"  ☔   Rain Risk              : {classify_rain(precip, hum, profile_key)}")
    print(f"  💨   Wind Condition         : {classify_wind(wind)}")
    print(f"  {BD}{'─' * 48}{RS}\n")


def predict_batch(model: Pipeline, profile_key: str):
    section("📋 Batch Prediction")
    print(f"  {Y}Enter 6 values: month, humidity, pressure, wind_speed, radiation, precipitation{RS}")
    print(f"  Example ({profile_key}) → {', '.join(str(x) for x in DATASET_PROFILES[profile_key]['defaults'])}")
    print(f"  Type {BD}'done'{RS} when finished.\n")

    rows = []
    i = 1
    while True:
        raw = input(f"  Row {i}: ").strip().lower()
        if raw in ("done", "exit", "q", ""):
            break
        try:
            vals = [float(v.strip()) for v in raw.split(",")]
            if len(vals) != len(FEATURES):
                raise ValueError
            rows.append(vals)
            i += 1
        except ValueError:
            warn(f"Enter exactly {len(FEATURES)} comma-separated numbers.")

    if not rows:
        warn("No data entered — returning to menu.")
        return

    preds = model.predict(rows)
    print(f"\n  {BD}{'#':<4} {'Mon':>3} {'Hum':>7} {'Pres':>8} {'Wind':>6} {'Rad':>6} {'Prec':>6}  "
          f"{'Temp(°C)':>10}  {'Condition':<22}  {'Rain Risk'}{RS}")
    print("  " + "─" * 102)

    for idx, (row, pred) in enumerate(zip(rows, preds), 1):
        mon, hum, pres, wind, rad, prec = row
        condition = classify_temp(pred)
        rain = classify_rain(prec, hum, profile_key)
        color = _temp_color(pred)
        print(
            f"  {idx:<4} {int(mon):>3} {hum:>7.2f} {pres:>8.2f} {wind:>6.1f} {rad:>6.2f} {prec:>6.2f}"
            f"  {color}{pred:>+9.2f}°C{RS}  {condition:<40}  {rain}"
        )


def compare_actual_vs_predicted(model: Pipeline, X_test, y_test, n: int = 15):
    section(f"🔍 Actual vs Predicted (first {n} test samples)")
    preds = model.predict(X_test.iloc[:n])
    actual = y_test.values[:n]
    errors = preds - actual

    print(f"  {BD}{'#':<5} {'Actual':>10} {'Predicted':>12} {'Error':>8}  Verdict{RS}")
    print("  " + "─" * 58)
    for i, (act, pred, err_) in enumerate(zip(actual, preds, errors), 1):
        ok_ = abs(err_) <= 2.5
        color = G if ok_ else R
        verdict = "✅" if ok_ else "⚠️ "
        print(
            f"  {i:<5} {act:>10.2f}°C  {color}{pred:>10.2f}°C{RS}"
            f"  {color}{err_:>+7.2f}{RS}  {verdict}"
        )


# ─────────────────────────────────────────────────────────────────────────────
#  SAVE / LOAD MODEL
# ─────────────────────────────────────────────────────────────────────────────
def save_model(model: Pipeline, model_name: str, profile_key: str):
    joblib.dump(
        {
            "model": model,
            "name": model_name,
            "profile_key": profile_key,
            "features": FEATURES,
            "target": TARGET,
        },
        MODEL_PATH,
    )
    ok(f"Model saved → {MODEL_PATH}")


def load_saved_model():
    if MODEL_PATH.exists():
        data = joblib.load(MODEL_PATH)
        ok(f"Loaded saved model: {data['name']} ({data.get('profile_key', 'unknown')})")
        return data["model"], data["name"], data.get("profile_key")
    return None, None, None


# ─────────────────────────────────────────────────────────────────────────────
#  TRAINING PIPELINE HELPER
# ─────────────────────────────────────────────────────────────────────────────
def run_pipeline_for_dataset(profile_key: str, df: pd.DataFrame):
    data_summary(df, profile_key)
    X = df[FEATURES]
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    models = train_all(X_train, y_train)
    best_model, best_name, _ = evaluate_all(models, X_test, y_test)
    show_feature_importance(best_model, best_name, profile_key)
    monthly_averages(df)
    compare_actual_vs_predicted(best_model, X_test, y_test)
    return models, best_model, best_name, X_test, y_test


# ─────────────────────────────────────────────────────────────────────────────
#  INTERACTIVE MENU
# ─────────────────────────────────────────────────────────────────────────────
def menu(models: dict, best_model: Pipeline, best_name: str,
         profile_key: str, df: pd.DataFrame, X_test, y_test):
    while True:
        section("📋 Main Menu")
        print(f"  Active Dataset → {C}{BD}{DATASET_PROFILES[profile_key]['name']}{RS}")
        print(f"  Current Model  → {G}{BD}{best_name}{RS}\n")
        print(f"  {BD} 1.{RS}  🔮  Predict single temperature")
        print(f"  {BD} 2.{RS}  📋  Batch prediction (multiple rows)")
        print(f"  {BD} 3.{RS}  🔬  Feature importance / coefficients")
        print(f"  {BD} 4.{RS}  📊  Dataset summary & statistics")
        print(f"  {BD} 5.{RS}  🏙️   City-wise temperature breakdown")
        print(f"  {BD} 6.{RS}  📅  Monthly average temperatures")
        print(f"  {BD} 7.{RS}  🔍  Actual vs Predicted comparison")
        print(f"  {BD} 8.{RS}  🔄  Switch active model")
        print(f"  {BD} 9.{RS}  🗄️   Switch dataset (All-India DB / Europe CSV)")
        print(f"  {BD}10.{RS}  💾  Save current model to disk")
        print(f"  {BD}11.{RS}  📂  Reload saved model from disk")
        print(f"  {BD} 0.{RS}  👋  Exit")

        choice = input(f"\n  {C}Choose (0–11): {RS}").strip()

        if   choice == "1": predict_single(best_model, profile_key)
        elif choice == "2": predict_batch(best_model, profile_key)
        elif choice == "3": show_feature_importance(best_model, best_name, profile_key)
        elif choice == "4": data_summary(df, profile_key)
        elif choice == "5": city_summary(df)
        elif choice == "6": monthly_averages(df)
        elif choice == "7": compare_actual_vs_predicted(best_model, X_test, y_test)
        elif choice == "8":
            names = list(models.keys())
            section("🔄 Switch Model")
            for i, n in enumerate(names, 1):
                mark = f"{G}★ " if n == best_name else "  "
                print(f"  {mark}{i}. {n}{RS}")
            sel = input("  Choose number: ").strip()
            try:
                idx = int(sel) - 1
                best_model = models[names[idx]]
                best_name = names[idx]
                ok(f"Switched to → {best_name}")
            except (ValueError, IndexError):
                warn("Invalid selection.")
        elif choice == "9":
            profile_key, df = choose_dataset()
            models, best_model, best_name, X_test, y_test = run_pipeline_for_dataset(
                profile_key, df
            )
        elif choice == "10": save_model(best_model, best_name, profile_key)
        elif choice == "11":
            m, n, saved_key = load_saved_model()
            if m:
                best_model, best_name = m, n
                if saved_key and saved_key != profile_key:
                    warn(f"Saved model was trained on '{saved_key}', current dataset is '{profile_key}'.")
            else:
                warn("No saved model found on disk.")
        elif choice == "0":
            print(f"\n  {C}{BD}👋 Goodbye! Clear skies ahead.{RS}\n")
            break
        else:
            warn("Invalid option — enter a number between 0 and 11.")


# ─────────────────────────────────────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main():
    banner()
    profile_key, df = choose_dataset()
    models, best_model, best_name, X_test, y_test = run_pipeline_for_dataset(profile_key, df)
    menu(models, best_model, best_name, profile_key, df, X_test, y_test)


if __name__ == "__main__":
    main()
