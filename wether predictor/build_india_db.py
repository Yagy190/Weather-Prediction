"""
Build a local SQLite weather database covering 26 major cities across all regions of India.
Data source: NASA POWER Daily Point API (2015-2025, daily).
"""

import concurrent.futures
import pathlib
import sqlite3
import sys
import time

import requests

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE_DIR = pathlib.Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "india_weather.db"

START_DATE = "20150101"
END_DATE = "20251231"
NASA_POWER_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"

# 26 major Indian cities across all regions
INDIA_CITIES = [
    # North
    ("New Delhi",          "North",     28.6139, 77.2090),
    ("Chandigarh",         "North",     30.7333, 76.7794),
    ("Jaipur",             "North",     26.9124, 75.7873),
    ("Lucknow",            "North",     26.8467, 80.9462),
    ("Srinagar",           "North",     34.0837, 74.7973),
    ("Shimla",             "North",     31.1048, 77.1734),
    ("Dehradun",           "North",     30.3165, 78.0322),
    # West
    ("Mumbai",             "West",      19.0760, 72.8777),
    ("Ahmedabad",          "West",      23.0225, 72.5714),
    ("Pune",               "West",      18.5204, 73.8567),
    ("Surat",              "West",      21.1702, 72.8311),
    ("Nagpur",             "West",      21.1458, 79.0882),
    # South
    ("Bengaluru",          "South",     12.9716, 77.5946),
    ("Chennai",            "South",     13.0827, 80.2707),
    ("Hyderabad",          "South",     17.3850, 78.4867),
    ("Kochi",              "South",      9.9312, 76.2673),
    ("Thiruvananthapuram", "South",      8.5241, 76.9366),
    ("Visakhapatnam",      "South",     17.6868, 83.2185),
    # East
    ("Kolkata",            "East",      22.5726, 88.3639),
    ("Patna",              "East",      25.5941, 85.1376),
    ("Bhubaneswar",        "East",      20.2961, 85.8245),
    ("Ranchi",             "East",      23.3441, 85.3096),
    # Northeast
    ("Guwahati",           "Northeast", 26.1445, 91.7362),
    ("Shillong",           "Northeast", 25.5788, 91.8933),
    # Central
    ("Bhopal",             "Central",   23.2599, 77.4126),
    ("Indore",             "Central",   22.7196, 75.8577),
]


def _clean(val: float | None, scale: float = 1.0) -> float | None:
    if val is None or val <= -900:
        return None
    return round(val * scale, 4)


def init_db(conn: sqlite3.Connection) -> None:
    conn.execute("DROP TABLE IF EXISTS weather_daily;")
    conn.execute(
        """
        CREATE TABLE weather_daily (
            id               INTEGER PRIMARY KEY AUTOINCREMENT,
            city             TEXT NOT NULL,
            region           TEXT NOT NULL,
            latitude         REAL NOT NULL,
            longitude        REAL NOT NULL,
            date             TEXT NOT NULL,
            month            INTEGER NOT NULL,
            humidity         REAL,
            pressure         REAL,
            wind_speed       REAL,
            global_radiation REAL,
            precipitation    REAL,
            temp_mean        REAL
        );
        """
    )
    conn.execute("CREATE INDEX idx_weather_city ON weather_daily (city);")
    conn.execute("CREATE INDEX idx_weather_region ON weather_daily (region);")
    conn.execute("CREATE INDEX idx_weather_month ON weather_daily (month);")
    conn.commit()


def fetch_city_weather(entry: tuple[str, str, float, float], retries: int = 3):
    city, region, lat, lon = entry
    params = {
        "parameters": "T2M,RH2M,PS,WS10M,ALLSKY_SFC_SW_DWN,PRECTOTCORR",
        "community": "AG",
        "longitude": lon,
        "latitude": lat,
        "start": START_DATE,
        "end": END_DATE,
        "format": "JSON",
    }
    for attempt in range(1, retries + 1):
        resp = requests.get(NASA_POWER_URL, params=params, timeout=45)
        if resp.status_code == 200:
            p = resp.json()["properties"]["parameter"]
            rows = []
            for dt_str, temp in p["T2M"].items():
                formatted_date = f"{dt_str[:4]}-{dt_str[4:6]}-{dt_str[6:]}"
                month = int(dt_str[4:6])
                rows.append((
                    city,
                    region,
                    lat,
                    lon,
                    formatted_date,
                    month,
                    _clean(p["RH2M"].get(dt_str)),
                    _clean(p["PS"].get(dt_str), scale=10.0),  # kPa -> hPa
                    _clean(p["WS10M"].get(dt_str)),
                    _clean(p["ALLSKY_SFC_SW_DWN"].get(dt_str)),
                    _clean(p["PRECTOTCORR"].get(dt_str)),
                    _clean(temp),
                ))
            return city, region, rows
        if attempt < retries:
            time.sleep(3 * attempt)
            continue
        resp.raise_for_status()
    raise RuntimeError(f"Failed to fetch data for {city}")


def build_database() -> None:
    print(f"Building All-India SQLite Weather Database -> {DB_PATH}")
    print(f"Source: NASA POWER | Range: {START_DATE}-{END_DATE} | Cities: {len(INDIA_CITIES)}\n")

    conn = sqlite3.connect(DB_PATH)
    init_db(conn)

    total_rows = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        futures = [executor.submit(fetch_city_weather, entry) for entry in INDIA_CITIES]
        for idx, fut in enumerate(concurrent.futures.as_completed(futures), 1):
            city, region, rows = fut.result()
            conn.executemany(
                """
                INSERT INTO weather_daily (
                    city, region, latitude, longitude, date, month,
                    humidity, pressure, wind_speed, global_radiation, precipitation, temp_mean
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            conn.commit()
            total_rows += len(rows)
            print(f"  [{idx:02d}/{len(INDIA_CITIES)}] {city:<18} ({region:<9}) -> {len(rows):,} rows")

    conn.close()
    size_mb = DB_PATH.stat().st_size / (1024 * 1024)
    print(f"\nDone! Inserted {total_rows:,} rows into {DB_PATH.name} ({size_mb:.2f} MB).")


if __name__ == "__main__":
    build_database()
