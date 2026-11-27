import pathlib
import pandas as pd

CSV_PATH = pathlib.Path(__file__).resolve().parent / "weather_prediction_dataset.csv"
df = pd.read_csv(CSV_PATH)

for col in df.columns:
    print(col)
