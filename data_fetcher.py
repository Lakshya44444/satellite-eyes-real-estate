import os
import time
import json
import requests
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv

load_dotenv()

MONTHLY_LIMIT = 50000
SAFETY_BUFFER = 2000
MAX_ALLOWED_REQUESTS = MONTHLY_LIMIT - SAFETY_BUFFER

USAGE_FILE = "mapbox_usage_log.json"
IMAGE_DIR = "images_mapbox_zoom18"
ZOOM = 18

MAPBOX_TOKEN = os.getenv("MAPBOX_TOKEN")
STYLE_ID = "mapbox/satellite-v9"
WIDTH = 600
HEIGHT = 600

if not MAPBOX_TOKEN:
    raise ValueError("MAPBOX_TOKEN not found in .env file")


def get_current_usage():
    if os.path.exists(USAGE_FILE):
        with open(USAGE_FILE, "r") as f:
            return json.load(f).get("count", 0)
    return 0


def update_usage(count):
    with open(USAGE_FILE, "w") as f:
        json.dump({"count": count}, f)


def build_mapbox_url(lat, lon):
    base_url = "https://api.mapbox.com/styles/v1"
    return f"{base_url}/{STYLE_ID}/static/{lon},{lat},{ZOOM}/{WIDTH}x{HEIGHT}?access_token={MAPBOX_TOKEN}"


def fetch_image(lat, lon, property_id):
    image_path = os.path.join(IMAGE_DIR, f"{property_id}.jpg")

    if os.path.exists(image_path):
        return "skipped"

    url = build_mapbox_url(lat, lon)

    try:
        response = requests.get(url, timeout=10)

        if response.status_code in [403, 429]:
            print(f"API Error: {response.status_code}. Check quota or token.")
            return "stop"

        response.raise_for_status()

        with open(image_path, "wb") as f:
            f.write(response.content)

        return "downloaded"

    except Exception as e:
        print(f"Error downloading {property_id}: {e}")
        return "error"


def fetch_all_images(data_path):
    if not os.path.exists(IMAGE_DIR):
        os.makedirs(IMAGE_DIR)
        print(f"Created directory: {IMAGE_DIR}")

    print(f"Loading data from: {data_path}")
    try:
        if data_path.endswith('.xlsx'):
            df = pd.read_excel(data_path)
        else:
            df = pd.read_csv(data_path)
    except FileNotFoundError:
        print(f"Error: File not found at {data_path}")
        return

    df['id'] = df['id'].astype(str).replace(r'\.0$', '', regex=True)

    total_api_calls = get_current_usage()
    print(f"Current usage: {total_api_calls} requests")

    if total_api_calls >= MAX_ALLOWED_REQUESTS:
        print("Monthly limit reached. Reset mapbox_usage_log.json for new month.")
        return

    print(f"Processing {len(df)} locations...")

    lon_col = 'long' if 'long' in df.columns else 'lon'
    if 'longitude' in df.columns:
        lon_col = 'longitude'

    for index, row in tqdm(df.iterrows(), total=len(df)):
        if total_api_calls >= MAX_ALLOWED_REQUESTS:
            print("Limit reached. Stopping.")
            break

        status = fetch_image(
            lat=row['lat'],
            lon=row[lon_col],
            property_id=row['id']
        )

        if status == "stop":
            break
        elif status == "downloaded":
            total_api_calls += 1
            if total_api_calls % 10 == 0:
                update_usage(total_api_calls)
            time.sleep(0.05)

    update_usage(total_api_calls)
    print(f"Completed. Images saved to {IMAGE_DIR}")


if __name__ == "__main__":
    import sys

    data_path = sys.argv[1] if len(sys.argv) > 1 else "train.csv"
    fetch_all_images(data_path)