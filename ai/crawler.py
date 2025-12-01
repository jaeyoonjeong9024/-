import os
import time
import random
import json
from typing import List, Optional

import pandas as pd
import requests
from bs4 import BeautifulSoup


USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
INPUT_PATH = os.path.join(os.path.dirname(__file__), "../aidata/data_gachon.csv")
OUTPUT_PATH = os.path.join(os.path.dirname(__file__), "../aidata/data_gachon_enriched.csv")


def find_column(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    for col in candidates:
        if col in df.columns:
            return col
    return None


def fetch_text(url: str) -> str:
    headers = {"User-Agent": USER_AGENT}
    try:
        response = requests.get(url, headers=headers, timeout=5)
        response.raise_for_status()
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] failed to fetch {url}: {exc}", flush=True)
        return ""

    soup = BeautifulSoup(response.text, "html.parser")
    texts: List[str] = []

    title = soup.title.string.strip() if soup.title and soup.title.string else ""
    if title:
        texts.append(title)

    meta_desc = soup.find("meta", attrs={"name": "description"})
    if meta_desc and meta_desc.get("content"):
        texts.append(meta_desc["content"].strip())

    og_desc = soup.find("meta", attrs={"property": "og:description"})
    if og_desc and og_desc.get("content"):
        texts.append(og_desc["content"].strip())

    for header in soup.find_all(["h1", "h2"], limit=6):
        text = header.get_text(separator=" ", strip=True)
        if text:
            texts.append(text)

    for para in soup.find_all("p", limit=10):
        text = para.get_text(separator=" ", strip=True)
        if text:
            texts.append(text)

    cleaned: List[str] = []
    seen = set()
    for chunk in texts:
        normalized = " ".join(chunk.split())
        if normalized and normalized not in seen:
            cleaned.append(normalized)
            seen.add(normalized)

    return " ".join(cleaned)


def main() -> None:
    if not os.path.exists(INPUT_PATH):
        print(f"[error] input file not found: {INPUT_PATH}")
        return

    df = pd.read_csv(INPUT_PATH)
    url_col = find_column(df, ["url", "URL", "link"])
    if not url_col:
        print("[error] URL column not found (expected one of: url, URL, link)")
        return

    blobs: List[str] = []
    for _, row in df.iterrows():
        url = str(row[url_col]).strip()
        if not url or url.lower() == "nan":
            blobs.append("")
            continue
        text_blob = fetch_text(url)
        blobs.append(text_blob)
        time.sleep(random.uniform(0.5, 1.5))

    df["text_blob"] = blobs
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8")
    print(json.dumps({"status": "ok", "rows": len(df)}), ensure_ascii=False)


if __name__ == "__main__":
    main()
