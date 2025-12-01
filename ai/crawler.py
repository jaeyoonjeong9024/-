"""간단한 정적 HTML 크롤러.

`aidata/data_gachon.csv`에 포함된 URL을 requests로 읽어와서
타이틀, 메타 설명, 헤더, 본문 일부를 모아 `text_blob` 컬럼으로 확장한다.
"""
from __future__ import annotations

import os
import random
import time
from typing import List

import pandas as pd
import requests
from bs4 import BeautifulSoup


DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "aidata")
INPUT_FILE = os.path.join(DATA_DIR, "data_gachon.csv")
OUTPUT_FILE = os.path.join(DATA_DIR, "data_gachon_enriched.csv")


HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0 Safari/537.36"
    )
}


def find_url_column(df: pd.DataFrame) -> str:
    """URL 컬럼명을 찾아 반환한다. 없으면 ValueError를 발생시킨다."""
    candidates = ["url", "URL", "link"]
    for col in candidates:
        if col in df.columns:
            return col
    raise ValueError("URL 컬럼(url, URL, link)이 존재하지 않습니다.")


def extract_texts(html: str) -> str:
    """HTML에서 타이틀/메타/헤더/본문을 모아 하나의 문자열로 반환한다."""
    soup = BeautifulSoup(html, "html.parser")
    texts: List[str] = []

    # <title>
    if soup.title and soup.title.string:
        texts.append(soup.title.string.strip())

    # <meta> 설명
    desc = soup.find("meta", attrs={"name": "description"})
    if desc and desc.get("content"):
        texts.append(desc["content"].strip())

    og_desc = soup.find("meta", attrs={"property": "og:description"})
    if og_desc and og_desc.get("content"):
        texts.append(og_desc["content"].strip())

    # 헤더
    for header in soup.find_all(["h1", "h2"], limit=6):
        text = header.get_text(strip=True)
        if text:
            texts.append(text)

    # 본문 일부 (p 태그)
    for p in soup.find_all("p", limit=10):
        text = p.get_text(" ", strip=True)
        if text:
            texts.append(text)

    # 중복 제거 및 공백 정리
    cleaned = []
    seen = set()
    for t in texts:
        t_norm = " ".join(t.split())
        if t_norm and t_norm not in seen:
            cleaned.append(t_norm)
            seen.add(t_norm)
    return "\n".join(cleaned)


def crawl_urls(df: pd.DataFrame, url_column: str) -> pd.Series:
    """주어진 DataFrame의 URL을 순회하며 text_blob 시리즈를 반환한다."""
    blobs = []
    for idx, url in enumerate(df[url_column].fillna("")):
        if not url:
            blobs.append("")
            continue

        try:
            resp = requests.get(url, headers=HEADERS, timeout=5)
            if resp.status_code != 200:
                print(f"[WARN] {idx} {url} - status {resp.status_code}")
                blobs.append("")
            else:
                blobs.append(extract_texts(resp.text))
        except Exception as exc:  # pylint: disable=broad-except
            print(f"[WARN] {idx} {url} - 실패: {exc}")
            blobs.append("")

        time.sleep(random.uniform(0.5, 1.5))
    return pd.Series(blobs, name="text_blob")


def main() -> None:
    if not os.path.exists(INPUT_FILE):
        raise FileNotFoundError(f"입력 CSV가 없습니다: {INPUT_FILE}")

    df = pd.read_csv(INPUT_FILE)
    try:
        url_column = find_url_column(df)
    except ValueError as exc:
        print(exc)
        return

    text_series = crawl_urls(df, url_column)
    df_with_text = df.copy()
    df_with_text["text_blob"] = text_series
    df_with_text.to_csv(OUTPUT_FILE, index=False, encoding="utf-8")
    print(f"저장 완료: {OUTPUT_FILE} ({len(df_with_text)} rows)")


if __name__ == "__main__":
    main()
