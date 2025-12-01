import os
from typing import List, Optional

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

DATA_PATH = os.path.join(os.path.dirname(__file__), "../aidata/data_gachon_enriched.csv")
FALLBACK_DATA_PATH = os.path.join(os.path.dirname(__file__), "../aidata/data_gachon.csv")
OUTPUT_PATH = os.path.join(os.path.dirname(__file__), "../aidata/restaurant_embeddings.npy")
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def find_column(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    for col in candidates:
        if col in df.columns:
            return col
    return None


def load_dataframe() -> pd.DataFrame:
    if os.path.exists(DATA_PATH):
        return pd.read_csv(DATA_PATH)
    if os.path.exists(FALLBACK_DATA_PATH):
        return pd.read_csv(FALLBACK_DATA_PATH)
    raise FileNotFoundError("No data file found for embedding generation")


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    mapping = {
        "name": ["name", "음식점이름", "식당이름", "상호명"],
        "address": ["address", "주소"],
        "price": ["price", "가격대", "price_level"],
        "url": ["url", "URL", "link"],
        "text_blob": ["text_blob"],
    }

    renamed = {}
    for target, candidates in mapping.items():
        col = find_column(df, candidates)
        if col:
            renamed[col] = target
    df = df.rename(columns=renamed)

    for key in ["name", "address", "price", "url", "text_blob"]:
        if key not in df:
            df[key] = ""
    return df


def main() -> None:
    df = load_dataframe()
    df = normalize_columns(df)
    docs = [f"{row.name} {row.address} {row.text_blob}" for row in df.itertuples(index=False)]

    model = SentenceTransformer(MODEL_NAME)
    embeddings = model.encode(
        docs,
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype(np.float32)

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    np.save(OUTPUT_PATH, embeddings)
    print({"status": "ok", "embeddings_shape": embeddings.shape})


if __name__ == "__main__":
    main()
