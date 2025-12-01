import json
import os
import sys
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

DATA_PATH = os.path.join(os.path.dirname(__file__), "../aidata/data_gachon_enriched.csv")
FALLBACK_DATA_PATH = os.path.join(os.path.dirname(__file__), "../aidata/data_gachon.csv")
EMBEDDINGS_PATH = os.path.join(os.path.dirname(__file__), "../aidata/restaurant_embeddings.npy")
WEIGHTS_PATH = os.path.join(os.path.dirname(__file__), "../aidata/model_weights.json")


def find_column(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    for col in candidates:
        if col in df.columns:
            return col
    return None


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    mapping = {
        "name": ["name", "음식점이름", "식당이름", "상호명"],
        "address": ["address", "주소"],
        "price": ["price", "가격대", "price_level"],
        "url": ["url", "URL", "link"],
        "text_blob": ["text_blob"],
        "category": ["category", "카테고리", "분류"],
    }

    renamed = {}
    for target, candidates in mapping.items():
        col = find_column(df, candidates)
        if col:
            renamed[col] = target
    df = df.rename(columns=renamed)

    for col in ["name", "address", "price", "url", "text_blob", "category"]:
        if col not in df:
            df[col] = ""
    return df


def load_dataframe() -> pd.DataFrame:
    if os.path.exists(DATA_PATH):
        return pd.read_csv(DATA_PATH)
    if os.path.exists(FALLBACK_DATA_PATH):
        return pd.read_csv(FALLBACK_DATA_PATH)
    raise FileNotFoundError("No dataset found")


def load_embeddings(expected_rows: int) -> Optional[np.ndarray]:
    if not os.path.exists(EMBEDDINGS_PATH):
        return None
    emb = np.load(EMBEDDINGS_PATH)
    if len(emb) > expected_rows:
        emb = emb[:expected_rows]
    elif len(emb) < expected_rows:
        # pad with zeros to align sizes
        padding = np.zeros((expected_rows - len(emb), emb.shape[1]), dtype=emb.dtype)
        emb = np.vstack([emb, padding])
    return emb


def load_weights() -> Dict[str, int]:
    if not os.path.exists(WEIGHTS_PATH):
        return {}
    try:
        with open(WEIGHTS_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            return {str(k): int(v) for k, v in data.items()}
    except Exception:  # noqa: BLE001
        return {}
    return {}


def save_weights(weights: Dict[str, int]) -> None:
    os.makedirs(os.path.dirname(WEIGHTS_PATH), exist_ok=True)
    with open(WEIGHTS_PATH, "w", encoding="utf-8") as f:
        json.dump(weights, f, ensure_ascii=False, indent=2)


def tokenize(text: str) -> List[str]:
    return [tok for tok in text.lower().replace("/", " ").replace("-", " ").split() if tok]


def build_query_vector(df: pd.DataFrame, embeddings: np.ndarray, query: str) -> np.ndarray:
    tokens = set(tokenize(query))
    if not tokens:
        return embeddings.mean(axis=0)

    weights = []
    vecs = []
    for row, emb in zip(df.itertuples(index=False), embeddings):
        text = f"{row.name} {row.category} {row.text_blob}".lower()
        score = sum(1 for tok in tokens if tok in text)
        if score > 0:
            weights.append(score)
            vecs.append(emb)
    if not vecs:
        return embeddings.mean(axis=0)
    weights_arr = np.array(weights, dtype=np.float32)
    stack = np.vstack(vecs)
    weighted = (stack * weights_arr[:, None]).sum(axis=0)
    norm = np.linalg.norm(weighted)
    if norm == 0:
        return embeddings.mean(axis=0)
    return weighted / norm


def cosine_similarity(vecs: np.ndarray, query_vec: np.ndarray) -> np.ndarray:
    denom = np.linalg.norm(vecs, axis=1) * np.linalg.norm(query_vec)
    denom = np.where(denom == 0, 1e-8, denom)
    return (vecs @ query_vec) / denom


def apply_rules(df: pd.DataFrame, scores: np.ndarray, payload: Dict, weights: Dict[str, int]) -> np.ndarray:
    adjusted = scores.copy()
    category = payload.get("category") or ""
    budget = payload.get("budget_level")

    for idx, row in enumerate(df.itertuples(index=False)):
        if category and str(category).lower() in str(row.category).lower():
            adjusted[idx] += 0.05
        elif category and str(category).lower() in str(row.text_blob).lower():
            adjusted[idx] += 0.02

        if budget is not None and row.price:
            try:
                price_val = float(str(row.price).strip().replace(",", "").replace("원", ""))
                if budget and price_val <= float(budget) * 10000:
                    adjusted[idx] += 0.03
            except ValueError:
                pass

        if str(row.name) in weights:
            adjusted[idx] += min(0.1, 0.02 * weights[str(row.name)])
    return adjusted


def predict(payload: Dict) -> Dict:
    df = normalize_columns(load_dataframe())
    embeddings = load_embeddings(len(df))
    if embeddings is None:
        return {"status": "error", "message": "embeddings not found"}

    query = payload.get("query", "")
    query_vec = build_query_vector(df, embeddings, query)
    sims = cosine_similarity(embeddings, query_vec)
    weights = load_weights()
    scores = apply_rules(df, sims, payload, weights)
    top_indices = scores.argsort()[::-1][:5]

    results = []
    for idx in top_indices:
        row = df.iloc[idx]
        results.append(
            {
                "name": str(row["name"]),
                "address": str(row["address"]),
                "url": str(row["url"]),
                "category": str(row.get("category", "")),
                "score": float(scores[idx]),
            }
        )

    return {"status": "ok", "results": results}


def train(payload: Dict) -> Dict:
    restaurant_id = payload.get("restaurant_id") or payload.get("name")
    if not restaurant_id:
        return {"status": "error", "message": "restaurant_id missing"}

    weights = load_weights()
    weights[str(restaurant_id)] = weights.get(str(restaurant_id), 0) + 1
    save_weights(weights)
    return {"status": "ok", "weights": {restaurant_id: weights[str(restaurant_id)]}}


def main() -> None:
    if len(sys.argv) < 3:
        print(json.dumps({"status": "error", "message": "usage: ai_model.py [predict|train] <payload_json>"}, ensure_ascii=False))
        return

    mode = sys.argv[1]
    try:
        payload = json.loads(sys.argv[2])
    except json.JSONDecodeError:
        print(json.dumps({"status": "error", "message": "invalid json"}, ensure_ascii=False))
        return

    if mode == "predict":
        result = predict(payload)
    elif mode == "train":
        result = train(payload)
    else:
        result = {"status": "error", "message": "unknown mode"}

    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
