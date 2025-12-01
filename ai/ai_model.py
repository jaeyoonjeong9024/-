"""로컬 임베딩 기반 추천 엔진.

predict / train 두 모드로 실행되며, Node.js에서 child_process로 호출된다.
"""
from __future__ import annotations

import json
import os
import sys
from typing import Dict, List

import numpy as np
import pandas as pd
from numpy.linalg import norm
from sentence_transformers import SentenceTransformer

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "aidata")
ENRICHED_FILE = os.path.join(DATA_DIR, "data_gachon_enriched.csv")
RAW_FILE = os.path.join(DATA_DIR, "data_gachon.csv")
EMBED_FILE = os.path.join(DATA_DIR, "restaurant_embeddings.npy")
WEIGHT_FILE = os.path.join(DATA_DIR, "model_weights.json")

MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

RENAME_RULES = {
    "name": ["name", "음식점이름", "식당이름", "상호명"],
    "address": ["address", "주소"],
    "price": ["price", "가격대", "price_level"],
    "url": ["url", "URL", "link"],
    "text_blob": ["text_blob"],
}

WEIGHTS = {
    "sim": 0.7,
    "feedback": 0.2,
    "budget": 0.1,
}


def load_dataset() -> pd.DataFrame:
    target = ENRICHED_FILE if os.path.exists(ENRICHED_FILE) else RAW_FILE
    if not os.path.exists(target):
        raise FileNotFoundError("데이터셋이 존재하지 않습니다. 먼저 CSV를 준비하세요.")
    df = pd.read_csv(target)

    rename_map: Dict[str, str] = {}
    for standard, candidates in RENAME_RULES.items():
        for c in candidates:
            if c in df.columns:
                rename_map[c] = standard
                break
    df = df.rename(columns=rename_map)

    for col in ["name", "address", "price", "url", "text_blob"]:
        if col not in df.columns:
            df[col] = "" if col != "price" else np.nan
    return df


def load_embeddings() -> np.ndarray:
    if not os.path.exists(EMBED_FILE):
        raise FileNotFoundError("embeddings not found")
    arr = np.load(EMBED_FILE)
    return arr


def load_weights() -> Dict[str, int]:
    if not os.path.exists(WEIGHT_FILE):
        return {}
    try:
        with open(WEIGHT_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:  # pylint: disable=broad-except
        return {}


def save_weights(weights: Dict[str, int]) -> None:
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(WEIGHT_FILE, "w", encoding="utf-8") as f:
        json.dump(weights, f, ensure_ascii=False, indent=2)


def cosine_similarity_vec(query_vec: np.ndarray, doc_vecs: np.ndarray) -> np.ndarray:
    """단일 쿼리 벡터와 여러 문서 벡터 간 코사인 유사도를 계산한다."""
    dot = doc_vecs @ query_vec
    denom = norm(doc_vecs, axis=1) * norm(query_vec)
    denom = np.where(denom == 0, 1e-10, denom)
    return dot / denom


def normalize_feedback(weights: Dict[str, int], names: List[str]) -> np.ndarray:
    values = np.array([weights.get(n, 0) for n in names], dtype=float)
    if values.max() <= 0:
        return np.zeros_like(values)
    return values / values.max()


def budget_score(prices: pd.Series, user_budget: float | None) -> np.ndarray:
    if user_budget is None or prices.isna().all():
        return np.zeros(len(prices))
    price_array = prices.fillna(user_budget).astype(float)
    gap = np.abs(price_array - user_budget)
    max_gap = gap.max() if gap.max() > 0 else 1
    score = 1 - (gap / max_gap)
    return score.to_numpy()


def predict(payload: Dict) -> Dict:
    query = payload.get("query", "")
    if not query:
        return {"status": "error", "message": "query가 필요합니다."}

    category = payload.get("category")
    budget_level = payload.get("budget_level")

    query_text = query
    if category:
        query_text += f" 카테고리:{category}"
    if budget_level is not None:
        query_text += f" 예산레벨:{budget_level}"

    df = load_dataset()
    try:
        embeddings = load_embeddings()
    except FileNotFoundError:
        return {"status": "error", "message": "embeddings not found"}

    model = SentenceTransformer(MODEL_NAME)
    query_vec = model.encode(
        [query_text],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )[0]

    sim_vec = cosine_similarity_vec(query_vec, embeddings)
    weights = load_weights()
    feedback_vec = normalize_feedback(weights, df["name"].astype(str).tolist())
    budget_vec = budget_score(df["price"], float(budget_level) if budget_level is not None else None)

    final_score = (
        WEIGHTS["sim"] * sim_vec
        + WEIGHTS["feedback"] * feedback_vec
        + WEIGHTS["budget"] * budget_vec
    )

    top_indices = np.argsort(final_score)[::-1][:5]
    recommendations = []
    for idx in top_indices:
        row = df.iloc[idx]
        recommendations.append(
            {
                "id": str(row.get("name", idx)),
                "name": str(row.get("name", "")),
                "address": str(row.get("address", "")),
                "price_level": row.get("price", None),
                "url": str(row.get("url", "")),
                "reason": "사용자 입력과 의미적으로 유사한 식당입니다. 예산과 카테고리도 고려했습니다.",
                "score": float(final_score[idx]),
            }
        )

    return {
        "status": "ok",
        "recommendations": recommendations,
        "meta": {
            "model": "sentence-embedding + feedback hybrid",
            "num_candidates": len(recommendations),
        },
    }


def train(payload: Dict) -> Dict:
    restaurant_id = payload.get("restaurant_id")
    if not restaurant_id:
        return {"status": "error", "message": "restaurant_id 필요"}

    weights = load_weights()
    weights[restaurant_id] = weights.get(restaurant_id, 0) + 1
    save_weights(weights)

    return {
        "status": "ok",
        "message": "feedback applied",
        "restaurant_id": restaurant_id,
        "new_weight": weights[restaurant_id],
    }


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except Exception:
        pass

    if len(sys.argv) < 3:
        print(json.dumps({"status": "error", "message": "mode와 payload를 전달하세요."}, ensure_ascii=False))
        return

    mode = sys.argv[1]
    try:
        payload = json.loads(sys.argv[2])
    except Exception:
        print(json.dumps({"status": "error", "message": "payload JSON 파싱 실패"}, ensure_ascii=False))
        return

    if mode == "predict":
        result = predict(payload)
    elif mode == "train":
        result = train(payload)
    else:
        result = {"status": "error", "message": "mode는 predict/train 중 하나여야 합니다."}

    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
