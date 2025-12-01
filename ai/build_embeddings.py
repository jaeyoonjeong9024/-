"""식당 텍스트를 임베딩하여 NPY로 저장하는 스크립트."""
from __future__ import annotations

import os
from typing import Dict, List

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "aidata")
INPUT_FILE = os.path.join(DATA_DIR, "data_gachon_enriched.csv")
FALLBACK_FILE = os.path.join(DATA_DIR, "data_gachon.csv")
OUTPUT_FILE = os.path.join(DATA_DIR, "restaurant_embeddings.npy")

# 한국어를 포함한 다국어 지원 모델 지정
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


RENAME_RULES: Dict[str, List[str]] = {
    "name": ["name", "음식점이름", "식당이름", "상호명"],
    "address": ["address", "주소"],
    "price": ["price", "가격대", "price_level"],
    "url": ["url", "URL", "link"],
    "text_blob": ["text_blob"],
}


def load_dataset() -> pd.DataFrame:
    """enriched 데이터가 있으면 사용하고, 없으면 원본 CSV를 로드한다."""
    target = INPUT_FILE if os.path.exists(INPUT_FILE) else FALLBACK_FILE
    if not os.path.exists(target):
        raise FileNotFoundError("입력 데이터가 없습니다. data_gachon.csv를 준비해주세요.")
    df = pd.read_csv(target)

    rename_map: Dict[str, str] = {}
    for standard, candidates in RENAME_RULES.items():
        for c in candidates:
            if c in df.columns:
                rename_map[c] = standard
                break
    df = df.rename(columns=rename_map)

    # 존재하지 않는 컬럼을 기본값으로 채워 넣는다.
    for col in ["name", "address", "price", "url", "text_blob"]:
        if col not in df.columns:
            df[col] = "" if col != "price" else np.nan
    return df


def build_docs(df: pd.DataFrame) -> List[str]:
    """name, address, text_blob을 이어붙여 문서 리스트를 만든다."""
    docs = []
    for _, row in df.iterrows():
        name = str(row.get("name", ""))
        address = str(row.get("address", ""))
        text = str(row.get("text_blob", ""))
        doc = f"{name} {address} {text}".strip()
        docs.append(doc)
    return docs


def main() -> None:
    df = load_dataset()
    docs = build_docs(df)

    print(f"임베딩 계산 시작 (샘플 {len(docs)}개)...")
    model = SentenceTransformer(MODEL_NAME)
    embeddings = model.encode(
        docs,
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype(np.float32)

    os.makedirs(DATA_DIR, exist_ok=True)
    np.save(OUTPUT_FILE, embeddings)
    print(f"임베딩 저장 완료: {OUTPUT_FILE}, shape={embeddings.shape}")


if __name__ == "__main__":
    main()
