# 캠퍼스 식당 임베딩 추천 시스템

정적 HTML 크롤링 → 텍스트 정제 → 임베딩 생성 → Node.js API를 통한 추천/피드백까지 이어지는 파이프라인입니다. 아래 순서대로 실행하면 동작을 재현할 수 있습니다.

## 필수 요건
- Python 3.9+ (패키지: `pandas`, `numpy`, `requests`, `beautifulsoup4`, `sentence-transformers`, `torch`)
- Node.js 18+
- `aidata/data_gachon.csv`가 미리 준비되어 있어야 합니다.

### Python 의존성 설치 예시 (권장: 가상환경)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install pandas numpy requests beautifulsoup4 sentence-transformers torch
```

### Node.js 의존성 설치
네트워크 정책에 따라 `npm install`이 차단될 수 있습니다. 가능하다면 아래를 실행하세요.
```bash
cd web
npm install
```

## 빠른 실행 요약 (레포지토리 루트 기준)
1. **필수 파일 확인**
   - `aidata/data_gachon.csv`가 존재하고, `url`/`URL`/`link` 컬럼 중 하나가 있어야 합니다.
   - (선택) 첫 실행 후 `aidata/model_weights.json`이 자동으로 생깁니다.

2. **정적 크롤링 → 텍스트 확장**
   ```bash
   python3 ai/crawler.py
   # 결과: aidata/data_gachon_enriched.csv
   ```

3. **임베딩 생성**
   ```bash
   python3 ai/build_embeddings.py
   # 결과: aidata/restaurant_embeddings.npy
   ```

4. **Node 서버 기동**
   ```bash
   cd web
   npm start
   #  http://localhost:3000 에서 프런트엔드 확인
   ```

5. **API 호출 예시 (서버 기동 상태)**
   - 추천: `POST /api/recommend`
     ```bash
     curl -X POST http://localhost:3000/api/recommend \
       -H 'Content-Type: application/json' \
       -d '{"query":"가볍게 먹고 싶어요","category":"샐러드","budget_level":2}'
     ```
   - 피드백: `POST /api/feedback`
     ```bash
     curl -X POST http://localhost:3000/api/feedback \
       -H 'Content-Type: application/json' \
       -d '{"restaurant_id":"식당이름","feedback_type":"chosen"}'
     ```

### 로컬 폴더에 전체 프로젝트 복사하기
레포지토리 루트에서 아래 스크립트를 실행하면 `.git` 을 제외한 모든 파일을 원하는 경로로 복사합니다. 경로를 생략하면 기본값으로 `~/gachon_recommender`가 사용됩니다.

```bash
./save_to_local.sh /path/you/want
```

## 주요 파일
- `ai/crawler.py`: `aidata/data_gachon.csv`의 URL을 정적 HTML로 크롤링해 `text_blob` 컬럼을 채웁니다.
- `ai/build_embeddings.py`: 크롤링된 텍스트로 멀티링구얼 문장 임베딩을 계산합니다.
- `ai/ai_model.py`: 사전 계산된 임베딩과 피드백 가중치를 사용해 추천/학습 모드를 처리합니다.
- `web/server.js`: Express 서버로, Python 엔진을 child process로 실행해 API를 제공합니다.

## 참고 사항
- 외부 검색 API를 사용하지 않으며, 이미 데이터셋에 있는 URL만 정적 요청으로 조회합니다.
- GPU가 있으면 SentenceTransformer가 자동으로 활용하며, 없으면 CPU로 실행됩니다.
- `aidata/model_weights.json`은 최초 실행 시 자동 생성됩니다.
