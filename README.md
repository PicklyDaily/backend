# Pickly Akinator Backend

인스타 DM 챗봇용 **아키네이터 스타일 음식 추천 엔진**입니다.  
핵심은 `질문 → 답변 → 후보 음식 posterior 갱신 → 정보량이 가장 큰 다음 질문 선택 → 최종 추천` 흐름이고,  
사용자 만족/불만족 피드백을 이용해 **계속 학습**하도록 설계했습니다.

## 1. 모델 구조

### 1) 확률 추론 레이어
세션에서 유지하는 상태는 `P(food | answers)` 입니다.

각 질문 `q`, 답변 `a`, 음식 `f`에 대해 compatibility likelihood를 사용합니다.

- `P(a | f, q)` : 음식 `f`가 있을 때 질문 `q`에 사용자가 답변 `a`를 줄 확률
- posterior update:
  - `P(f | history) ∝ P(f) * ∏ P(a_t | f, q_t)`

### 2) Count-based online learning
즉시 반영이 필요한 부분은 count table로 처리합니다.

- `positive_counts[f, q, a]`
- `negative_counts[f, q, a]`

사용자가 추천을 만족하면 해당 세션의 `(q, a)` 패턴을 선택된 음식에 강화합니다.  
불만족이면 반대로 **거절된 음식**에 대해 observed answer likelihood를 낮춥니다.

### 3) PyTorch neural generalization layer
Count table만 쓰면 cold-start/generalization이 약하므로, 병렬로 작은 신경망을 둡니다.

- 입력: 음식 feature vector
- Food encoder: MLP
- Question embedding
- Question-specific answer heads

출력:
- `P_theta(a | f, q)`

최종 likelihood는 아래처럼 hybrid로 합칩니다.

- `P_hybrid = λ * P_count + (1 - λ) * P_nn`

### 4) 질문 선택 정책
남은 질문 후보 중 **기대 정보이득(expected information gain)** 이 가장 큰 질문을 선택합니다.

- 현재 posterior entropy 계산
- 각 질문에 대해 예상 answer distribution 계산
- 질문 후 expected entropy 계산
- `IG = H(current) - E[H(after question)]`

이 방식이 Akinator와 가장 닮은 실전형 접근입니다.

---

## 2. 왜 이렇게 설계했는가

### Count + Neural Hybrid를 쓴 이유
실서비스에서는 둘 중 하나만 쓰면 아쉽습니다.

- Count only:
  - 장점: 안정적, 온라인 업데이트 쉬움
  - 단점: 새로운 음식/패턴 일반화 약함

- Neural only:
  - 장점: generalization 가능
  - 단점: 초반 데이터 적을 때 불안정, explainability 떨어짐

그래서 MVP / 실전 운영에서는 **Count로 신뢰성 확보 + Neural로 일반화**가 가장 좋습니다.

### 질문형 추천에서 중요한 것
이 문제는 일반적인 추천 시스템보다 **active preference elicitation**에 가깝습니다.  
즉, 사용자 취향을 맞히는 것만이 아니라 **어떤 질문을 다음에 할지**가 성능을 좌우합니다.

---

## 3. 현재 질문 세트

기본 질문은 아래 8개입니다.

- 몇 명이서 먹는지
- 다이어트/클린 식사 여부
- 매운 음식 허용치
- 국물 선호
- 한/중/일/양/동남아 계열
- 든든함 정도
- 밥/면/빵/샐러드/고기 타입
- 따뜻/차가움

질문은 `data/questions.json` 에서 확장할 수 있습니다.

---

## 4. 불만족 피드백 + LLM 보정

1차 추천이 불만족이면:
1. 세션 answers를 거절된 음식에 대해 negative update
2. 사용자 자유문장 피드백을 구조화
3. 구조화된 제약으로 posterior를 다시 보정
4. 거절된 메뉴를 제외하고 2차 추천 생성

구조화 예시:
```json
{
  "must_include": [{"question_id": "q_soup", "answer_id": "yes", "weight": 1.2}],
  "must_avoid": [{"question_id": "q_spicy", "answer_id": "high", "weight": 1.1}],
  "food_boost_ids": ["pho"],
  "summary": "국물 있고 덜 매운 동남아 선호"
}
```

### LLM 사용 방식
- `OPENAI_API_KEY` 가 있으면 LLM으로 feedback parser를 실행
- 없으면 rule-based heuristic fallback 사용

즉, 배포 환경에서는 LLM을 붙이고, 로컬/테스트 환경에서는 offline fallback으로도 동작합니다.

---

## 5. API

### 세션 시작
`POST /api/v1/session/start`

```json
{
  "user_id": "ig_123"
}
```

### 답변 전송
`POST /api/v1/session/answer`

```json
{
  "session_id": "uuid",
  "question_id": "q_spicy",
  "answer_id": "low"
}
```

### 추천 피드백
`POST /api/v1/session/feedback`

```json
{
  "session_id": "uuid",
  "rating": 2,
  "feedback_text": "너무 무겁고 느끼해. 국물 있고 덜 매운 동남아 음식이 좋겠어. 쌀국수 같은 거."
}
```

---

## 6. 실행 방법

```bash
python -m venv .venv
source .venv/bin/activate   # Windows는 .venv\Scripts\activate
pip install -r requirements.txt
python run_server.py
```

서버:
- `http://localhost:8000`
- health check: `GET /health`

CLI 데모:
```bash
python demo_cli.py
```

---

## 7. ManyChat / CreatorFlow 연동 방법

이 백엔드는 DM 자동화 툴 뒤에 붙는 **추천 엔진**으로 쓰면 됩니다.

### ManyChat 쪽
- DM 키워드 트리거 생성
- 첫 질문은 ManyChat에서 시작하거나, 바로 `/session/start` 호출
- 버튼 클릭 시 `session_id`, `question_id`, `answer_id` 를 우리 백엔드로 전달
- 응답 JSON에서 `question` 이 있으면 다음 질문 렌더링
- `recommendations` 가 있으면 최종 추천 DM 전송
- 만족/불만족 버튼 뒤에서 `/session/feedback` 호출

### 추천 메시지 예시
- 만족: "좋아요 / 먹을래요"
- 불만족: "다른 거 추천해줘" + 자유문장 입력 유도

---

## 8. 실험 전략

### 1차 목표 지표
- 질문 완료율
- 1차 추천 만족률
- 2차 추천 전환률
- 평균 질문 수
- feedback text 입력률
- accepted food 다양성

### 오프라인 실험
- posterior top-1 accuracy
- top-3 hit rate
- expected question count
- entropy reduction per step
- feedback 후 recovery rate

### A/B 테스트 추천
- 최대 질문 수: 4 vs 5 vs 6
- stop threshold: 0.50 vs 0.56 vs 0.65
- λ(count mix): 0.5 vs 0.65 vs 0.8
- negative penalty: 0.5 vs 0.7 vs 1.0

---

## 9. 하이퍼파라미터 가이드

- `count_mix_lambda`
  - 높일수록 안정적, 낮출수록 일반화
  - 초기 추천: `0.65`

- `stop_threshold`
  - 낮으면 빨리 추천, 높으면 질문이 길어짐
  - 초기 추천: `0.56`

- `max_questions`
  - 인스타 DM에서는 5 전후 권장

- `negative_penalty`
  - 불만족 피드백을 얼마나 강하게 반영할지
  - 너무 높이면 posterior가 과하게 흔들림

---

## 10. 성능 개선 아이디어

### 단기
- 메뉴 catalog 확대
- 계절/날씨/time-of-day feature 추가
- 예산/배달 가능 여부 추가
- 음식점/지역 컨텍스트 추가

### 중기
- 세션 history encoder 추가
- accepted / rejected pairwise ranking loss 도입
- user embedding 도입 (반복 방문자용)
- contextual bandit 으로 question policy 개선

### 장기
- 메뉴 자체뿐 아니라 **음식점 + 메뉴** 2단계 추천
- retrieval + re-ranker 구조
- LLM explanation tuning / brand voice generation

---

## 11. 배포 관점

### MVP
- FastAPI + Uvicorn
- 단일 인스턴스
- state 디렉토리에 `hybrid_state.pt` 저장

### 운영 권장
- PostgreSQL: 세션/feedback/event 로그
- Redis: 세션 캐시
- 배치 학습 worker: 밤마다 retrain
- model registry / versioning
- feature logging + offline eval

### 안전장치
- unknown answer guard
- session timeout
- model state 백업
- LLM parser 실패 시 fallback heuristic 유지

---

## 12. 파일 구조

```text
pickly_akinator_backend/
├── app/
│   ├── api.py
│   ├── catalog.py
│   ├── config.py
│   ├── engine.py
│   ├── feedback_parser.py
│   ├── model.py
│   ├── persistence.py
│   └── schemas.py
├── data/
│   ├── foods.json
│   └── questions.json
├── state/
├── demo_cli.py
├── requirements.txt
├── run_server.py
└── README.md
```

---

## 13. 다음 추천 작업

1. 음식 catalog를 50~200개 수준으로 확장  
2. 질문 문구를 Instagram Quick Reply UX에 맞게 다듬기  
3. ManyChat webhook payload 맞춤 어댑터 추가  
4. 만족/불만족 로그를 DB로 이전  
5. 하루 1회 오프라인 재학습 파이프라인 구축
