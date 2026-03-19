from __future__ import annotations

import json
import os
import re
import urllib.request
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Sequence

from .catalog import FoodItem, Question
from .config import SETTINGS


@dataclass
class Constraint:
    question_id: str
    answer_id: str
    weight: float = 1.0


@dataclass
class StructuredFeedback:
    must_include: List[Constraint]
    must_avoid: List[Constraint]
    food_boost_ids: List[str]
    summary: str
    used_llm: bool = False

    def to_dict(self) -> Dict[str, object]:
        return {
            "must_include": [asdict(c) for c in self.must_include],
            "must_avoid": [asdict(c) for c in self.must_avoid],
            "food_boost_ids": list(self.food_boost_ids),
            "summary": self.summary,
            "used_llm": self.used_llm,
        }


class FeedbackAnalyzer:
    def __init__(self, foods: Sequence[FoodItem], questions: Sequence[Question]):
        self.foods = list(foods)
        self.questions = list(questions)
        self.food_keyword_map = self._build_food_keyword_map()

    def _build_food_keyword_map(self) -> Dict[str, str]:
        mapping: Dict[str, str] = {}
        for food in self.foods:
            mapping[food.name.lower()] = food.id
            for alias in food.aliases:
                mapping[alias.lower()] = food.id
        return mapping

    def analyze(self, feedback_text: str) -> StructuredFeedback:
        feedback_text = (feedback_text or "").strip()
        if not feedback_text:
            return StructuredFeedback([], [], [], "추가 피드백 없음", used_llm=False)

        if SETTINGS.llm_enabled:
            try:
                llm_result = self._analyze_with_llm(feedback_text)
                if llm_result:
                    return llm_result
            except Exception:
                # fall back to deterministic parser
                pass
        return self._analyze_heuristically(feedback_text)

    def _analyze_with_llm(self, feedback_text: str) -> Optional[StructuredFeedback]:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            return None

        schema_lines = []
        for q in self.questions:
            answer_map = ", ".join([f"{a.id}:{a.label}" for a in q.answers])
            schema_lines.append(f"{q.id} -> {answer_map}")
        prompt = f"""
너는 음식 추천 피드백 분석기다.
사용자 불만족 문장을 보고, 아래 허용된 질문/답변 id만 사용해서 구조화해라.

허용 가능한 질문/답변:
{chr(10).join(schema_lines)}

응답은 반드시 JSON 한 개만 출력:
{{
  "must_include": [{{"question_id": "...", "answer_id": "...", "weight": 0.0}}],
  "must_avoid": [{{"question_id": "...", "answer_id": "...", "weight": 0.0}}],
  "food_boost_ids": ["..."],
  "summary": "한 줄 요약"
}}

규칙:
- 사용자가 원한다고 말한 조건은 must_include.
- 싫다고 말한 조건은 must_avoid.
- 특정 음식 이름이 있으면 food_boost_ids에 넣어라.
- 모르면 비워라.
- JSON 이외의 텍스트는 금지.

사용자 피드백:
{feedback_text}
""".strip()

        url = SETTINGS.llm_base_url.rstrip("/") + "/chat/completions"
        payload = {
            "model": SETTINGS.llm_model,
            "messages": [
                {"role": "system", "content": "JSON만 출력하는 정보 추출기."},
                {"role": "user", "content": prompt},
            ],
            "response_format": {"type": "json_object"},
        }
        if SETTINGS.llm_reasoning_effort:
            payload["reasoning_effort"] = SETTINGS.llm_reasoning_effort
        if not SETTINGS.llm_model.startswith("gpt-5"):
            payload["temperature"] = 0.0
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=20) as response:
            body = json.loads(response.read().decode("utf-8"))
        content = body["choices"][0]["message"]["content"]
        raw = json.loads(content)

        must_include = [
            Constraint(question_id=item["question_id"], answer_id=item["answer_id"], weight=float(item.get("weight", 1.0)))
            for item in raw.get("must_include", [])
        ]
        must_avoid = [
            Constraint(question_id=item["question_id"], answer_id=item["answer_id"], weight=float(item.get("weight", 1.0)))
            for item in raw.get("must_avoid", [])
        ]
        food_boost_ids = [str(x) for x in raw.get("food_boost_ids", [])]
        summary = str(raw.get("summary", "LLM 분석 완료"))
        return StructuredFeedback(must_include, must_avoid, food_boost_ids, summary, used_llm=True)

    def _analyze_heuristically(self, text: str) -> StructuredFeedback:
        lower = text.lower().replace(" ", "")
        include: List[Constraint] = []
        avoid: List[Constraint] = []
        food_boost_ids: List[str] = []
        summary_parts: List[str] = []

        def add_include(qid: str, aid: str, weight: float = 1.0, note: Optional[str] = None):
            if not any(c.question_id == qid and c.answer_id == aid for c in include):
                include.append(Constraint(qid, aid, weight))
                if note:
                    summary_parts.append(note)

        def add_avoid(qid: str, aid: str, weight: float = 1.0, note: Optional[str] = None):
            if not any(c.question_id == qid and c.answer_id == aid for c in avoid):
                avoid.append(Constraint(qid, aid, weight))
                if note:
                    summary_parts.append(note)

        spicy_negative_patterns = ["안매운", "맵지않", "매운거싫", "맵지않게", "덜매운", "안맵"]
        spicy_positive_patterns = ["더매운", "매운게좋", "맵게", "얼큰", "화끈"]
        soup_positive_patterns = ["국물", "뜨끈", "시원한국물", "탕", "찌개"]
        soup_negative_patterns = ["국물말고", "국물없이", "국물없는", "건더기위주"]
        diet_patterns = ["다이어트", "클린", "가볍게", "저칼로리", "속편한"]
        heavy_patterns = ["든든", "배부르게", "헤비", "포만감"]
        cold_patterns = ["차가운", "시원한", "냉", "차갑"]
        hot_patterns = ["뜨끈", "따뜻", "뜨거운", "온기"]
        group_patterns = ["여럿", "같이", "회식", "모임", "둘이", "두명", "세명", "네명"]

        if any(p in lower for p in spicy_negative_patterns):
            add_include("q_spicy", "low", 1.3, "맵지 않은 메뉴 선호")
            add_avoid("q_spicy", "high", 1.2)
        if any(p in lower for p in spicy_positive_patterns):
            add_include("q_spicy", "high", 1.2, "매운 메뉴 선호")
        if any(p in lower for p in soup_positive_patterns) and not any(p in lower for p in soup_negative_patterns):
            add_include("q_soup", "yes", 1.2, "국물 선호")
        if any(p in lower for p in soup_negative_patterns):
            add_include("q_soup", "no", 1.2, "국물 없는 메뉴 선호")
        if any(p in lower for p in diet_patterns):
            add_include("q_diet", "yes", 1.2, "다이어트/클린 메뉴 선호")
            add_include("q_fullness", "light", 0.7)
        if any(p in lower for p in heavy_patterns):
            add_include("q_fullness", "heavy", 1.1, "든든한 메뉴 선호")
        if any(p in lower for p in cold_patterns):
            add_include("q_temp", "cold", 1.0, "차갑고 시원한 메뉴 선호")
        if any(p in lower for p in hot_patterns):
            add_include("q_temp", "hot", 1.0, "따뜻한 메뉴 선호")
        if "혼자" in lower or "혼밥" in lower:
            add_include("q_party", "solo", 1.0, "혼밥 선호")
        if "2명" in lower or "둘이" in lower or "두명" in lower:
            add_include("q_party", "duo", 1.0, "2인 식사")
        if "3명" in lower or "세명" in lower or "4명" in lower or "네명" in lower or "여럿" in lower:
            add_include("q_party", "group", 1.0, "여럿이 먹기 좋은 메뉴 선호")

        cuisine_map = {
            "한식": "kr",
            "중식": "cn",
            "일식": "jp",
            "양식": "western",
            "동남아": "seasia",
            "쌀국수": "seasia",
            "팟타이": "seasia",
            "태국": "seasia",
            "파스타": "western",
            "버거": "western",
            "피자": "western",
            "초밥": "jp",
            "스시": "jp",
            "라멘": "jp",
            "라면": "jp",
            "짜장": "cn",
            "마라": "cn",
            "찌개": "kr",
            "삼겹살": "kr",
            "비빔밥": "kr",
        }
        for keyword, cuisine_id in cuisine_map.items():
            if keyword in text:
                add_include("q_cuisine", cuisine_id, 1.2, f"{keyword} 계열 선호")
                break

        base_map = {
            "밥": "rice",
            "면": "noodle",
            "빵": "bread_fastfood",
            "버거": "bread_fastfood",
            "샐러드": "salad",
            "포케": "salad",
            "고기": "meat",
        }
        for keyword, base_id in base_map.items():
            if keyword in text:
                add_include("q_base", base_id, 1.1, f"{keyword} 타입 선호")
                break

        for keyword, food_id in self.food_keyword_map.items():
            if keyword and keyword in text.lower():
                if food_id not in food_boost_ids:
                    food_boost_ids.append(food_id)

        if "기름" in text or "느끼" in text:
            add_include("q_diet", "yes", 0.9, "느끼하지 않은 메뉴 선호")
        if "너무매워" in lower or "맵더라" in lower:
            add_include("q_spicy", "low", 1.2, "맵기 낮춘 추천 필요")
            add_avoid("q_spicy", "high", 1.1)

        if not summary_parts:
            summary_parts.append("자유 피드백 기반 조건 보정")
        return StructuredFeedback(include, avoid, food_boost_ids, " / ".join(summary_parts), used_llm=False)
