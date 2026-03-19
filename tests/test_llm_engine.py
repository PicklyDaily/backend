from __future__ import annotations

import time
import unittest
from concurrent.futures import Future

from app.llm_client import LLMConfigurationError, LLMServiceError, OpenAICompatibleLLMClient, ToolCallResult
from app.llm_engine import LLMConversationEngine, SessionValidationError
from app.persistence import StateRepository


def make_question_payload(question_id: str, text: str, options: list[tuple[str, str]], target: str) -> dict:
    return {
        "question_id": question_id,
        "text": text,
        "short_rationale": f"{target}을 확인한다.",
        "target_uncertainty": target,
        "options": [{"id": option_id, "label": label} for option_id, label in options],
    }


def make_finish_payload(confidence_score: int, menu_ids: list[str]) -> dict:
    probabilities = [91, 78, 64]
    return {
        "confidence_score": confidence_score,
        "decision_summary": "사용자 응답이 충분히 구체화되었다.",
        "recommendations": [
            {
                "menu_id": menu_id,
                "name": f"메뉴 {index + 1}",
                "satisfaction_probability": probabilities[index],
                "reason": f"이유 {index + 1}",
            }
            for index, menu_id in enumerate(menu_ids)
        ],
    }


class InMemoryRepo(StateRepository):
    def __init__(self) -> None:
        self.rows = []

    def append_session_log(self, row):
        self.rows.append(row)


class ImmediateExecutor:
    def submit(self, fn, *args, **kwargs):
        future: Future = Future()
        try:
            future.set_result(fn(*args, **kwargs))
        except Exception as exc:  # pragma: no cover - utility
            future.set_exception(exc)
        return future


class StubLLMClient:
    def __init__(self, results: list[ToolCallResult] | None = None, sleep_sec: float = 0.0) -> None:
        self.results = list(results or [])
        self.sleep_sec = sleep_sec
        self.calls = []

    def create_tool_call(self, messages, tools, temperature=0.2, timeout_sec=None):
        self.calls.append({"messages": messages, "tools": tools, "temperature": temperature, "timeout_sec": timeout_sec})
        if timeout_sec is not None and self.sleep_sec > timeout_sec:
            raise LLMServiceError("simulated timeout")
        if self.sleep_sec:
            time.sleep(self.sleep_sec)
        if not self.results:
            raise AssertionError("No more stubbed tool results left.")
        return self.results.pop(0)


class LLMConversationEngineTests(unittest.TestCase):
    def _reach_fast_q4(self, engine: LLMConversationEngine, meal_time: str = "dinner"):
        first = engine.start_session(user_id="u1")
        second = engine.answer(first.session_id, first.question.id, "solo")
        third = engine.answer(second.session_id, second.question.id, meal_time)
        fourth = engine.answer(third.session_id, third.question.id, "medium")
        return first, second, third, fourth

    def test_start_returns_fixed_intro_party_question(self):
        engine = LLMConversationEngine(
            client=StubLLMClient([]),
            repo=InMemoryRepo(),
            prefetch_enabled=False,
            executor=ImmediateExecutor(),
        )

        response = engine.start_session(user_id="u1")

        self.assertFalse(response.finished)
        self.assertEqual(response.question.id, "intro_party_size")
        self.assertEqual([option.label for option in response.question.options], ["혼자", "2명", "3~4명", "5명 이상"])

    def test_fast_path_first_four_questions_do_not_need_live_llm_calls(self):
        client = StubLLMClient([])
        engine = LLMConversationEngine(
            client=client,
            repo=InMemoryRepo(),
            prefetch_enabled=False,
            executor=ImmediateExecutor(),
        )

        first, second, third, fourth = self._reach_fast_q4(engine, meal_time="dinner")

        self.assertEqual(first.question.id, "intro_party_size")
        self.assertEqual(second.question.id, "intro_meal_time")
        self.assertEqual(third.question.id, "intro_meal_weight")
        self.assertEqual(fourth.question.id, "fast_soup_preference")
        self.assertEqual(len(client.calls), 0)

    def test_fourth_question_branches_by_meal_time(self):
        dinner_engine = LLMConversationEngine(
            client=StubLLMClient([]),
            repo=InMemoryRepo(),
            prefetch_enabled=False,
            executor=ImmediateExecutor(),
        )
        breakfast_engine = LLMConversationEngine(
            client=StubLLMClient([]),
            repo=InMemoryRepo(),
            prefetch_enabled=False,
            executor=ImmediateExecutor(),
        )

        *_, dinner_fourth = self._reach_fast_q4(dinner_engine, meal_time="dinner")
        *_, breakfast_fourth = self._reach_fast_q4(breakfast_engine, meal_time="breakfast")

        self.assertEqual(dinner_fourth.question.id, "fast_soup_preference")
        self.assertEqual(breakfast_fourth.question.id, "fast_breakfast_structure")

    def test_serving_fourth_question_prefetches_all_answer_branches(self):
        client = StubLLMClient(
            [
                ToolCallResult(
                    name="ask_next_question",
                    arguments=make_question_payload(
                        "q_staple",
                        "주식 느낌은 어느 쪽이 더 끌려요?",
                        [("rice", "밥류"), ("noodle", "면류")],
                        "staple_type",
                    ),
                ),
                ToolCallResult(
                    name="ask_next_question",
                    arguments=make_question_payload(
                        "q_flavor",
                        "맛 느낌은 어느 쪽이 더 끌려요?",
                        [("clean", "담백한 쪽"), ("rich", "진한 쪽")],
                        "broad_flavor_profile",
                    ),
                ),
                ToolCallResult(
                    name="ask_next_question",
                    arguments=make_question_payload(
                        "q_texture",
                        "식감은 어느 쪽이 더 끌려요?",
                        [("soft", "부드러운 쪽"), ("crisp", "바삭한 쪽")],
                        "texture_preference",
                    ),
                ),
                ToolCallResult(
                    name="ask_next_question",
                    arguments=make_question_payload(
                        "q_mood",
                        "맛 느낌은 어느 쪽이 더 끌려요?",
                        [("clean", "깔끔한 쪽"), ("rich", "진한 쪽")],
                        "mood_profile",
                    ),
                ),
            ]
        )
        engine = LLMConversationEngine(
            client=client,
            repo=InMemoryRepo(),
            prefetch_enabled=True,
            executor=ImmediateExecutor(),
        )

        *_, fourth = self._reach_fast_q4(engine, meal_time="dinner")
        session = engine.sessions[fourth.session_id]

        self.assertEqual(fourth.question.id, "fast_soup_preference")
        self.assertEqual(len(client.calls), len(fourth.question.options))
        self.assertEqual(len(session.prefetched_decisions), len(fourth.question.options))
        self.assertTrue(all(item.status == "ready" for item in session.prefetched_decisions.values()))

    def test_q4_answer_uses_prefetched_question_without_extra_live_call(self):
        client = StubLLMClient(
            [
                ToolCallResult(
                    name="ask_next_question",
                    arguments=make_question_payload(
                        "q_staple",
                        "주식 느낌은 어느 쪽이 더 끌려요?",
                        [("rice", "밥류"), ("noodle", "면류")],
                        "staple_type",
                    ),
                ),
                ToolCallResult(
                    name="ask_next_question",
                    arguments=make_question_payload(
                        "q_flavor",
                        "맛 느낌은 어느 쪽이 더 끌려요?",
                        [("clean", "담백한 쪽"), ("rich", "진한 쪽")],
                        "broad_flavor_profile",
                    ),
                ),
                ToolCallResult(
                    name="ask_next_question",
                    arguments=make_question_payload(
                        "q_texture",
                        "식감은 어느 쪽이 더 끌려요?",
                        [("soft", "부드러운 쪽"), ("crisp", "바삭한 쪽")],
                        "texture_preference",
                    ),
                ),
                ToolCallResult(
                    name="ask_next_question",
                    arguments=make_question_payload(
                        "q_mood",
                        "맛 느낌은 어느 쪽이 더 끌려요?",
                        [("clean", "깔끔한 쪽"), ("rich", "진한 쪽")],
                        "mood_profile",
                    ),
                ),
            ]
        )
        engine = LLMConversationEngine(
            client=client,
            repo=InMemoryRepo(),
            min_questions=4,
            prefetch_enabled=True,
            executor=ImmediateExecutor(),
        )

        *_, fourth = self._reach_fast_q4(engine, meal_time="dinner")
        response = engine.answer(fourth.session_id, fourth.question.id, "soup_yes")

        self.assertFalse(response.finished)
        self.assertEqual(response.question.id, "q_staple")
        self.assertEqual(len(client.calls), len(fourth.question.options) + len(response.question.options))
        self.assertEqual(engine.metrics["prefetch_hit_count"], 1)

    def test_q4_answer_can_finish_from_prefetched_recommendation(self):
        client = StubLLMClient(
            [
                ToolCallResult(name="finish_recommendation", arguments=make_finish_payload(92, ["menu_a", "menu_b", "menu_c"])),
                ToolCallResult(name="finish_recommendation", arguments=make_finish_payload(90, ["menu_d", "menu_e", "menu_f"])),
                ToolCallResult(name="finish_recommendation", arguments=make_finish_payload(89, ["menu_g", "menu_h", "menu_i"])),
                ToolCallResult(name="finish_recommendation", arguments=make_finish_payload(87, ["menu_j", "menu_k", "menu_l"])),
            ]
        )
        engine = LLMConversationEngine(
            client=client,
            repo=InMemoryRepo(),
            prefetch_enabled=True,
            executor=ImmediateExecutor(),
        )

        *_, fourth = self._reach_fast_q4(engine, meal_time="dinner")
        response = engine.answer(fourth.session_id, fourth.question.id, "soup_yes")

        self.assertTrue(response.finished)
        self.assertEqual(response.confidence_score, 92)
        self.assertEqual(len(response.recommendations), 3)
        self.assertEqual(len(client.calls), len(fourth.question.options))

    def test_live_timeout_returns_broad_fallback_question(self):
        client = StubLLMClient(
            [
                ToolCallResult(
                    name="ask_next_question",
                    arguments=make_question_payload(
                        "q_staple",
                        "주식 느낌은 어느 쪽이 더 끌려요?",
                        [("rice", "밥류"), ("noodle", "면류")],
                        "staple_type",
                    ),
                )
            ],
            sleep_sec=0.2,
        )
        engine = LLMConversationEngine(
            client=client,
            repo=InMemoryRepo(),
            prefetch_enabled=False,
            live_timeout_ms=10,
            executor=ImmediateExecutor(),
        )

        *_, fourth = self._reach_fast_q4(engine, meal_time="dinner")
        response = engine.answer(fourth.session_id, fourth.question.id, "soup_yes")

        self.assertFalse(response.finished)
        self.assertTrue(response.question.id.startswith("fallback_"))
        self.assertNotIn("매운", response.question.text)
        self.assertEqual(engine.metrics["fallback_count"], 1)

    def test_missing_api_key_raises_configuration_error_on_first_llm_step(self):
        engine = LLMConversationEngine(
            client=OpenAICompatibleLLMClient(api_key=""),
            repo=InMemoryRepo(),
            prefetch_enabled=False,
            executor=ImmediateExecutor(),
        )

        *_, fourth = self._reach_fast_q4(engine, meal_time="dinner")

        with self.assertRaises(LLMConfigurationError):
            engine.answer(fourth.session_id, fourth.question.id, "soup_yes")

    def test_none_reasoning_effort_is_rejected_for_gpt_5_nano(self):
        engine = LLMConversationEngine(
            client=OpenAICompatibleLLMClient(api_key="test-key", model="gpt-5-nano", reasoning_effort="none"),
            repo=InMemoryRepo(),
            prefetch_enabled=False,
            executor=ImmediateExecutor(),
        )

        *_, fourth = self._reach_fast_q4(engine, meal_time="dinner")

        with self.assertRaises(LLMConfigurationError):
            engine.answer(fourth.session_id, fourth.question.id, "soup_yes")

    def test_no_preference_and_not_sure_options_have_no_description(self):
        engine = LLMConversationEngine(
            client=StubLLMClient([]),
            repo=InMemoryRepo(),
            prefetch_enabled=False,
            executor=ImmediateExecutor(),
        )

        *_, fourth = self._reach_fast_q4(engine, meal_time="dinner")

        helper_options = [option for option in fourth.question.options if option.label in {"상관없어요", "모르겠어요"}]
        self.assertTrue(helper_options)
        self.assertTrue(all(option.description is None for option in helper_options))

    def test_fallback_staple_type_includes_bread_option(self):
        engine = LLMConversationEngine(
            client=StubLLMClient([]),
            repo=InMemoryRepo(),
            prefetch_enabled=False,
            executor=ImmediateExecutor(),
        )

        question = engine._fallback_staple_type_question()

        self.assertIn("빵·샌드위치류", [option.label for option in question.options])

    def test_none_reasoning_effort_is_allowed_for_gpt_5_4_nano(self):
        client = OpenAICompatibleLLMClient(api_key="test-key", model="gpt-5.4-nano", reasoning_effort="none")

        self.assertIsNone(client._validate_reasoning_effort())

    def test_answer_rejects_invalid_pending_option(self):
        engine = LLMConversationEngine(
            client=StubLLMClient([]),
            repo=InMemoryRepo(),
            prefetch_enabled=False,
            executor=ImmediateExecutor(),
        )
        response = engine.start_session(user_id="u1")

        with self.assertRaises(SessionValidationError):
            engine.answer(response.session_id, response.question.id, "invalid_option")


if __name__ == "__main__":
    unittest.main()
