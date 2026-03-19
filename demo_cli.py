from __future__ import annotations

from app.llm_client import LLMConfigurationError, LLMServiceError
from app.llm_engine import LLMConversationEngine


def ask_user(question):
    print(f"\nQ: {question.text}")
    for i, opt in enumerate(question.options, start=1):
        line = f"{i}. {opt.label} ({opt.id})"
        if opt.description:
            line += f" - {opt.description}"
        print(line)

    while True:
        raw = input("번호를 입력하세요: ").strip()
        if raw.isdigit():
            idx = int(raw) - 1
            if 0 <= idx < len(question.options):
                return question.options[idx].id
        print("잘못 입력했어요. 다시 입력하세요.")


def run_demo():
    engine = LLMConversationEngine()

    print("\n=== Pickly LLM Interactive Demo ===")
    try:
        response = engine.start_session("demo_user")
    except (LLMConfigurationError, LLMServiceError) as exc:
        print(f"세션을 시작할 수 없습니다: {exc}")
        return

    while not response.finished:
        q = response.question
        if q.target_uncertainty:
            print(f"  - 확인 중인 포인트: {q.target_uncertainty}")
        answer_id = ask_user(q)
        response = engine.answer(response.session_id, q.id, answer_id)

    print(f"\n최종 확신 점수: {response.confidence_score}% / 목표 {response.confidence_target}%")
    print("\n1차 추천 결과")
    for rec in response.recommendations:
        print(
            f" - [{rec.role}] {rec.name}: 만족 예상도 {rec.satisfaction_probability}%"
            f" / 이유: {rec.reason}"
        )

    satisfied = input("\n추천이 만족스러웠나요? (y/n): ").strip().lower()

    if satisfied == "y":
        feedback = engine.feedback(
            session_id=response.session_id,
            rating=5,
            accepted_menu_id=response.recommendations[0].menu_id,
        )
        print("\n만족 피드백 반영 완료")
        print(feedback.summary)

    else:
        text = input("어떤 점이 아쉬웠는지 자유롭게 적어주세요: ").strip()
        feedback = engine.feedback(
            session_id=response.session_id,
            rating=2,
            feedback_text=text,
            rejected_menu_id=response.recommendations[0].menu_id,
        )
        print("\n불만족 피드백 분석")
        print(feedback.summary)
        print(feedback.extracted_constraints)

        if feedback.retried_recommendations:
            print("\n2차 추천 결과")
            for rec in feedback.retried_recommendations:
                print(
                    f" - [{rec.role}] {rec.name}: 만족 예상도 {rec.satisfaction_probability}%"
                    f" / 이유: {rec.reason}"
                )


if __name__ == "__main__":
    run_demo()
