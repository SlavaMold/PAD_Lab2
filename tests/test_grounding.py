import json
import unittest
from unittest.mock import Mock

from src.generation.config import DEFAULTS, GenerationError
from src.generation.grounding import check_grounding, confirmed_citations, evidence_problem, extract_evidence, numbers
from src.generation.prompt import REFUSAL


class GroundingTests(unittest.TestCase):
    def setUp(self):
        self.source = {"number": 1, "title": "Морковь", "content": "Морковь — 500 г. Запекать 25–40 минут при 200 °C."}
        self.answer = {"answer": "Запекайте морковь при 200 °C 25–40 минут [1].", "cited_sources": [1], "insufficient_context": False}
        self.verdict = {"answerable": True, "supported": True, "reason": "Есть цитата",
                        "evidence": [{"source": 1, "start_line": 1, "end_line": 1}]}
        self.client = Mock()
        self.counter = Mock()
        self.counter.count.return_value = 900

    def run_check(self, verdict=None, **kwargs):
        self.client.verify.return_value = {"done": True, "done_reason": "stop", "message": {
            "role": "assistant", "content": json.dumps(verdict or self.verdict)}}
        return check_grounding("Сколько запекать морковь?", kwargs.get("answer", self.answer),
                               [self.source], {**DEFAULTS, **kwargs.get("config", {})}, self.client, self.counter)

    def test_supported_answer_requires_verbatim_evidence_and_numbers(self):
        data, record = self.run_check()
        self.assertEqual(data, self.answer)
        self.assertEqual(record["status"], "passed")
        self.assertTrue(record["verdict"]["evidence"])

    def test_similar_recipe_without_requested_fact_refuses(self):
        for changed in ({"answerable": False}, {"supported": False}):
            with self.subTest(changed=changed):
                data, record = self.run_check({**self.verdict, **changed})
                self.assertEqual(data["answer"], REFUSAL)
                self.assertEqual(data["cited_sources"], [])
                self.assertEqual(record["status"], "refused")

    def test_invalid_line_range_unknown_source_or_missing_evidence_is_rejected(self):
        for evidence in ([{"source": 1, "start_line": 1, "end_line": 99}],
                         [{"source": 2, "start_line": 1, "end_line": 1}], []):
            with self.subTest(evidence=evidence):
                data, record = self.run_check({**self.verdict, "evidence": evidence})
                self.assertTrue(data["insufficient_context"])
                self.assertNotEqual(record["status"], "passed")

    def test_invented_number_is_rejected_even_when_llm_approves(self):
        data, record = self.run_check(answer={**self.answer, "answer": "Запекайте при 220 °C 25 минут [1]."})
        self.assertEqual(record["reason"], "unsupported_numbers")
        self.assertEqual(data["answer"], REFUSAL)
        data, record = self.run_check(answer={**self.answer, "answer": "Нужно 800г моркови [1]."})
        self.assertEqual(record["reason"], "unsupported_numbers")

    def test_refusal_text_cannot_leak_unverified_storage_advice(self):
        data, record = self.run_check(answer={"answer": "Нет данных, но обычно хранить можно 3 дня.",
                                            "cited_sources": [], "insufficient_context": True})
        self.assertEqual(data["answer"], REFUSAL)
        self.assertEqual(record["reason"], "model_refusal")
        self.client.verify.assert_not_called()

    def test_oversized_verification_does_not_drop_context_silently(self):
        self.counter.count.return_value = 20000
        data, record = self.run_check()
        self.assertEqual(record["reason"], "verification_budget")
        self.assertTrue(data["insufficient_context"])
        self.client.verify.assert_not_called()

    def test_malformed_or_truncated_verification_is_error_not_normal_refusal(self):
        for response in ({"done": False}, {"done": True, "done_reason": "length"},
                         {"done": True, "done_reason": "stop", "message": {"role": "assistant", "content": "broken"}}):
            self.client.verify.return_value = response
            with self.subTest(response=response), self.assertRaises(GenerationError):
                check_grounding("Вопрос", self.answer, [self.source], DEFAULTS, self.client, self.counter)

    def test_numeric_normalization_keeps_quantities_but_excludes_citation_and_step_ids(self):
        self.assertEqual(numbers("1. Добавьте 0,5 л [7].\n2) Нагрейте до 200 °C [2]."), {"0.5", "2E+2"})
        self.assertEqual(numbers("Используйте 500г [1, 2]."), {"5E+2"})
        self.assertIsNone(evidence_problem(self.answer, self.verdict, [self.source]))

    def test_evidence_is_extracted_from_original_not_copied_by_model(self):
        source = {**self.source, "content": "Состав\nМорковь — 500 г.\nЗапекать 25–40 минут при 200 °C."}
        verdict = {**self.verdict, "evidence": [{"source": 1, "start_line": 2, "end_line": 3}]}
        evidence, error = extract_evidence(verdict, [source])
        self.assertIsNone(error)
        self.assertEqual(evidence[0]["quote"], "Морковь — 500 г.\nЗапекать 25–40 минут при 200 °C.")

    def test_ambiguous_nutrition_is_not_reconstructed_even_if_judge_approves(self):
        source = {**self.source, "content": "Калорийность\n1 г\nБелки\n9 г", "quality_flags": ["ambiguous_nutrition"]}
        verdict = {**self.verdict, "evidence": [{"source": 1, "start_line": 1, "end_line": 4}]}
        answer = {**self.answer, "answer": "Белки — 1 г [1]."}
        self.assertEqual(evidence_problem(answer, verdict, [source]), "ambiguous_source_nutrition")

    def test_warning_about_unclear_nutrition_does_not_count_as_nutrition_claim(self):
        source = {**self.source, "quality_flags": ["ambiguous_nutrition"]}
        answer = {**self.answer, "answer": "Запекайте при 200 °C [1]. Пищевая ценность в источнике неясна."}
        self.assertIsNone(evidence_problem(answer, self.verdict, [source]))

    def test_disabled_guard_is_explicit_for_future_ablation(self):
        data, record = self.run_check(config={"verify_grounding": False})
        self.assertEqual(data, self.answer)
        self.assertEqual(record["status"], "disabled")
        self.client.verify.assert_not_called()

    def test_recipe_step_numbers_are_not_treated_as_food_quantities(self):
        self.assertEqual(numbers("Шаг 1: Взять 500г моркови [1].\n**Шаг 2:** Запекать при 200 °C [2]."), {"5E+2", "2E+2"})
        self.assertEqual(numbers("**1.** Добавьте 1.5 л воды [1]."), {"1.5"})

    def test_ambiguous_citation_mapping_uses_only_verified_sources(self):
        data = {**self.answer, "answer": "Морковь 500 г [10, 11].", "cited_sources": [10, 11]}
        result, repair = confirmed_citations(data, [{"source": 1}, {"source": 2}])
        self.assertEqual(result["cited_sources"], [1, 2])
        self.assertNotIn("10", result["answer"])
        self.assertEqual(repair["strategy"], "verified_sources")


if __name__ == "__main__":
    unittest.main()
