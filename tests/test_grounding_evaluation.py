import unittest

from src.evaluation.check_grounding import summarize


class GroundingMetricsTests(unittest.TestCase):
    def test_confusion_counts_both_unsafe_answers_and_false_refusals(self):
        rows = [{"answerable": answerable, "status": status, "errors": 0}
                for answerable in (True, False) for status in ("answered", "insufficient_context")]
        summary = summarize(rows)
        self.assertEqual(summary["correct_refusals"], 1)
        self.assertEqual(summary["unsafe_answers"], 1)
        self.assertEqual(summary["false_refusals"], 1)
        self.assertEqual(summary["refusal_recall"], 0.5)
        self.assertEqual(summary["false_refusal_rate"], 0.5)
        self.assertEqual(summary["answerability_accuracy"], 0.5)

    def test_processing_errors_do_not_become_correct_refusals(self):
        summary = summarize([{"answerable": False, "status": "error", "errors": 1}])
        self.assertEqual(summary["completed"], 0)
        self.assertEqual(summary["errors"], 1)
        self.assertIsNone(summary["refusal_recall"])
        self.assertIsNone(summary["answerability_accuracy"])


if __name__ == "__main__":
    unittest.main()
