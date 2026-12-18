import json
import logging
import sys
import unittest
from unittest.mock import patch

from src.common.logging import CompactFormatter, StructuredFormatter, request_id_context


class LoggingTests(unittest.TestCase):
    def test_request_id_and_service_survive_structured_logging(self):
        token = request_id_context.set("correlation-1234")
        try:
            with patch.dict("os.environ", {"SERVICE_NAME": "assistant"}):
                record = logging.LogRecord("rag.generation", logging.INFO, "", 0, "Completed: %d", (1,), None)
                result = json.loads(StructuredFormatter().format(record))
            self.assertEqual(result["service"], "assistant")
            self.assertEqual(result["request_id"], "correlation-1234")
            self.assertEqual(result["stage"], "generation")
            self.assertIn("timestamp", result)
        finally:
            request_id_context.reset(token)

    def test_console_stays_short_while_file_retains_exception(self):
        try:
            raise ValueError("long internal diagnostic " * 40)
        except ValueError:
            record = logging.LogRecord("uvicorn.error", logging.ERROR, "", 0, "Request failed", (), sys.exc_info())
        console = CompactFormatter().format(record)
        self.assertNotIn("Traceback", console)
        self.assertLess(len(console), 300)
        details = json.loads(StructuredFormatter().format(record))
        self.assertIn("ValueError", details["details"])
