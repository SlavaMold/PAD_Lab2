import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from src.common.paths import PROJECT_ROOT


class PipelineLaunchTests(unittest.TestCase):
    def test_script_from_src_and_module_from_root_process_documents(self):
        for command, directory, chunking in (
            (["run_pipeline.py"], PROJECT_ROOT / "src", False),
            (["-m", "src.run_pipeline"], PROJECT_ROOT, False),
            (["run_pipeline.py"], PROJECT_ROOT / "src", True),
        ):
            with self.subTest(command=command), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                content = (
                    "Овощи\n## Состав\nМорковь — 500 г\nМасло — 1 ст. л.\n"
                    "## Приготовление\nПеремешать овощи с маслом. Запекать при 180 °C 25 минут."
                )
                raw_path = root / "recipe.txt"
                raw_path.write_text(content, encoding="utf-8")
                registry_path = root / "registry.json"
                registry_path.write_text(json.dumps({
                    "sample.doc::Овощи": {
                        "content_hash": hashlib.sha256(content.encode("utf-8")).hexdigest(),
                        "raw_path": str(raw_path), "last_fetched": "2026-10-22T00:00:00+00:00",
                    },
                }), encoding="utf-8")
                config_path = root / "preprocessing.yaml"
                config_path.write_text(json.dumps({"output_dir": str(root / "processed")}), encoding="utf-8")
                chunk_config = root / "chunking.yaml"
                chunk_config.write_text(json.dumps({"output_dir": str(root / "chunked"), "chunk_size": 64}), encoding="utf-8")
                chunk_options = (
                    ["--chunking-method", "fixed_size", "--chunking-config", str(chunk_config)]
                    if chunking else ["--skip-chunking"]
                )
                environment = os.environ.copy()
                environment.pop("PYTHONPATH", None)
                result = subprocess.run(
                    [sys.executable, *command, "--skip-grabber", "--skip-embeddings", *chunk_options, "--registry", str(registry_path),
                     "--preprocessing-config", str(config_path)],
                    cwd=directory, env=environment, capture_output=True, text=True,
                    encoding="utf-8", timeout=20,
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                corpus = (root / "processed/documents.jsonl").read_text(encoding="utf-8")
                self.assertIn("500 г", json.loads(corpus)["sections"]["ingredients"])
                self.assertIn("ошибок: 0", result.stdout)
                if chunking:
                    path = root / "chunked/fixed_size/chars_64/chunks.jsonl"
                    chunks = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
                    self.assertEqual({chunk["source_id"] for chunk in chunks}, {"sample.doc::Овощи"})


if __name__ == "__main__":
    unittest.main()
