import gzip
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).parent / "fixtures"


class PipelineTest(unittest.TestCase):
    def test_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            data_dir = tmp_path / "data"
            manifest = tmp_path / "manifest.jsonl"
            entries = [
                {
                    "origin": str((FIXTURES / name).resolve()),
                    "license": "internal",
                    "source": "fixtures",
                    "title": name,
                }
                for name in ("datasheet_a.txt", "datasheet_a2.txt", "datasheet_b.txt")
            ]
            manifest.write_text(
                "\n".join(json.dumps(entry) for entry in entries) + "\n", encoding="utf-8"
            )
            env = {**os.environ, "SPINDLE_DATA_DIR": str(data_dir)}
            commands = [
                ["collect", "--manifest", str(manifest)],
                ["parse"],
                ["extract"],
                ["build", "--min-chars", "100"],
                ["format"],
                ["pack", "--shard-docs", "2"],
                ["report", "--json"],
            ]
            for command in commands:
                result = subprocess.run(
                    [sys.executable, "-m", "spindle", *command],
                    cwd=ROOT,
                    env=env,
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(
                    result.returncode,
                    0,
                    msg=f"{command}: {result.stdout}\n{result.stderr}",
                )

            corpus_lines = (
                (data_dir / "processed" / "corpus.jsonl").read_text(encoding="utf-8").strip()
            )
            corpus = corpus_lines.splitlines()
            self.assertEqual(len(corpus), 2)  # a/a2 deduped, plus b

            spec_lines = (
                (data_dir / "processed" / "specs.jsonl").read_text(encoding="utf-8").strip()
            )
            self.assertGreater(len(spec_lines.splitlines()), 10)

            spdl_files = list((data_dir / "processed" / "spdl").glob("*.spdl"))
            self.assertEqual(len(spdl_files), 3)

            shards = sorted((data_dir / "processed" / "packed").glob("shard-*.jsonl.gz"))
            self.assertEqual(len(shards), 1)
            with gzip.open(shards[0], "rt", encoding="utf-8") as handle:
                packed = [json.loads(line) for line in handle]
            self.assertEqual(len(packed), 2)
            self.assertTrue(all(record["s"] for record in packed))


if __name__ == "__main__":
    unittest.main()
