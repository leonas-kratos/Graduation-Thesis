import hashlib
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
COPY = ROOT / "Standalone/gialong_control"


class ExactSourceTests(unittest.TestCase):
    def test_control_body_and_parameters_match_recorded_firmware_hashes(self):
        manifest = json.loads((COPY / "source_manifest.json").read_text())
        text = (COPY / "Src/control.c").read_text()
        start = text.index("void GialongControl_Step(")
        brace = text.index("{", start)
        depth = 0
        for i in range(brace, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
            if depth == 0:
                body = text[brace:i+1]
                break
        self.assertEqual(hashlib.sha256(body.encode()).hexdigest(), manifest["control_body_sha256"])
        constants = text[text.index("#define HEADING_KP"):text.index("static double g_cmd_lv")]
        self.assertEqual(hashlib.sha256(constants.encode()).hexdigest(), manifest["control_constants_sha256"])

    def test_copied_driver_files_have_recorded_source_content(self):
        manifest = json.loads((COPY / "source_manifest.json").read_text())
        for entry in manifest["files"]:
            with self.subTest(file=entry["destination"]):
                raw = (ROOT / entry["destination"]).read_bytes()
                self.assertEqual(hashlib.sha256(raw).hexdigest(), entry["destination_sha256"])
                if entry["adjustment"] == "none":
                    self.assertEqual(entry["source_sha256"], entry["destination_sha256"])
                self.assertNotIn(b"geometry_msgs", raw)
                self.assertNotIn(b"rclc/", raw)


if __name__ == "__main__":
    unittest.main()
