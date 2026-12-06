import hashlib
from pathlib import Path
import unittest


REPO_ROOT = Path(__file__).resolve().parent.parent


class TestModelChecksums(unittest.TestCase):
    def test_checksums_manifest_matches_disk(self):
        manifest = REPO_ROOT / "outputs" / "checkpoints" / "CHECKSUMS.sha256"
        self.assertTrue(manifest.is_file(), "Missing CHECKSUMS.sha256")
        lines = [ln.strip() for ln in manifest.read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.assertGreaterEqual(len(lines), 17)
        for line in lines:
            expected_sha, rel_path = line.split(None, 1)
            target = REPO_ROOT / rel_path.strip()
            self.assertTrue(target.is_file(), f"Missing model artifact: {rel_path}")
            actual_sha = hashlib.sha256(target.read_bytes()).hexdigest()
            self.assertEqual(actual_sha, expected_sha, f"Checksum mismatch for {rel_path}")

    def test_pi_runtime_models_are_standalone_files(self):
        pi_models = REPO_ROOT / "hardware" / "pi_runtime" / "models"
        required = [
            "cnn_ekf_tiny_cnn.keras",
            "cnn_ekf_tiny_cnn.tflite",
            "cnn_ekf_weights_numpy.npz",
            "fgo_ekf_tiny_cnn.keras",
            "fgo_ekf_tiny_cnn.tflite",
            "fgo_ekf_weights_numpy.npz",
            "scaler_57d.pkl",
        ]
        for fname in required:
            p = pi_models / fname
            self.assertTrue(p.is_file(), f"Missing Pi model: {p}")
            self.assertFalse(p.is_symlink(), f"Pi model must be standalone copy, not symlink: {p}")


if __name__ == "__main__":
    unittest.main()
