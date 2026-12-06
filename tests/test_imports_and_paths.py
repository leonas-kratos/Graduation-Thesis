import importlib
import importlib.util
from pathlib import Path
import py_compile
import sys
import types
import unittest
import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parent.parent


class TestImportsAndPaths(unittest.TestCase):
    def test_active_python_files_compile(self):
        dirs = [
            REPO_ROOT / "src",
            REPO_ROOT / "experiments",
            REPO_ROOT / "hardware" / "pi_runtime",
            REPO_ROOT / "hardware" / "desktop_ui",
            REPO_ROOT / "hardware" / "car_tools",
            REPO_ROOT / "hardware" / "stm32_car_firmware",
            REPO_ROOT / "tests",
        ]
        py_files = []
        for d in dirs:
            for p in d.rglob("*.py"):
                if "__pycache__" in p.parts or ".qwen" in p.parts:
                    continue
                py_files.append(p)
        self.assertGreater(len(py_files), 30)
        for p in py_files:
            py_compile.compile(str(p), doraise=True)

    def test_pi_runtime_imports_and_inference(self):
        pi_dir = str(REPO_ROOT / "hardware" / "pi_runtime")
        sys.path.insert(0, pi_dir)
        for mod_name in (
            "uwb_common", "realtime_cnnekf", "realtime_cnnekfconst",
            "realtime_ekf", "realtime_lse", "autopilot_cnnekf", "mobile_webapp.server"
        ):
            mod = sys.modules.get(mod_name)
            if mod is not None and not str(getattr(mod, "__file__", "")).startswith(pi_dir):
                sys.modules.pop(mod_name, None)

        import uwb_common
        import realtime_cnnekf
        import realtime_cnnekfconst
        import realtime_ekf
        import realtime_lse
        import autopilot_cnnekf
        import mobile_webapp.server  # noqa: F401

        self.assertTrue(str(uwb_common.__file__).startswith(pi_dir))
        setup_path = uwb_common.resolve_file("setup.txt")
        self.assertTrue(setup_path.is_file(), f"setup.txt not resolved: {setup_path}")
        anchors = uwb_common.load_anchor_setup(setup_path)
        self.assertTrue({"0x1001", "0x1002", "0x1003", "0x1004"}.issubset(anchors.keys()))

        npz_path = uwb_common.resolve_file("fgo_ekf_weights_numpy.npz")
        self.assertTrue(npz_path.is_file(), f"weights npz not resolved: {npz_path}")
        engine = uwb_common.TinyCNNNumpyEngine(str(npz_path))
        bias_hat, probs = engine.predict(np.zeros(57, dtype=np.float32))
        self.assertIsInstance(bias_hat, float)
        self.assertTrue(np.isfinite(bias_hat))
        if probs is not None:
            self.assertEqual(probs.shape, (3,))
            self.assertTrue(np.all(np.isfinite(probs)))

        # Edge case: resolve_file on non-existent file returns Path(filename) without crashing
        missing = uwb_common.resolve_file("__nonexistent_file_check__.bin")
        self.assertFalse(missing.exists())

        ranges_3d = {
            "0x1001": 2500.0,
            "0x1002": 4200.0,
            "0x1003": 8500.0,
            "0x1004": 7800.0,
        }
        biases = {k: 50.0 for k in ranges_3d}
        plos = {k: 0.85 for k in ranges_3d}

        t_cnn = realtime_cnnekf.RealtimeCNNEKFTracker(anchors)
        pos, lse, _ = t_cnn.process_cycle(1.0, 0.2, 10.0, ranges_3d, biases, plos)
        self.assertTrue(np.all(np.isfinite(pos)) and np.all(np.isfinite(lse)))

        t_const = realtime_cnnekfconst.RealtimeCNNEKFConstTracker(anchors)
        pos_c, _, _ = t_const.process_cycle(1.0, 0.2, 10.0, ranges_3d, biases)
        self.assertTrue(np.all(np.isfinite(pos_c)))

        t_ekf = realtime_ekf.RealtimeBaselineEKFTracker(anchors)
        pos_e, _, _ = t_ekf.process_cycle(1.0, 0.2, 10.0, ranges_3d)
        self.assertTrue(np.all(np.isfinite(pos_e)))

        trajs = autopilot_cnnekf.parse_setup_trajs(str(setup_path))
        self.assertIn("realtime", trajs)
        t_lse = realtime_lse.RealtimePureLSETracker(anchors)
        self.assertEqual(t_lse.anchor_height, 1200.0)

    def test_desktop_ui_obstacle_avoidance_paths(self):
        ui_dir = str(REPO_ROOT / "hardware" / "desktop_ui")
        if ui_dir not in sys.path:
            sys.path.insert(0, ui_dir)
        import obstacle_avoidance

        om = obstacle_avoidance.ObstacleManager()
        self.assertGreater(len(om.obstacles), 0)
        collides, dist, _ = om.check_collision(0.0, 0.0)
        self.assertIsInstance(collides, bool)
        self.assertGreaterEqual(dist, 0.0)

        bg_png = REPO_ROOT / "hardware" / "desktop_ui" / "bg_315G2.png"
        bg_drawio = REPO_ROOT / "data" / "raw" / "Moving" / "realtime" / "315G2.drawio.png"
        self.assertTrue(bg_png.is_file())
        self.assertTrue(bg_drawio.is_file())

    def test_split_io_and_eval_pipeline_data_paths(self):
        src_dir = str(REPO_ROOT / "src")
        if src_dir not in sys.path:
            sys.path.insert(0, src_dir)

        injected = []
        if "sklearn" not in sys.modules:
            try:
                import sklearn.model_selection  # noqa: F401
            except ImportError:
                sk = types.ModuleType("sklearn")
                sk_ms = types.ModuleType("sklearn.model_selection")
                sk_ms.train_test_split = lambda *a, **kw: None
                sk_pp = types.ModuleType("sklearn.preprocessing")
                sk_pp.StandardScaler = object
                sk.model_selection = sk_ms
                sk.preprocessing = sk_pp
                sys.modules["sklearn"] = sk
                sys.modules["sklearn.model_selection"] = sk_ms
                sys.modules["sklearn.preprocessing"] = sk_pp
                injected.extend(["sklearn.preprocessing", "sklearn.model_selection", "sklearn"])
        if "tensorflow" not in sys.modules:
            try:
                import tensorflow  # noqa: F401
            except ImportError:
                tf = types.ModuleType("tensorflow")
                tf.keras = types.SimpleNamespace(
                    utils=types.SimpleNamespace(set_random_seed=lambda s: None)
                )
                sys.modules["tensorflow"] = tf
                injected.append("tensorflow")
        try:
            split_io = importlib.import_module("uwb_localization.data.split_io")
            self.assertEqual(split_io.DATA_DIR.resolve(), (REPO_ROOT / "data" / "raw").resolve())
            self.assertEqual(split_io.SPLIT_DIR.resolve(), (REPO_ROOT / "data" / "splits").resolve())
            self.assertEqual(split_io.RESULT_DIR.resolve(), (REPO_ROOT / "outputs" / "results").resolve())
            self.assertEqual(split_io.NUM_CLASSES, 5)
            self.assertEqual(split_io.N_SESSIONS, 10)
            self.assertEqual(len(split_io.DATA_FILES), 10)
            self.assertEqual(len(split_io.SKIPPED_STATIC), 5)

            df0 = pd.read_csv(split_io.DATA_FILES[0][0])
            cir_w = split_io.load_cir_window(df0, source=split_io.DATA_FILES[0][0].name)
            self.assertEqual(cir_w.shape[1], 50)

            # Edge cases for label parsing & subsetting
            self.assertIsNone(split_io.parse_labels(None))
            self.assertEqual(split_io.parse_labels("0,4"), (0, 4))
            sub = split_io.LabelSubset(split_io.parse_labels("4,0"))
            self.assertEqual(sub.labels, (0, 4))
            with self.assertRaises(ValueError):
                split_io.LabelSubset((99,))

            # Exercise eval_pipeline path helpers and Moving/Static_With_GT data loaders
            spec = importlib.util.spec_from_file_location(
                "eval_pipeline_path_check", REPO_ROOT / "experiments" / "eval_pipeline.py"
            )
            ep = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(ep)
            setup_p = ep.get_path("data/raw/Moving/setup.txt")
            self.assertTrue(setup_p.is_file())
            anchors, straight_info, _, _, _ = ep.parse_setup_file(setup_p, return_board=True)
            self.assertTrue({"0x1001", "0x1002", "0x1003", "0x1004"}.issubset(anchors.keys()))
            static_stats = ep.get_static_error_stats()
            self.assertIn(0, static_stats)
            self.assertGreater(static_stats[0]["rmse"], 0.0)
            cycles, akeys = ep.load_cycles_with_features(
                ep.get_path("data/raw/Moving/315G2_forward_6163mm.csv"), anchors
            )
            self.assertGreater(len(cycles), 100)
            X_tr, y_tr = ep.build_straight_training_data(cycles, akeys, anchors, straight_info)
            self.assertEqual(X_tr.shape[1], 57)
            self.assertEqual(len(X_tr), len(y_tr))
        finally:
            if injected:
                sys.modules.pop("uwb_localization.data.split_io", None)
                for mod_name in injected:
                    sys.modules.pop(mod_name, None)

    def test_no_broken_leonas_or_legacy_root_paths(self):
        files_to_check = [
            REPO_ROOT / "experiments" / "train_model.py",
            REPO_ROOT / "experiments" / "eval_pipeline.py",
            REPO_ROOT / "hardware" / "desktop_ui" / "app.py",
            REPO_ROOT / "hardware" / "desktop_ui" / "only_ui.py",
            REPO_ROOT / "hardware" / "desktop_ui" / "obstacle_avoidance.py",
        ]
        for f in files_to_check:
            txt = f.read_text(encoding="utf-8")
            self.assertNotIn("/run/media/leonas", txt, f"Found stale absolute path in {f}")
        rt_fw_src = (
            REPO_ROOT / "hardware" / "stm32_car_firmware" / "check_error" / "record_trajectory.py"
        ).read_text(encoding="utf-8")
        self.assertNotIn('"Xe" / "micro_ros_firmware"', rt_fw_src)
        self.assertTrue((REPO_ROOT / "paper" / "main.tex").is_file())
        self.assertTrue((REPO_ROOT / "hardware" / "dwm1001_uwb" / "Makefile").is_file())
        self.assertTrue((REPO_ROOT / "hardware" / "stm32_car_firmware" / "Makefile").is_file())


if __name__ == "__main__":
    unittest.main()
