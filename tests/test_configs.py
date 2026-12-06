import ast
from pathlib import Path
import unittest
import yaml


REPO_ROOT = Path(__file__).resolve().parent.parent


def _extract_top_level_literals(py_path: Path) -> dict:
    tree = ast.parse(py_path.read_text(encoding="utf-8"))
    assigns = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                assigns[node.targets[0].id] = ast.literal_eval(node.value)
            except Exception:
                pass
    return assigns


class TestConfigsConsistency(unittest.TestCase):
    def test_all_config_files_exist_and_parse(self):
        expected = [
            REPO_ROOT / "configs" / "data" / "default.yaml",
            REPO_ROOT / "configs" / "model" / "proposed.yaml",
            REPO_ROOT / "configs" / "model" / "baselines.yaml",
            REPO_ROOT / "configs" / "train" / "default.yaml",
        ]
        for path in expected:
            self.assertTrue(path.is_file(), f"Missing config file: {path}")
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
            self.assertIsInstance(data, dict)
            self.assertGreater(len(data), 0)

    def test_data_config_paths_and_values(self):
        cfg = yaml.safe_load((REPO_ROOT / "configs" / "data" / "default.yaml").read_text(encoding="utf-8"))
        assigns = _extract_top_level_literals(
            REPO_ROOT / "src" / "uwb_localization" / "data" / "split_io.py"
        )
        self.assertEqual(cfg["seed"], assigns["SEED"])
        self.assertEqual(cfg["static_pattern"], assigns["STATIC_PATTERN"])
        self.assertEqual(cfg["split_mode"], assigns["SPLIT_MODE"])
        self.assertEqual(tuple(cfg["split_ratios"]), assigns["SPLIT_RATIOS"])
        self.assertEqual(tuple(cfg["split_ratios_static_test"]), assigns["SPLIT_RATIOS_STATIC_TEST"])
        self.assertEqual(cfg["n_cir"], assigns["N_CIR"])
        self.assertEqual(cfg["fp_offset_pre"], assigns["FP_OFFSET_PRE"])
        self.assertEqual(cfg["fp_offset_post"], assigns["FP_OFFSET_POST"])
        self.assertEqual(cfg["max_cir_idx"], assigns["MAX_CIR_IDX"])
        self.assertEqual(cfg["n_cir_legacy"], assigns["MAX_CIR_IDX"] + 1)
        self.assertEqual(cfg["use_phy"], assigns["USE_PHY"])
        self.assertEqual(cfg["phy_cols"], assigns["PHY_COLS"])
        self.assertEqual(cfg["n_phy"], len(assigns["PHY_COLS"]))
        self.assertEqual(cfg["n_in"], assigns["N_CIR"] + len(assigns["PHY_COLS"]))
        self.assertEqual({int(k): v for k, v in cfg["label_names"].items()}, assigns["LABEL_NAMES"])

        self.assertTrue((REPO_ROOT / cfg["data_dir"]).is_dir())
        self.assertTrue((REPO_ROOT / cfg["split_dir"]).is_dir())
        for key in ("setup_file", "straight_csv", "square_csv", "rectangle_csv", "board_rectangle_csv"):
            self.assertTrue((REPO_ROOT / cfg["moving"][key]).is_file(), f"Missing {key}: {cfg['moving'][key]}")
        self.assertTrue((REPO_ROOT / cfg["moving"]["static_gt_dir"]).is_dir())

    def test_train_config_matches_train_model_and_eval_pipeline_constants(self):
        all_train_cfg = yaml.safe_load((REPO_ROOT / "configs" / "train" / "default.yaml").read_text(encoding="utf-8"))
        cfg = all_train_cfg["classification"]
        assigns = _extract_top_level_literals(REPO_ROOT / "experiments" / "train_model.py")
        self.assertEqual(assigns["SEED"], cfg["seed"])
        self.assertEqual(assigns["DROPOUT"], cfg["dropout"])
        self.assertEqual(assigns["L2_REG"], cfg["l2_reg"])
        self.assertEqual(assigns["BATCH_SIZE"], cfg["batch_size"])
        self.assertEqual(assigns["EPOCHS"], cfg["epochs"])
        self.assertEqual(assigns["LR"], cfg["learning_rate"])
        self.assertEqual(assigns["ES_PAT"], cfg["early_stopping_patience"])

        fgo_cfg = all_train_cfg["fgo_ekf_regression"]
        eval_src = (REPO_ROOT / "experiments" / "eval_pipeline.py").read_text(encoding="utf-8")
        self.assertIn(f"delta={fgo_cfg['huber_delta']}", eval_src)
        self.assertIn(f"epochs={fgo_cfg['epochs']}", eval_src)
        self.assertIn(f"batch_size={fgo_cfg['batch_size']}", eval_src)

    def test_model_config_matches_proposed_and_baseline_code(self):
        prop = yaml.safe_load((REPO_ROOT / "configs" / "model" / "proposed.yaml").read_text(encoding="utf-8"))
        ekf = prop["ekf"]
        off = ekf["offline_eval"]

        rt_cnnekf_src = (REPO_ROOT / "hardware" / "pi_runtime" / "realtime_cnnekf.py").read_text(encoding="utf-8")
        self.assertIn(f"anchor_height: float = {ekf['anchor_height_mm']}", rt_cnnekf_src)
        self.assertIn(f"np.eye(2) * {ekf['P_init_diag']}", rt_cnnekf_src)
        self.assertIn(f"np.eye(2) * {ekf['Q_base_diag']}", rt_cnnekf_src)
        self.assertIn(f"{ekf['R_base_std_mm']} ** 2", rt_cnnekf_src)
        self.assertEqual(ekf["R_base"], ekf["R_base_std_mm"] ** 2)
        self.assertIn(f"chi2_thresh = {ekf['adaptive_r']['chi2_thresh']}", rt_cnnekf_src)
        self.assertTrue(ekf["adaptive_r"]["use_consensus"])
        self.assertIn(f"1.0 + {ekf['adaptive_r']['gamma_los_scale']} * (1.0 - p_los)", rt_cnnekf_src)

        eval_src = (REPO_ROOT / "experiments" / "eval_pipeline.py").read_text(encoding="utf-8")
        self.assertIn(f"np.eye(2, dtype=np.float64) * {off['P_init_diag']}", eval_src)
        self.assertIn(f"np.eye(2, dtype=np.float64) * {off['Q_base_diag']}", eval_src)
        self.assertIn(f"{off['R_base_std_mm']}**2", eval_src)
        self.assertFalse(off["use_consensus"])

        base = yaml.safe_load((REPO_ROOT / "configs" / "model" / "baselines.yaml").read_text(encoding="utf-8"))
        rt_ekf_src = (REPO_ROOT / "hardware" / "pi_runtime" / "realtime_ekf.py").read_text(encoding="utf-8")
        self.assertIn(f"np.eye(2) * {base['ekf_baseline']['Q_base_diag']}", rt_ekf_src)
        rt_const_src = (REPO_ROOT / "hardware" / "pi_runtime" / "realtime_cnnekfconst.py").read_text(encoding="utf-8")
        self.assertIn(f"np.eye(2) * {base['cnn_ekf_const_r']['Q_base_diag']}", rt_const_src)
        rt_lse_src = (REPO_ROOT / "hardware" / "pi_runtime" / "realtime_lse.py").read_text(encoding="utf-8")
        self.assertIn("45.0 ** 2", rt_lse_src)
        self.assertEqual(base["lse"]["realtime_ekf_fallback"]["Q_base_diag"], 45.0 ** 2)


if __name__ == "__main__":
    unittest.main()
