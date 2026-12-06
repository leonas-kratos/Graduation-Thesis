PYTHON ?= python3
PYTEST ?= $(PYTHON) -m pytest

.PHONY: all setup test test-firmware compile-check train-dry train eval clean help

help:
	@echo "Graduation-Thesis (UWB Tiny CNN-EKF) Commands:"
	@echo "  make setup         - Install uwb_localization package in editable mode"
	@echo "  make test          - Run automated pytest suite (tests/)"
	@echo "  make test-firmware - Run STM32 firmware Python unit tests"
	@echo "  make compile-check - Compile-check all active Python modules"
	@echo "  make train-dry     - Dry-run classification architecture & data check"
	@echo "  make train         - Train Tiny 1D-CNN classification model"
	@echo "  make eval          - Run full evaluation pipeline (LSE, EKF, CNN-EKF)"
	@echo "  make clean         - Remove Python caches and build artifacts"

setup:
	@$(PYTHON) -m pip install -e . --no-build-isolation

test:
	@PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. $(PYTEST) tests/ --ignore=tests/test_record_trajectory_uwb.py --ignore=tests/test_realtime_xy_and_turn.py -v

test-firmware:
	@PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=hardware/stm32_car_firmware $(PYTHON) -m unittest discover -s hardware/stm32_car_firmware/tests -p "test_*.py" -v

compile-check:
	@$(PYTHON) -m py_compile $$(find src experiments hardware/pi_runtime hardware/desktop_ui hardware/car_tools hardware/stm32_car_firmware tests -name "*.py" -not -path "*/__pycache__/*" -not -path "*/.qwen/*")

train-dry:
	@PYTHONPATH=src $(PYTHON) experiments/train_model.py --dry-run

train:
	@PYTHONPATH=src $(PYTHON) experiments/train_model.py

eval:
	@PYTHONPATH=src $(PYTHON) experiments/eval_pipeline.py

clean:
	@rm -rf .pytest_cache build dist *.egg-info src/*.egg-info
	@find . -path ./archive -prune -o -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	@find . -path ./archive -prune -o -type f -name "*.py[cod]" -delete 2>/dev/null || true
