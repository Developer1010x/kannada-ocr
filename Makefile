UV ?= uv

.PHONY: setup test lint data train finetune export evaluate serve

setup:      ## install everything into .venv
	$(UV) sync

test:
	$(UV) run pytest -q

lint:
	$(UV) run ruff check .
	$(UV) run ruff format --check .

data:       ## fonts, Wikipedia text, scanned words, scanned pages (about 160 MB)
	$(UV) run python scripts/fetch_fonts.py
	$(UV) run python scripts/fetch_data.py
	$(UV) run python scripts/build_corpus.py
	$(UV) run python scripts/fetch_pages.py

train:      ## synthetic data only, at most 42 minutes
	$(UV) run python -m kannada_ocr.train --config configs/synthetic.json
	$(UV) run python -m kannada_ocr.export runs/synthetic/last.pt --out runs/synthetic/onnx

finetune:   ## add real words, at most 12 minutes
	$(UV) run python -m kannada_ocr.train --config configs/finetune.json
	$(UV) run python -m kannada_ocr.export runs/finetune/last.pt

evaluate:
	$(UV) run python scripts/evaluate.py
	$(UV) run python scripts/evaluate_pages.py
	$(UV) run python scripts/failures.py

serve:
	$(UV) run ocr-server
