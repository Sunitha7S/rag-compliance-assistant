.PHONY: help install test test-nodeps eval ablation gate lint run docker docker-up clean

help:
	@echo "install      Install the package with dev extras"
	@echo "test         Run the full suite under pytest"
	@echo "test-nodeps  Run the suite with only the standard library"
	@echo "eval         Run the evaluation harness"
	@echo "ablation     Compare BM25 vs dense vs hybrid retrieval"
	@echo "gate         Run the evaluation and fail on regression"
	@echo "lint         Run ruff"
	@echo "run          Start the API on :8000"
	@echo "docker       Build the image"
	@echo "docker-up    Start API + Qdrant via compose"

install:
	pip install -e ".[dev]"

test:
	pytest -q

test-nodeps:
	python tests/test_retrieval.py
	python tests/test_generation_and_metrics.py

eval:
	python -m eval.run_eval

ablation:
	python -m eval.run_eval --ablation

gate:
	python -m eval.run_eval --gate

lint:
	ruff check src eval tests

run:
	uvicorn rag_compliance.serve:app --reload --port 8000

docker:
	docker build -t rag-compliance-assistant .

docker-up:
	docker compose up --build

clean:
	rm -rf .pytest_cache .ruff_cache eval/results.json
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
