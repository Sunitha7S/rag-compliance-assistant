.PHONY: help install install-dense test test-nodeps eval ablation ablation-dense gate plot lint run docker docker-up clean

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

install-dense:
	pip install -e ".[dev,dense]"

test:
	pytest -q

test-nodeps:
	python tests/test_retrieval.py

eval:
	python -m eval.run_eval --provider hashing

ablation:
	python -m eval.run_eval --ablation --provider hashing

# The published numbers. Requires the `dense` extra; fails rather than falling
# back, so a lexical score can never be reported as a dense one.
ablation-dense:
	python -m eval.run_eval --ablation --provider local

gate:
	python -m eval.run_eval --gate --provider hashing

# Regenerate the committed benchmark chart from the dense results.
plot:
	python -m eval.plot_results eval/results_local_dense.json docs/images/retrieval-benchmark.svg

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
