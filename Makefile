.PHONY: install data test lint eval ragas serve mcp docker

install:
	pip install -e ".[anthropic,openai,mcp,dev]"

data:
	nbagent generate-data

test:
	pytest --cov=nbagent --cov-report=term-missing

lint:
	ruff check src tests eval
	ruff format --check src tests eval

eval:
	nbagent eval --out eval/results/latest.json

ragas:
	python eval/ragas_eval.py eval/results/latest.json

serve:
	nbagent serve

mcp:
	nbagent mcp

docker:
	docker build -t nbagent .
	docker run --rm -p 8000:8000 --env-file .env nbagent
