.PHONY: install dataset smoke-dataset train smoke-train evaluate test lint serve docker-build docker-run

install:
	pip install -r requirements-dev.txt
	pip install -e .

dataset:
	python -m docanomaly.data.build_dataset

smoke-dataset:
	python -m docanomaly.data.build_dataset --limit 30 --image-size 128

train:
	python -m docanomaly.train --epochs 4

smoke-train:
	python -m docanomaly.train --epochs 1 --batch-size 8 --image-size 128

evaluate:
	python -m docanomaly.evaluate

test:
	pytest -v

lint:
	ruff check src tests

serve:
	uvicorn api.main:app --reload --app-dir src

docker-build:
	docker build -t docanomaly-api .

docker-run:
	docker run -p 8000:8000 docanomaly-api
