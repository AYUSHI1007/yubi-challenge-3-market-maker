.PHONY: run test bench docker-build docker-run

run:
	python -m src.main

test:
	python -m unittest discover -s tests -v

bench:
	python -m src.main --episodes 10 --steps 2000

docker-build:
	docker build -t yubi-mm-agent .

docker-run:
	docker build -t yubi-mm-agent . && docker run --rm yubi-mm-agent
