.PHONY: install test train ingest api dashboard report docker

install:
	python -m pip install --upgrade pip
	python -m pip install -r quant_risk_os/requirements.txt

test:
	cd quant_risk_os && pytest app/tests -q --tb=short

ingest:
	cd quant_risk_os && python scripts/ingest_real_data.py

train:
	cd quant_risk_os && python scripts/train_all.py

report:
	cd quant_risk_os && python scripts/benchmark_report.py

api:
	cd quant_risk_os && uvicorn app.main:app --reload --port 8000

dashboard:
	cd quant_risk_os/frontend && npm install && npm run dev

docker:
	docker compose up --build
