# Support Ticket Triage API

An end-to-end ML service: train a text classifier on support tickets, evaluate it, and serve predictions over a FastAPI REST API with input validation and a human-review flag for low-confidence results.

**Pipeline:** text cleaning (lowercase, strip URLs / emails / long numbers) -> TF-IDF (1-2 grams) -> Logistic Regression -> category, confidence, priority (rule-based urgency keywords), `needs_review` when confidence < 0.5.

## Run
```bash
pip install -r requirements.txt
python -m triage.train                      # trains on synthetic data, writes models/
python -m triage.train --csv my_tickets.csv # or your own data: columns text,label
uvicorn triage.api:app --reload
```
```bash
curl -X POST localhost:8000/predict -H 'content-type: application/json' \
  -d '{"text":"I was charged twice, please refund"}'
```
```json
{"category":"billing","confidence":0.8,"priority":"normal","needs_review":false,"scores":{"...":0}}
```

| Endpoint | Purpose |
|---|---|
| `GET /health` | liveness + whether a model is loaded |
| `POST /predict` | classify one ticket (max 2000 chars, non-blank) |
| `POST /predict/batch` | classify 1-50 tickets |
| `GET /model/info` | classes and held-out accuracy |

If no model has been trained the prediction endpoints return `503` with a helpful message.

## Tests
```bash
pytest -q   # 45 tests: text cleaning, data generator, model quality and round-trip, API validation, training CLI
```

## Honest note on the data
The bundled dataset is **synthetic** (template-generated), so accuracy is near 100% and says little about real-world performance. It exists so the project runs with zero downloads. The `--csv` option lets you train on real tickets (for example a public support-ticket dataset) and the same tests and API apply.
