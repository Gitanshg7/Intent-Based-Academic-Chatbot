# Intent-Based Academic Chatbot

> Production-grade, research-ready ML system for classifying student queries into academic/administrative intents.

## System Architecture

```
intent_chatbot/
├── data/                    # Dataset (10 intents × 100+ examples)
├── configs/                 # YAML configuration
├── responses/               # JSON response templates
├── models/                  # Saved model artifacts & registry
├── experiments/             # Experiment outputs, CSVs, plots
├── logs/                    # Structured JSON logs
├── src/                     # Core ML source code
│   ├── preprocessing.py     # Configurable text preprocessing pipeline
│   ├── dataset_builder.py   # Dataset loading, splitting, augmentation
│   ├── vectorizers.py       # TF-IDF & BERT vectorizers
│   ├── models.py            # 3 ML pipelines (LR, SVM, BERT+LR)
│   ├── trainer.py           # Training orchestrator with CV
│   ├── evaluator.py         # Metrics, plots, error analysis
│   ├── predictor.py         # Inference engine with caching
│   ├── response_engine.py   # Response mapping & templates
│   ├── confidence.py        # Confidence thresholds & unknown handling
│   ├── calibration.py       # Temperature scaling & ECE
│   ├── metrics.py           # Metric computation functions
│   ├── logger.py            # Structured JSON logging
│   └── utils.py             # Config, timing, registry utilities
├── api/                     # FastAPI REST API
│   ├── app.py               # 5 endpoints with middleware
│   └── schemas.py           # Pydantic request/response models
├── frontend/                # Chat UI (HTML/CSS/JS)
├── tests/                   # Unit & integration tests
├── train.py                 # Training entrypoint
├── run_experiments.py       # Experiment runner (all pipelines)
├── cli.py                   # Unified CLI
├── requirements.txt         # Python dependencies
└── README.md                # This file
```

## Quick Start

### 1. Install Dependencies

```bash
cd intent_chatbot
pip install -r requirements.txt
```

### 2. Train a Model

```bash
# Train TF-IDF + Logistic Regression (fastest)
python train.py --pipeline tfidf_lr

# Train TF-IDF + SVM
python train.py --pipeline tfidf_svm

# Train BERT + Logistic Regression (requires GPU recommended)
python train.py --pipeline bert_lr
```

### 3. Start the API

```bash
python cli.py serve
# Server starts at http://localhost:8000
```

### 4. Open the Frontend

Open `frontend/index.html` in your browser. It connects to the API at `localhost:8000`.

### 5. Test via cURL

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"query": "What courses are available?"}'
```

**Example Response:**
```json
{
  "query": "What courses are available?",
  "predicted_intent": "course_info",
  "confidence": 0.9523,
  "is_unknown": false,
  "response": "We offer a wide range of undergraduate and postgraduate courses...",
  "top_predictions": [
    {"intent": "course_info", "confidence": 0.9523},
    {"intent": "admission", "confidence": 0.0234},
    {"intent": "exam_schedule", "confidence": 0.0102}
  ],
  "latency_ms": 3.42,
  "pipeline": "tfidf_lr",
  "from_cache": false
}
```

## Model Pipelines

| Pipeline | Vectorizer | Classifier | Strengths |
|----------|-----------|------------|-----------|
| `tfidf_lr` | TF-IDF (5000 features) | Logistic Regression | Fast training, good baseline |
| `tfidf_svm` | TF-IDF (5000 features) | Linear SVM (calibrated) | Strong linear separation |
| `bert_lr` | BERT (all-MiniLM-L6-v2) | Logistic Regression | Semantic understanding |

## Run Experiments

```bash
# Run all 3 pipelines with full evaluation
python run_experiments.py

# Run specific pipelines
python run_experiments.py --pipelines tfidf_lr tfidf_svm
```

**Outputs** (in `experiments/`):
- `experiment_results.csv` — comparison table
- `pipeline_comparison.png` — grouped bar chart
- `confusion_matrix_*.png` — per-pipeline confusion matrices
- `per_class_f1_*.png` — per-class F1 scores
- `reliability_*.png` — calibration diagrams
- `latency_comparison.png` — inference latency comparison
- `error_analysis.json` — misclassified examples with details
- `experiment_report.json` — full JSON report

## CLI Commands

```bash
python cli.py train --pipeline tfidf_lr          # Train a pipeline
python cli.py predict "What is the fee?" -v       # Single prediction
python cli.py evaluate --pipeline tfidf_lr        # Evaluate on test set
python cli.py batch --input queries.txt           # Batch prediction
python cli.py serve --port 8000 --reload          # Start API server
python cli.py info                                # Dataset & model info
```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/chat` | Classify query → intent + response |
| `GET` | `/health` | Health check with model status |
| `GET` | `/metrics` | Runtime metrics (requests, latency, cache) |
| `POST` | `/batch` | Batch classification (up to 100 queries) |
| `GET` | `/intents` | List all supported intents |

## Configuration

All settings are in `configs/config.yaml`:
- **Preprocessing**: toggle lowercasing, stopwords, lemmatization, n-grams
- **Models**: hyperparameters for each pipeline
- **Confidence**: threshold, temperature scaling
- **API**: host, port, rate limit, CORS
- **Logging**: level, rotation, sanitization

## Dataset

**10 Intents** with 100+ examples each:
`greeting`, `course_info`, `admission`, `fee_structure`, `scholarship`, `exam_schedule`, `library`, `hostel`, `placement`, `farewell`

Examples include: short queries, long queries, slang, typos, paraphrases, mixed-case, noise tokens.

## Running Tests

```bash
cd intent_chatbot
python -m pytest tests/ -v
```

## Production Features

- ✅ Confidence thresholds with unknown intent fallback
- ✅ Temperature-scaled calibration (ECE evaluation)
- ✅ LRU prediction caching
- ✅ Rate limiting (60 req/min)
- ✅ Structured JSON logging with PII sanitization
- ✅ Input length validation (max 512 chars)
- ✅ Model versioning & registry
- ✅ Hot-reloadable response templates
- ✅ Cross-validation (5-fold)
- ✅ Error analysis with confused pair identification
