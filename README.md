# 🛡️ Fake News Detection and Image Detection (VeriFact AI)

[![Python Version](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Framework](https://img.shields.io/badge/FastAPI-0.110%2B-009688.svg)](https://fastapi.tiangolo.com/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.4%2B-orange.svg)](https://scikit-learn.org/)
[![Image Forensics](https://img.shields.io/badge/Image%20Forensics-ELA%20%2B%20AI%20Check-purple.svg)]()
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A modular, full-stack bilingual (**English & Bangla**) **Fake News Detection, Image Forensics & Fact Verification Platform** (**VeriFact AI**). It combines FastAPI backend services, ML text classification pipelines, Error Level Analysis (ELA) + metadata/AI-image forensics, perceptual-hash reuse detection, hybrid ground-truth retrieval (local verified archives + live web search), and SSRF-protected article scraping.

---

## 📑 Table of Contents

- [System Architecture](#-system-architecture)
- [Repository Structure](#-repository-structure)
- [Key Capabilities](#-key-capabilities)
- [Local Installation & Setup](#-local-installation--setup)
- [Dataset Preparation & Training](#-dataset-preparation--training)
- [Running Locally](#-running-locally)
- [Cloud Deployment (Hugging Face + Vercel)](#-cloud-deployment-hugging-face--vercel)
- [REST API Reference](#-rest-api-reference)
- [Testing & Diagnostics](#-testing--diagnostics)
- [Security Practices](#-security-practices)
- [License](#-license)

---

## 🏛️ System Architecture

```mermaid
flowchart TD
    Client([Browser Dashboard / Vercel Frontend / API Client])

    subgraph Gateway & API Layer
        Client -->|HTTP / JSON / Multipart| FastAPIGateway[FastAPI Gateway: app.main]
        FastAPIGateway --> VerifyRouter[Verification API: /api/verify/* & /api/history]
        FastAPIGateway --> V1Router[V1 API: /api/v1/*]
        FastAPIGateway --> StaticUI[Mounted UI: /ui]
    end

    subgraph Orchestration & Services Layer
        VerifyRouter --> Orchestrator[VerificationOrchestrator: app.services.verifier]
        Orchestrator --> Scraper[ScraperService + SSRF Guard]
        Orchestrator --> Classifier[ClassifierService: EN & BN ML]
        Orchestrator --> Retriever[RetrieverService: Local TF-IDF + Live Search]
        Orchestrator --> ImageDet[ImageDetectorService: ELA + ML]
        Orchestrator --> AIImg[AIImageDetectorService]
        Orchestrator --> RevImg[ReverseImageService + pHash]
        Orchestrator --> FactCheck[FactCheckService]
        Orchestrator --> LLM[LLMSynthesizerService]
    end

    subgraph Storage & Model Artifacts
        Classifier --> Models[(models/*.joblib via HF Hub)]
        ImageDet --> Models
        Retriever --> DataDir[(data/: Verified CSVs & Caches)]
        Orchestrator --> DB[(data/verifact.db: SQLite History)]
    end
```

---

## 📁 Repository Structure

```text
Fake-News-Detection-and-Image-Detection/
│
├── app/                                 # FastAPI Backend Application
│   ├── main.py                          # App entrypoint, CORS, /ui static mount
│   ├── api/
│   │   ├── verify_router.py             # /api/verify/*, /api/history, /api/uploads/*, /api/system/about
│   │   └── v1/
│   │       ├── router.py                # /api/v1 router
│   │       └── endpoints/               # /predict, /predict-image, /health
│   ├── core/
│   │   ├── config.py                    # Environment settings & artifact paths
│   │   └── security.py                  # SSRF protection & URL sanitization
│   ├── schemas/
│   │   └── news.py                      # Pydantic request/response schemas
│   └── services/
│       ├── classifier.py                # EN & BN text ML inference + explainability
│       ├── image_detector.py            # ELA + 9-feature image forensics classifier
│       ├── ai_image_detector.py         # Metadata & optional HF AI-image detector
│       ├── reverse_image.py             # Perceptual hash & reverse image checks
│       ├── retriever.py                 # Local TF-IDF retrieval + live search fallback
│       ├── fact_check.py                # Google Fact Check & RSS corroboration
│       ├── llm_synthesizer.py           # Optional Gemini evidence reasoning & summary
│       ├── nli_verifier.py              # Optional ONNX INT8 NLI claim-vs-evidence verifier
│       ├── scraper.py                   # Trafilatura article extractor
│       ├── video_verifier.py            # Keyframe extraction helper
│       ├── database.py                  # SQLite verification history store
│       ├── verifier.py                  # Multimodal verification orchestrator
│       └── container.py                 # Thread-safe singleton service container
│
├── frontend/                            # Standalone Static Frontend (Vercel-ready)
│   ├── index.html                       # Dashboard UI (Text, URL, Image, History)
│   ├── css/styles.css
│   └── js/
│       ├── config.js                    # Runtime API_BASE configuration for deployment
│       ├── api.js                       # Centralized API client
│       ├── app.js                       # UI interactions & rendering
│       └── background-engine.js
│
├── pipelines/                           # ML Training & Evaluation Pipelines
│   ├── train_en.py                      # Leakage-free English TF-IDF + LogisticRegression
│   ├── train_bn.py                      # Leakage-free Bangla TF-IDF + LogisticRegression
│   ├── train_nli_colab.py               # Colab/Kaggle NLI fine-tuning & ONNX INT8 export
│   ├── compare_models.py                # Benchmark model comparison
│   ├── evaluate.py                      # Short-claim holdout evaluation (data/eval_claims.json)
│   └── build_mega_dataset.py            # Dataset aggregation utilities
│
├── scripts/                             # Operational & Deployment Scripts
│   ├── hf_models.py                     # Upload/download models & caches via Hugging Face Hub
│   ├── check_system.py                  # System & artifact diagnostics
│   ├── collect_ela_dataset.py           # ELA image feature dataset builder
│   ├── train_image_model.py             # Image forensics model training
│   └── run_server.py                    # Server launcher
│
├── tests/                               # Automated Unit & Integration Tests
│   ├── test_api_verification.py
│   ├── test_image_detector.py
│   ├── test_multimodal_factcheck.py
│   ├── test_schemas.py
│   └── test_security.py
│
├── .github/workflows/
│   └── sync-hf-space.yml                # Auto-sync main branch to Hugging Face Space
├── Dockerfile                           # Production container (HF Spaces / Docker hosts)
├── .dockerignore
├── .env.example                         # Environment variable template (no secrets)
├── .gitignore                           # Excludes .env, keys, DBs, CSVs, .joblib weights
├── requirements.txt
└── run.py                               # Local dev entrypoint: python run.py
```

---

## 🔬 Key Capabilities

1. **Bilingual Text Fake News Detection (EN & BN):**
   - Automatic script detection (`detect_language`) routes claims to leakage-free, headline-augmented English or Bangla TF-IDF + LogisticRegression pipelines with stylometric/clickbait pattern explainability.
2. **Evidence-First Verdict Policy:**
   - Local ML acts strictly as a stylistic signal; claims without retrieved corroborating or contradicting evidence return `UNVERIFIED` rather than overconfident `SUPPORTED`/`FALSE` guesses.
3. **Image Forensics & AI-Image Checks:**
   - Computes Error Level Analysis (ELA) residuals (`ela_mean`, `ela_std`, `ela_max`, `high_error_ratio`) plus edge/saturation statistics, EXIF editing-software signatures, perceptual hash (`dHash`) reuse matching, and deep-learning AI-image classification (HF ViT / Vision API).
4. **Hybrid Ground-Truth Retrieval & Fact-Checking:**
   - Cross-references claims against cached verified archives (`True.csv`, `Authentic-48K.csv`) when present, alongside concurrent live search (Google News RSS, DuckDuckGo, Google Fact Check API) and LLM evidence-grounded reasoning (`gemini-3.1-flash-lite` with fallbacks).
5. **SSRF-Protected URL Scraping & Satire Portal Detection:**
   - Sanitizes submitted URLs, blocks loopback/private/cloud-metadata IP ranges before scraping with `trafilatura`, excludes self-domain corroboration, and flags known satire domains.

---

## 🛠️ Local Installation & Setup

### 1. Clone the Repository
```bash
git clone https://github.com/dweenmd/Fake-News-Detection-and-Image-Detection.git
cd Fake-News-Detection-and-Image-Detection
```

### 2. Create & Activate Virtual Environment
```powershell
# Windows (PowerShell)
python -m venv venv
.\venv\Scripts\Activate.ps1
```
```bash
# Linux / macOS
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies & Configure Environment
```bash
pip install --upgrade pip
pip install -r requirements.txt
```
Copy `.env.example` to `.env` and fill in any optional API keys locally (never commit `.env`).

---

## 📦 Dataset Preparation & Training

Trained model weights (`*.joblib`) and datasets (`*.csv`) are excluded from Git via `.gitignore` because they exceed GitHub's 100 MB file limit.

Place training CSVs inside `data/`:

| File | Language | Description |
|---|---|---|
| `True.csv` | English | Verified authentic English articles (ISOT) |
| `Fake.csv` | English | Misinformation English articles (ISOT) |
| `Authentic-48K.csv` | Bangla | Verified authentic Bangla articles (BanFakeNews) |
| `Fake-1K.csv` | Bangla | Fact-checked false Bangla articles (BanFakeNews) |

Run training pipelines when updating models:
```bash
python pipelines/train_en.py
python pipelines/train_bn.py
python scripts/train_image_model.py
```

---

## 🚀 Running Locally

```bash
python run.py
```

- **Frontend UI (served by FastAPI):** `http://127.0.0.1:8000/ui`
- **Swagger API Docs:** `http://127.0.0.1:8000/docs`
- **Health Check:** `http://127.0.0.1:8000/health`

Alternatively, serve `frontend/` separately on port `3000`:
```bash
cd frontend
python -m http.server 3000
```

---

## ☁️ Cloud Deployment (Render Free + Hugging Face Hub + Vercel)

This project separates **Code (GitHub)**, **Trained Models (Hugging Face Model Hub)**, **ML Backend (Render Free Web Service, no Docker needed)**, and **Static Frontend (Vercel)**.

### Step 1: Upload Trained Models to Hugging Face Hub
Create a **Write** token at Hugging Face Settings, then upload from your local machine:
```powershell
$env:HF_TOKEN="hf_your_write_token"
python scripts/hf_models.py upload --repo dweenmd/verifact-models --private
```
*(Add `--include-data` only if deploying on a host with >= 2 GB RAM; omit it for Render Free 512 MB so live web search is used.)*

### Step 2: Deploy Backend to Render (Python 3 — No Docker Needed)
1. In **Render → New → Web Service** (or **Blueprint** using `render.yaml`), connect your GitHub repository and select **Language: Python 3** (free plan):
   - **Build Command:** `pip install -r requirements.txt && python scripts/hf_models.py download`
   - **Start Command:** `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
   - **Health Check Path:** `/health`
2. Add **Environment Variables**:
   - `PYTHON_VERSION` = `3.12.10`
   - `HF_MODEL_REPO` = `dweenmd/verifact-models`
   - `HF_TOKEN` = your Hugging Face token (required since the model repo is private)
   - `HF_DOWNLOAD_DATASETS` = `false`
   - `ENABLE_HF_AI_IMAGE_DETECTOR` = `false`
   - Optional API keys from `.env.example` (`GEMINI_API_KEY`, `GOOGLE_FACTCHECK_API_KEY`, `SERPAPI_KEY`)

*(Note: A `Dockerfile` is also included for Docker-based hosts such as Google Cloud Run, Railway, or a VPS.)*

### Step 3: Deploy Frontend to Vercel
1. Set your Render backend URL in `frontend/js/config.js`:
   ```js
   window.VERIFACT_CONFIG = {
     API_BASE: "https://<your-render-service>.onrender.com",
   };
   ```
2. Import the GitHub repository in **Vercel** with **Root Directory** set to `frontend` and deploy.

---

## 📡 REST API Reference

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health`, `/api/v1/health` | Service & model readiness status |
| `POST` | `/api/verify/text` | Full multimodal text claim verification |
| `POST` | `/api/verify/url/preview` | SSRF-safe URL article extraction preview |
| `POST` | `/api/verify/url` | Full verification of a news URL |
| `POST` | `/api/verify/image` | Image forensics (ELA + ML + metadata + pHash) |
| `POST` | `/api/verify/video` | Video keyframe verification |
| `GET` | `/api/history` | List persisted verification history |
| `GET` / `DELETE` | `/api/history/{id}` | Retrieve or delete a verification record |
| `GET` | `/api/uploads/{filename}` | Serve generated ELA / uploaded preview images |
| `POST` | `/predict`, `/api/v1/predict` | Direct text ML classification + retrieval |
| `POST` | `/predict-image`, `/api/v1/predict-image` | Direct image ELA ML prediction |

---

## 🧪 Testing & Diagnostics

```bash
# Check local datasets, models, modules, and API configuration
python scripts/check_system.py

# Evaluate EN & BN models on short-claim holdout benchmark
python pipelines/evaluate.py

# Run automated unit & API tests
python -m unittest discover -s tests -v
```

---

## 🔒 Security Practices

- **Never commit `.env`, API keys, certificates, or SQLite databases** — all are excluded in `.gitignore`.
- Store third-party API keys (`GEMINI_API_KEY`, `SERPAPI_KEY`, `GOOGLE_FACTCHECK_API_KEY`, `HF_TOKEN`) strictly in **Hugging Face Space Secrets** and **GitHub Actions Secrets**.
- All user-submitted URLs pass through `app/core/security.py` SSRF checks before server-side fetching.

---

## 📄 License

Distributed under the [MIT License](LICENSE).
