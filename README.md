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
│       ├── llm_synthesizer.py           # Optional Gemini evidence summary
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
│   ├── train_en.py                      # English ISOT TF-IDF + LogisticRegression
│   ├── train_bn.py                      # Bangla BanFakeNews Word+Char FeatureUnion
│   ├── compare_models.py                # Benchmark model comparison
│   ├── evaluate.py                      # Validation metrics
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
   - Automatic script detection (`detect_language`) routes claims to English (ISOT-trained) or Bangla (BanFakeNews Word+Char `FeatureUnion`) pipelines with stylometric/clickbait pattern explainability.
2. **Image Forensics & AI-Image Checks:**
   - Computes Error Level Analysis (ELA) residuals (`ela_mean`, `ela_std`, `ela_max`, `high_error_ratio`) plus edge/saturation statistics, EXIF editing-software signatures, perceptual hash (`pHash`) reuse matching, and optional Hugging Face AI-image classification.
3. **Hybrid Ground-Truth Retrieval & Fact-Checking:**
   - Cross-references claims against cached verified archives (`True.csv`, `Authentic-48K.csv`) when present, with graceful fallback to live web search (DuckDuckGo / Google News RSS / optional Google Fact Check API).
4. **SSRF-Protected URL Scraping:**
   - Sanitizes submitted URLs and blocks loopback, private, and cloud-metadata IP ranges before scraping with `trafilatura`.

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

## ☁️ Cloud Deployment (Google Cloud Run + Hugging Face Hub + Vercel)

This project separates **Code (GitHub)**, **Large Models/Datasets (Hugging Face Model Hub)**, **ML Backend (Google Cloud Run)**, and **Static Frontend (Vercel)**.

### Step 1: Upload Trained Models (and Optional Datasets) to Hugging Face Hub
Create a **Write** token at Hugging Face Settings, then upload from your local machine:
```powershell
$env:HF_TOKEN="hf_your_write_token"
python scripts/hf_models.py upload --repo <hf-username>/verifact-models --private --include-data
```
*(Omit `--include-data` for a lightweight deployment using models + live web search only.)*

### Step 2: Deploy Backend to Google Cloud Run
1. In **Google Cloud Console → Cloud Run → Create Service**, choose **Continuously deploy from a repository** and connect your GitHub repository using the root **`Dockerfile`** (or deploy via Cloud Shell with `gcloud run deploy`).
2. Configure container resources & scaling:
   - **Memory:** `2 GiB` (or `4 GiB` if `HF_DOWNLOAD_DATASETS=true`)
   - **CPU:** `1` or `2` vCPU
   - **Min instances:** `0` (stays free when idle), **Max instances:** `1`
   - **Authentication:** Allow unauthenticated invocations (for public web access)
3. Add **Environment Variables / Secrets**:
   - `HF_MODEL_REPO` = `<hf-username>/verifact-models`
   - `HF_TOKEN` = your Hugging Face token (required if your model repo is private)
   - `HF_DOWNLOAD_DATASETS` = `true` (or `false` for fast cold starts + live web search)
   - Optional API keys from `.env.example` (`GEMINI_API_KEY`, `GOOGLE_FACTCHECK_API_KEY`, `SERPAPI_KEY`)

### Step 3: Deploy Frontend to Vercel
1. Set your Cloud Run service URL in `frontend/js/config.js`:
   ```js
   window.VERIFACT_CONFIG = {
     API_BASE: "https://<your-cloud-run-service>.run.app",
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
# Check local datasets, models, and modules
python check.py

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
