<div align="center">

<img src="docs/screenshots/social-preview.png" alt="VeriFact AI — Fake News Detection, AI Image Forensics (ELA) and Bilingual Fact Verification Platform" width="100%" />

# 🛡️ VeriFact AI — Fake News Detection & AI Image Forensics

### Bilingual (English & Bangla) Fake News Detector, Error Level Analysis (ELA) Forensics, AI-Generated Image Checker & Evidence-First Fact Verification Platform

[![Live Demo](https://img.shields.io/badge/Live%20Demo-verify--fact--ai.vercel.app-0F172A?style=for-the-badge&logo=vercel&logoColor=white)](https://verify-fact-ai.vercel.app)
[![API Docs](https://img.shields.io/badge/Swagger%20API-Render%20Live-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://verifact-ai-1n26.onrender.com/docs)
[![License: MIT](https://img.shields.io/badge/License-MIT-22C55E?style=for-the-badge)](LICENSE)

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4%2B-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX-MobileNetV3%20CNN-005CED?logo=onnx&logoColor=white)](https://onnxruntime.ai/)
[![GitHub Stars](https://img.shields.io/github/stars/dweenmd/Fake-News-Detection-and-Image-Detection?style=social)](https://github.com/dweenmd/Fake-News-Detection-and-Image-Detection/stargazers)
[![GitHub Forks](https://img.shields.io/github/forks/dweenmd/Fake-News-Detection-and-Image-Detection?style=social)](https://github.com/dweenmd/Fake-News-Detection-and-Image-Detection/network/members)

**[Try Live App](https://verify-fact-ai.vercel.app)** · **[Explore API Docs](https://verifact-ai-1n26.onrender.com/docs)** · **[Screenshots](#-screenshots)** · **[Architecture](#-system-architecture)** · **[Quick Start](#-local-installation--setup)**

</div>

---

**VeriFact AI** is a full-stack, open-source **Fake News Detection**, **AI Image Detection**, and **Multimodal Fact Verification** platform supporting both **English** and **Bangla (বাংলা)**.

Unlike black-box classifiers that guess on unseen headlines, VeriFact AI enforces an **Evidence-First Verdict Policy**: it combines leakage-free **TF-IDF + LogisticRegression** models, concurrent **live news & fact-check retrieval**, **AI evidence synthesis**, **Error Level Analysis (ELA)** heatmaps, **MobileNetV3 ONNX / Vision Transformer AI-image detection**, **C2PA & EXIF metadata forensics**, and **perceptual hash (`dHash`) reverse-image matching** to produce transparent, auditable verdicts (`SUPPORTED`, `MISLEADING`, `FALSE`, `UNVERIFIED`).

---

## 📑 Table of Contents

- [Live Demo](#-live-demo)
- [Screenshots](#-screenshots)
- [Key Capabilities](#-key-capabilities)
- [Model Benchmarks & Datasets](#-model-benchmarks--datasets)
- [System Architecture](#-system-architecture)
- [Repository Structure](#-repository-structure)
- [Local Installation & Setup](#-local-installation--setup)
- [Pre-Trained Models, Datasets & Training](#-pre-trained-models-datasets--training)
- [Running Locally](#-running-locally)
- [Cloud Deployment (Render + Hugging Face Hub + Vercel)](#-cloud-deployment-render--hugging-face-hub--vercel)
- [REST API Reference](#-rest-api-reference)
- [Testing & Diagnostics](#-testing--diagnostics)
- [Security Practices](#-security-practices)
- [License](#-license)

---

## 🌐 Live Demo

- **Web App (Vercel):** [https://verify-fact-ai.vercel.app](https://verify-fact-ai.vercel.app)
- **Backend API & Swagger UI (Render):** [https://verifact-ai-1n26.onrender.com/docs](https://verifact-ai-1n26.onrender.com/docs)
- **Health Endpoint:** [https://verifact-ai-1n26.onrender.com/health](https://verifact-ai-1n26.onrender.com/health)

> **Tip:** Open the Live Demo and try the built-in **Demo Samples** across all 4 verdict categories (**Real**, **Fake**, **Misleading**, **Unverified**) in both **English** and **Bangla**, as well as **Article URL** and **Image Forensics (ELA + AI-Generated)** presets. *(Render free-tier instances sleep after inactivity and wake up in ~30–50 seconds on the first request.)*

---

## 📸 Screenshots

### Light & Dark Mode Dashboard (English & Bangla Verification)

| Light Mode Dashboard | Dark Mode Dashboard |
| :---: | :---: |
| ![VeriFact AI Light Mode Dashboard — Bilingual Fake News Detection and Image Forensics UI](docs/screenshots/dashboard-light.png) | ![VeriFact AI Dark Mode Dashboard — English and Bangla Claim Verification UI](docs/screenshots/dashboard-dark.png) |

### Evidence-Grounded Text Claim Verification

![VeriFact AI Live Text Fact-Checking Result showing Supported verdict, confidence score, AI key insights, and corroborating news sources](docs/screenshots/text-verification-result.png)

### Image Forensics — Error Level Analysis (ELA), AI-Image Detection & Reverse Search

![VeriFact AI Image Forensics Report showing original image alongside Error Level Analysis ELA heatmap, 100% AI-Generated classification, dHash, and web matches](docs/screenshots/image-forensics-ela.png)

---

## 🔬 Key Capabilities

1. **Bilingual Fake News Detection (English & Bangla):**
   - Automatic Unicode script detection (`detect_language`) with Bangla normalization routes claims to leakage-free, headline-augmented English or Bangla TF-IDF + LogisticRegression pipelines with stylometric, ALL-CAPS, and clickbait explainability signals.
2. **Evidence-First Fact Verification Policy:**
   - Local ML acts strictly as a stylistic/linguistic signal; claims lacking retrieved corroborating or contradicting evidence return **`UNVERIFIED`** rather than overconfident `SUPPORTED` or `FALSE` guesses.
   - Multi-claim journalistic query expansion and real news publisher/domain extraction (resolving redirect URLs to original outlets).
3. **Multi-Layer Image Forensics & AI-Image Detection:**
   - **Error Level Analysis (ELA):** Computes JPEG recompression residuals (`ela_mean`, `ela_std`, `ela_max`, `high_error_ratio`) plus edge/saturation statistics (capped to 1280px for low-memory cloud execution) and renders a visual ELA heatmap.
   - **AI-Generated Image Detection:** Layered pipeline combining **C2PA / EXIF / PNG generator metadata inspection** (Midjourney, DALL-E, Stable Diffusion, ComfyUI, Adobe Firefly, Google SynthID/Imagen, Flux, etc.), local **MobileNetV3 ONNX CNN (`image_cnn.onnx`)**, Hugging Face Vision Transformer (`Ateeqq/ai-vs-human-image-detector`), and Gemini Vision fallback.
   - **Origin & Recycled Media Checks:** Perceptual hashing (`dHash`) for local archive duplicate detection plus reverse-image web matching.
4. **Hybrid Ground-Truth Retrieval & AI Reasoning:**
   - Cross-references claims against local verified archives (`True.csv`, `Authentic-48K.csv`) when enabled, alongside concurrent live search (**Google News RSS**, **DuckDuckGo**, **Google Fact Check API**) and evidence-grounded **Gemini LLM synthesis** (`gemini-3.1-flash-lite` with automatic model fallbacks).
5. **SSRF-Protected Article URL Scraping & Satire Detection:**
   - Sanitizes submitted URLs, blocks loopback/private/cloud-metadata IP ranges before scraping via `trafilatura`, prevents self-domain corroboration, and flags known satire portals.
6. **Production-Ready UI & Cloud Efficiency:**
   - Responsive **Light & Dark Mode** dashboard with browser `localStorage` verification history (`STATELESS_STORAGE=true`), memory-tuned for Render Free 512 MB instances.

---

## 📊 Model Benchmarks & Datasets

### Deduplicated Training Corpora

| Corpus | Verified / Authentic | Fake / AI-Generated | Total | Primary Sources |
| :--- | ---: | ---: | ---: | :--- |
| **English Text** | 73,771 | 47,092 | **120,863** | ISOT, WELFake, HuggingFace `GonzaloA/fake_news`, `Erfan-FakeNews-EN` |
| **Bangla Text (বাংলা)** | 49,209 | 9,737 | **58,946** | BanFakeNews 2.0, HuggingFace `Far121/bangla-fake-news` |
| **Image Forensics** | 600 | 600 | **1,200** | `Hemg/AI-Generated-vs-Real-Images-Datasets` (ELA + CNN features) |

### English Text Classifier Benchmark (ISOT Holdout)

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 | Train Time |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **LinearSVC (Balanced)** | **97.32%** | 97.05% | 97.36% | **97.20%** | 8.66s |
| **LogisticRegression (Balanced — Production)** | **96.05%** | 95.64% | 96.12% | **95.87%** | 4.16s |
| RandomForest (60 trees) | 92.52% | 91.96% | 92.42% | 92.18% | 19.04s |
| MultinomialNB | 89.62% | 88.84% | 89.86% | 89.24% | 0.25s |

> *Production uses calibrated **LogisticRegression (Balanced)** for reliable probability estimates, fast inference, and compact memory footprint (~2 MB per model).*

---

## 🏛️ System Architecture

```mermaid
flowchart TD
    Client([Vercel Web UI / Browser Dashboard / API Client])

    subgraph Gateway & API Layer
        Client -->|HTTPS / JSON / Multipart| FastAPIGateway[FastAPI Gateway: app.main]
        FastAPIGateway --> VerifyRouter[Verification API: /api/verify/* & /api/history]
        FastAPIGateway --> V1Router[V1 API: /api/v1/*]
        FastAPIGateway --> StaticUI[Mounted UI: /ui]
    end

    subgraph Orchestration & Services Layer
        VerifyRouter --> Orchestrator[VerificationOrchestrator: app.services.verifier]
        Orchestrator --> Scraper[ScraperService + SSRF Guard]
        Orchestrator --> Classifier[ClassifierService: EN & BN ML]
        Orchestrator --> Retriever[RetrieverService: Local TF-IDF + Live Search]
        Orchestrator --> ImageDet[ImageDetectorService: ELA + 9-Feature ML]
        Orchestrator --> AIImg[AIImageDetectorService: C2PA/EXIF + ONNX CNN + ViT + Vision]
        Orchestrator --> RevImg[ReverseImageService + dHash]
        Orchestrator --> FactCheck[FactCheckService: Google Fact Check + RSS]
        Orchestrator --> LLM[LLMSynthesizerService: Gemini Evidence Reasoning]
    end

    subgraph Storage & Model Artifacts
        Classifier --> Models[(models/*.joblib & image_cnn.onnx via HF Hub)]
        ImageDet --> Models
        AIImg --> Models
        Retriever --> DataDir[(data/: Verified CSVs & Live Web)]
        Orchestrator --> DB[(SQLite History / Browser LocalStorage)]
    end
```

---

## 📁 Repository Structure

```text
Fake-News-Detection-and-Image-Detection/
│
├── app/                                 # FastAPI Backend Application (v2.2.0)
│   ├── main.py                          # App entrypoint, CORS, HEAD /health, /ui mount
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
│       ├── image_detector.py            # ELA heatmap + 9-feature image forensics classifier
│       ├── ai_image_detector.py         # EXIF/C2PA + MobileNetV3 ONNX + HF ViT + Gemini Vision
│       ├── reverse_image.py             # Perceptual hash (dHash) & reverse image search
│       ├── retriever.py                 # Local TF-IDF retrieval + concurrent live search
│       ├── fact_check.py                # Google Fact Check API & News RSS corroboration
│       ├── llm_synthesizer.py           # Evidence-grounded Gemini reasoning & summary
│       ├── nli_verifier.py              # Optional ONNX INT8 NLI claim-vs-evidence verifier
│       ├── scraper.py                   # SSRF-safe Trafilatura article extractor
│       ├── video_verifier.py            # Video keyframe extraction helper
│       ├── database.py                  # SQLite verification history store
│       ├── verifier.py                  # Multimodal verification orchestrator
│       └── container.py                 # Thread-safe singleton service container
│
├── frontend/                            # Standalone Static Frontend (Vercel-deployed)
│   ├── index.html                       # Light/Dark SPA UI + SEO/OG/JSON-LD metadata
│   ├── robots.txt                       # Search engine crawl rules
│   ├── sitemap.xml                      # XML sitemap for indexing
│   ├── assets/                          # Sample images, backgrounds & og-preview.png
│   ├── css/styles.css                   # Responsive Light/Dark design system
│   └── js/
│       ├── config.js                    # Runtime API_BASE configuration
│       ├── api.js                       # Centralized API client
│       ├── app.js                       # SPA controller, demo presets & history
│       └── background-engine.js         # Dynamic frosted background engine
│
├── docs/screenshots/                    # High-res app screenshots & social preview banner
├── models/                              # Bundled pre-trained inference models (~14 MB total)
│   ├── fake_news_model.joblib           # English TF-IDF + LogisticRegression classifier
│   ├── fake_news_model_bn.joblib        # Bangla TF-IDF + LogisticRegression classifier
│   ├── image_forensics_model.joblib     # 9-feature ELA image forensics classifier
│   └── image_cnn.onnx                   # MobileNetV3 ONNX AI-image detector
├── pipelines/                           # ML Training, Benchmarking & Evaluation Pipelines
│   ├── train_en.py                      # Leakage-free English TF-IDF + LogisticRegression
│   ├── train_bn.py                      # Leakage-free Bangla TF-IDF + LogisticRegression
│   ├── train_nli_colab.py               # Colab/Kaggle NLI fine-tuning & ONNX INT8 export
│   ├── compare_models.py                # Benchmark model comparison
│   ├── evaluate.py                      # Short-claim holdout evaluation
│   └── build_mega_dataset.py            # Multi-source dataset deduplication utilities
│
├── scripts/                             # Operational & Deployment Scripts
│   ├── hf_models.py                     # Upload/download .joblib & .onnx models via HF Hub
│   ├── check_system.py                  # System & artifact diagnostics
│   ├── collect_ela_dataset.py           # ELA image feature dataset builder
│   ├── train_image_model.py             # Image forensics model training
│   └── run_server.py                    # Local Uvicorn launcher
│
├── tests/                               # 33 Automated Unit & Integration Tests
│   ├── test_api_verification.py
│   ├── test_image_detector.py
│   ├── test_multimodal_factcheck.py
│   ├── test_schemas.py
│   └── test_security.py
│
├── project_reports/                     # Model comparison & dataset provenance reports
├── render.yaml                          # Render Free blueprint (512 MB RAM optimized)
├── Dockerfile                           # Production container (Docker / Cloud Run / HF)
├── .env.example                         # Environment variable template (no secrets)
├── LICENSE                              # MIT License
├── requirements.txt
└── run.py                               # Local dev entrypoint: python run.py
```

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
Copy `.env.example` to `.env` and fill in any optional API keys (`GEMINI_API_KEY`, `GOOGLE_FACTCHECK_API_KEY`, `SERPAPI_KEY`, `HF_TOKEN`). **Never commit `.env`.**

---

## 📦 Pre-Trained Models, Datasets & Training

All **4 compact production inference models (~14.1 MB total)** are bundled directly in `models/` (`fake_news_model.joblib`, `fake_news_model_bn.joblib`, `image_forensics_model.joblib`, `image_cnn.onnx`) so you can run `python run.py` immediately after cloning with zero extra downloads.

Large raw datasets (`*.csv`), training checkpoints (`*.pth`), and optional offline retriever caches (`data/*_retriever_cache.joblib`) are excluded from Git via `.gitignore` and can be synced via **Hugging Face Model Hub** (`scripts/hf_models.py`).

To train models locally from scratch, place training CSVs inside `data/`:

| File | Language | Description |
| :--- | :--- | :--- |
| `True.csv` | English | Verified authentic English articles (ISOT / Mega corpus) |
| `Fake.csv` | English | Misinformation English articles (ISOT / Mega corpus) |
| `Authentic-48K.csv` | Bangla | Verified authentic Bangla articles (BanFakeNews) |
| `Fake-1K.csv` | Bangla | Fact-checked false Bangla articles (BanFakeNews) |

Run training pipelines:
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

Or serve the standalone `frontend/` directory on port `3000`:
```bash
cd frontend
python -m http.server 3000
```

---

## ☁️ Cloud Deployment (Render + Hugging Face Hub + Vercel)

This architecture separates **Code (GitHub)**, **Model Weights (Hugging Face Hub)**, **ML Backend (Render Free Web Service)**, and **Static Frontend (Vercel)**.

### Step 1: Upload Trained Models to Hugging Face Hub
```powershell
$env:HF_TOKEN="hf_your_write_token"
python scripts/hf_models.py upload --repo dweenmd/verifact-models --private
```
Uploads `fake_news_model.joblib`, `fake_news_model_bn.joblib`, `image_forensics_model.joblib`, and `image_cnn.onnx`.

### Step 2: Deploy Backend to Render (using `render.yaml`)
1. In **Render → New → Blueprint** (or Web Service), connect this GitHub repo.
2. `render.yaml` automatically configures:
   - **Build Command:** `pip install -r requirements.txt && python scripts/hf_models.py download`
   - **Start Command:** `uvicorn app.main:app --host 0.0.0.0 --port $PORT --workers 1 --limit-concurrency 10`
   - **Health Check Path:** `/health`
   - **Memory Guards:** `MALLOC_ARENA_MAX=2`, single-threaded BLAS/OMP, `STATELESS_STORAGE=true`
3. Add secret environment variables in Render Dashboard: `HF_TOKEN`, `GEMINI_API_KEY`, `GOOGLE_FACTCHECK_API_KEY`, `SERPAPI_KEY`.

### Step 3: Deploy Frontend to Vercel
1. Set your Render backend URL in `frontend/js/config.js`:
   ```js
   window.VERIFACT_CONFIG = window.VERIFACT_CONFIG || {
     API_BASE: "https://verifact-ai-1n26.onrender.com",
   };
   ```
2. Import this GitHub repository in **Vercel** with **Root Directory** set to `frontend` and deploy.

---

## 📡 REST API Reference

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` / `HEAD` | `/health`, `/api/v1/health` | Service & model readiness status |
| `GET` | `/api/system/about` | Live engine diagnostics & active detector status |
| `POST` | `/api/verify/text` | Full multimodal English/Bangla text claim verification |
| `POST` | `/api/verify/url/preview` | SSRF-safe URL article extraction preview |
| `POST` | `/api/verify/url` | Full fact verification of a news article URL |
| `POST` | `/api/verify/image` | Image forensics (ELA + ML + ONNX/ViT AI check + EXIF + dHash) |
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

# Run all 33 automated unit & API integration tests
python -m unittest discover -s tests -v
```

---

## 🔒 Security Practices

- **No committed secrets:** `.env`, API keys, certificates, and local SQLite databases are strictly excluded in `.gitignore`.
- **Cloud secret management:** Store `GEMINI_API_KEY`, `SERPAPI_KEY`, `GOOGLE_FACTCHECK_API_KEY`, and `HF_TOKEN` solely in **Render Environment Variables** and **GitHub Actions Secrets**.
- **SSRF defense:** Every user-submitted URL is validated and resolved by `app/core/security.py` to block private, loopback, and cloud-metadata IP ranges before scraping.
- **Error sanitization:** External API errors redact query-string tokens/keys (`?key=***`) before logging or returning diagnostics.

---

## 🤝 Contributing

Contributions, issues, and feature requests are welcome! Feel free to open an issue or submit a Pull Request. If you find **VeriFact AI** useful for research, journalism, or ML learning, please consider giving this repository a ⭐ **Star**!

---

## 📄 License

Distributed under the [MIT License](LICENSE). Copyright © 2026 [Dween Mohammad](https://github.com/dweenmd).
