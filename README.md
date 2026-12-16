# VoxSync-Forensics

**Système d'analyse forensique multimodal (Audio + Vidéo) pour la détection de deepfakes "Talking Head" avec explicabilité Grad-CAM, export ONNX, suivi MLflow, API FastAPI Dockerisée et Dashboard React/Vite.**

---

## 1. Positionnement & Objectif Ingénieur

L'ambition de **VoxSync-Forensics** est de mener une étude empirique rigoureuse comparant des approches **unimodales** (Audio seul, Vidéo seule) et **multimodale** (Fusion Cross-Modale) face aux contraintes réelles de production :
- **Zero Data Leakage** : split strict **Speaker-Disjoint** vérifié par `pytest` (aucun locuteur partagé entre `train`, `val` et `test`).
- **Stress-Tests Réalistes** : recompression réseaux sociaux (`H.264 CRF 32 + AAC 64 kbps`), bruit ambiant calibré (`SNR 10 dB`) et basse résolution (`144p`).
- **Explicabilité Forensique (XAI)** : superposition **Grad-CAM** sur le visage (`ResNet-18 layer4`) + **Saliency sur Spectrogramme Mel** (`WavLM`).
- **Industrialisation complète** : suivi **MLflow**, export **ONNX FP32 & INT8**, API **FastAPI** (REST + WebSocket), **Docker Compose** et **Dashboard React/Vite** synchronisé.

### Périmètre ("Talking Head")

| Catégorie | Statut | Justification technique |
| :--- | :---: | :--- |
| **Voice Cloning (TTS / VC)** | Inclus | Artefacts de phase et hautes fréquences des vocodeurs neuronaux. |
| **Lip-Sync / Talking Head** | Inclus | Désynchronisation micro-temporelle phonèmes ↔ mouvements labiaux. |
| **Face Swap** | Inclus | Artefacts spatiaux sur les contours du visage et l'éclairage. |
| **Full-Synthetic (Sora / Veo)** | Exclu | Relève d'artefacts physiques globaux hors périmètre Talking Head. |

---

## 2. Architecture Technique

```text
                [Flux Entrant : Vidéo MP4 / Stream]
                                │
                 ┌──────────────┴──────────────┐
                 ▼                             ▼
        [Extraction Audio]            [Extraction Vidéo]
     (16 kHz mono, fenêtres 2s)  (25 FPS, MediaPipe Face + ROI Bouche)
                 │                             │
                 ▼                             ▼
         [Encodeur Audio]            [Encodeur Visuel / Labial]
    (WavLM-base+ figé, float32)    (ResNet-18 figé FP16 + BiGRU)
                 │                             │
                 └──────────────┬──────────────┘
                                ▼
                  [Réseau de Fusion Cross-Modal]
     (Cross-Attention bidirectionnelle 4 têtes + alignement cosinus)
                                │
                 ┌──────────────┴──────────────┐
                 ▼                             ▼
       [Scoring & Décision]          [Explicabilité (XAI)]
    (ONNX Runtime / PyTorch)    (Grad-CAM Visage + Spectrogramme Mel)
```

---

## 3. Résultats du Benchmark & Stress-Tests

Rapport complet d'analyse d'erreurs et causes racines : **[BENCHMARK_REPORT.md](BENCHMARK_REPORT.md)**.

### Matrice d'Ablation & Stress-Tests (LAV-DF réel — 400 vidéos humaines, Split Speaker-Disjoint)

| Modèle / Configuration | Clean (Brut) | Compression (`H.264 CRF 32 + AAC 64k`) | Bruit (`SNR 10 dB`) | Basse Rés. (`144p`) | Latence P95 (fenêtre 2s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline A : Audio seul** (`WavLM + MLP`) | `EER 9.88% / AUC 0.9598` | `EER 12.09% / AUC 0.9598` | `EER 41.74% / AUC 0.6749` | `EER 9.88% / AUC 0.9598` | — |
| **Baseline B : Vidéo seule** (`ResNet18 + BiGRU`) | `EER 31.86% / AUC 0.7212` | `EER 41.74% / AUC 0.6189` | `EER 31.86% / AUC 0.7212` | `EER 34.07% / AUC 0.6822` | — |
| **Modèle C : Fusion Bimodale** (`Cross-Attention`) | **`EER 6.37% / AUC 0.9842`** | **`EER 6.37% / AUC 0.9850`** | **`EER 23.92% / AUC 0.7727`** | **`EER 6.37% / AUC 0.9777`** | **`88.67 ms` GPU / `655.63 ms` ONNX INT8 CPU** |

### Benchmark d'Inférence & Quantification ONNX (100 inférences, fenêtre de 2 s)

| Moteur d'inférence | Médiane (ms) | Latence P95 (ms) | Taille modèle | Écart max vs PyTorch |
| :--- | :---: | :---: | :---: | :---: |
| **PyTorch GPU** (`GTX 1660 Ti`) | `76.45 ms` | **`88.67 ms`** *(sous l'objectif 150 ms)* | `412.0 Mo` | Référence |
| **PyTorch CPU** | `976.34 ms` | `2647.50 ms` | `412.0 Mo` | `0.000000` |
| **ONNX Runtime CPU (FP32)** | `792.69 ms` | `1004.21 ms` | `409.9 Mo` | **`0.000000`** |
| **ONNX Runtime CPU (INT8)** | **`520.60 ms`** *(-47 %)* | **`655.63 ms`** *(-75 %)* | **`163.1 Mo`** *(-60 %)* | `0.006422` |

### Visualisations Comparatives

![Courbes ROC Clean](docs/figures/roc_curves_clean.png)

![Scores par Catégorie](docs/figures/category_heatmap.png)

![Robustesse EER sous Stress-Tests](docs/figures/eer_stress_comparison.png)

---

## 4. Structure du Dépôt

```text
├── configs/
│   └── default.yaml                   # Source unique de vérité (16 kHz, 25 FPS, 2s, FP16, stress-tests)
├── data/                              # Données & tenseurs (ignorés par Git, structure conservée via .gitkeep)
├── docker/
│   └── Dockerfile.api                 # Image Docker Python 3.11 + FFmpeg + ONNX + FastAPI
├── docs/
│   ├── figures/                       # Graphiques ROC, EER et Heatmap générés automatiquement
│   ├── DATASET_ACQUISITION.md         # Guide pour brancher FakeAVCeleb ou vos propres vidéos
│   └── LINKEDIN_POST_DRAFT.md         # Script de démo 45s & brouillon de retour d'expérience
├── frontend/                          # Dashboard React 18 / Vite (lecteur vidéo + timeline + Grad-CAM)
├── scripts/
│   ├── generate_sample_video.py       # Fixture MP4 synchronisée (tests unitaires)
│   ├── generate_synthetic_dataset.py  # Mini-dataset 4 catégories imitant FakeAVCeleb
│   └── verify_video_load.py           # Sanity-check audio/vidéo + MLflow
├── src/
│   ├── config.py                      # Chargeur YAML centralisé
│   ├── data/                          # video_io, splits (anti-leakage), windowing, face_roi (MediaPipe), preprocess, dataset
│   ├── models/                        # audio_baseline (WavLM), video_baseline (ResNet18+BiGRU), fusion_model (Cross-Attention)
│   ├── training/                      # metrics (AUC/EER), train_audio, train_video, train_fusion
│   ├── evaluation/                    # degradations (FFmpeg H.264/SNR/144p), run_stress_tests, error_analysis
│   ├── xai/                           # gradcam (Grad-CAM visage + Spectrogramme Mel saliency)
│   └── api/                           # export_onnx, service (ONNX+PyTorch), main (FastAPI REST + WebSocket)
├── tests/                             # Suite pytest complète (anti-leakage, shapes, stress-tests, XAI, ONNX, API)
├── BENCHMARK_REPORT.md                # Synthèse technique détaillée & analyse d'erreurs
├── docker-compose.yml                 # Lancement 1 commande : API + MLflow + Dashboard
└── pyproject.toml                     # Dépendances modulaires & configuration pytest/ruff
```

---

## 5. Installation & Lancement Rapide

### Option A — Installation locale (Windows / Linux, Python 3.11)

```bash
# 1. Créer et activer l'environnement Python 3.11
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1

# 2. Installer PyTorch (CUDA 12.4 ou CPU) + toutes les dépendances du projet
pip install --no-cache-dir torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
pip install --no-cache-dir -e ".[vision,models,api,dev]"

# 3. Reproduire l'intégralité du pipeline (données -> entraînements -> stress-tests -> ONNX)
python -m scripts.generate_synthetic_dataset --num-speakers 12 --duration 3.0
python -m src.data.preprocess --no-mediapipe
python -u -m src.training.train_audio
python -u -m src.training.train_video
python -u -m src.training.train_fusion
python -u -m src.evaluation.run_stress_tests
python -u -m src.api.export_onnx
python -u -m src.evaluation.error_analysis

# 4. Lancer la suite de tests automatisés
pytest
```

### Lancer l'API, MLflow et le Dashboard React en local

```bash
# Terminal 1 : API FastAPI (http://localhost:8000/docs)
uvicorn src.api.main:app --reload --port 8000

# Terminal 2 : Dashboard React / Vite (http://localhost:5173)
cd frontend && npm install && npm run dev

# Terminal 3 : Interface MLflow (http://localhost:5000)
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

### Option B — Déploiement conteneurisé (Docker Compose)

```bash
docker-compose up --build
```
- **API FastAPI (Swagger)** : `http://localhost:8000/docs`
- **Dashboard React/Vite** : `http://localhost:5173`
- **MLflow UI** : `http://localhost:5000`

---

## 6. Brancher FakeAVCeleb (ou de vraies vidéos)

Voir le guide détaillé [docs/DATASET_ACQUISITION.md](docs/DATASET_ACQUISITION.md) : le pipeline est 100 % agnostique au dataset et s'exécute directement avec MediaPipe FaceLandmarker activé sur de vraies vidéos humaines.
