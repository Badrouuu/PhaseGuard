# VoxSync-Forensics

**Système d'analyse forensique multimodal (Audio + Vidéo) pour la détection de deepfakes "Talking Head" avec explicabilité (Grad-CAM) et déploiement temps réel (ONNX / FastAPI / React).**

---

## 1. Positionnement & Objectif

L'objectif de **VoxSync-Forensics** est de mener un benchmark empirique rigoureux comparant des approches **unimodales** (Audio seul, Vidéo seule) et **multimodale** (Fusion Cross-Modale) face aux contraintes réelles de production :
- recompression vidéo/audio type réseaux sociaux (`H.264 CRF 32 + AAC 64 kbps`),
- bruit ambiant (`SNR 10 dB`),
- basse résolution (`144p`),
- contrainte de latence quasi temps réel (`< 150 ms` P95 par fenêtre de 2s en ONNX).

### Périmètre ("Talking Head")

| Catégorie | Statut | Justification technique |
| :--- | :---: | :--- |
| **Voice Cloning (TTS / VC)** | Inclus | Artefacts de phase et hautes fréquences des vocodeurs neuronaux. |
| **Lip-Sync / Talking Head** | Inclus | Désynchronisation micro-temporelle phonèmes ↔ mouvements labiaux. |
| **Face Swap** | Inclus | Artefacts spatiaux sur les contours du visage et l'éclairage. |
| **Full-Synthetic (Sora / Veo)** | Exclu | Relève d'artefacts physiques globaux hors périmètre Talking Head. |

---

## 2. Hypothèses du Benchmark

1. **H1 — Désynchronisation micro-temporelle** : La fusion audio-visuelle (phonèmes ↔ lèvres) surpasse les modèles unimodaux sur les manipulations hybrides.
2. **H2 — Vulnérabilité à la compression** : Les détecteurs purement visuels s'effondrent sous forte compression (`H.264 CRF 32`), tandis que la cohérence acoustique et temporelle résiste mieux.
3. **H3 — Efficience (Latence vs Précision)** : Des encodeurs fondation figés couplés à une tête de fusion légère exportée en ONNX atteignent `< 150 ms` par fenêtre de 2s sans perte majeure d'EER.

---

## 3. Architecture Technique

```text
                [Flux Entrant : Vidéo MP4 / Stream]
                                │
                 ┌──────────────┴──────────────┐
                 ▼                             ▼
        [Extraction Audio]            [Extraction Vidéo]
       (16 kHz mono, 2s)        (25 FPS, MediaPipe Face + ROI Bouche)
                 │                             │
                 ▼                             ▼
         [Encodeur Audio]            [Encodeur Visuel / Labial]
         (WavLM / XLS-R)             (ResNet-18 / EfficientNet + GRU)
                 │                             │
                 └──────────────┬──────────────┘
                                ▼
                  [Réseau de Fusion Cross-Modal]
                 (Cross-Attention + Classifieur)
                                │
                 ┌──────────────┴──────────────┐
                 ▼                             ▼
       [Scoring & Décision]          [Explicabilité (XAI)]
       (Probabilité + EER)     (Grad-CAM Spectrogramme + Visage)
```

---

## 4. Protocole Anti-Fuite de Données (Speaker-Disjoint)

Tout découpage `train / val / test` est réalisé **strictement par identité de locuteur** : aucun visage ni aucune voix présents dans `train` ne peuvent apparaître dans `val` ou `test`. Cette règle est vérifiée automatiquement par `pytest`.

---

## 5. Matrice d'Ablation & Stress-Tests *(Résultats à compléter)*

Métriques principales : **EER** (Equal Error Rate, plus bas = meilleur) et **AUC-ROC** (plus haut = meilleur).

| Modèle / Configuration | Données Brutes (Clean) | Compression (H.264 CRF 32 + AAC 64k) | Bruit Ambiant (SNR 10 dB) | Basse Résolution (144p) | Latence P95 ONNX (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline A : Audio seul** | `EER 16.67% / AUC 0.8333` | *TBD* | *TBD* | *TBD* | *TBD* |
| **Baseline B : Vidéo seule** | `EER 16.67% / AUC 0.8333` | *TBD* | *TBD* | *TBD* | *TBD* |
| **Modèle C : Fusion Bimodale** | `EER 0.00% / AUC 1.0000` | *TBD* | *TBD* | *TBD* | *TBD* |

---

## 6. Structure du Projet

```text
├── configs/        # Configuration YAML centralisée (source de vérité)
├── data/           # Données brutes, prétraitées et synthétiques (ignorées par Git)
├── docker/         # Dockerfile(s) pour le déploiement de l'API
├── docs/           # Documentation technique & rapport de benchmark
├── frontend/       # Dashboard de démonstration (React / Vite)
├── scripts/        # Scripts CLI (vérification, génération, export)
├── src/
│   ├── data/       # Prétraitement synchronisé FFmpeg + MediaPipe & splits
│   ├── models/     # Baselines Audio/Vidéo & Fusion Cross-Modale
│   ├── training/   # Entraînement, métriques (EER, AUC) & MLflow
│   ├── evaluation/ # Pipeline de stress-tests & analyse d'erreurs
│   ├── xai/        # Explicabilité Grad-CAM (visage & spectrogramme)
│   └── api/        # API FastAPI & inférence ONNX Runtime
└── tests/          # Suite pytest (intégrité des splits, shapes, API)
```

---

## 7. Démarrage Rapide (Jour 1)

*(Mis à jour au fil de l'avancement du projet)*

```bash
# 1. Créer et activer l'environnement Python 3.11
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1

# 2. Lancer le serveur MLflow local
mlflow ui --backend-store-uri sqlite:///mlflow.db
```
