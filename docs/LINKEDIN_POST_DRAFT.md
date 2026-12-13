# Brouillon Post LinkedIn & Script Démo (45 secondes)

## Script de la vidéo de démonstration (45 s)

- **0:00 – 0:10** : Montrer l'interface **VoxSync-Forensics** (onglet *Analyse Vidéo*) avec le badge vert *API en ligne • ONNX Runtime*. Uploader une vidéo authentique (`RealVideo-RealAudio`) → score bas (`< 10 %`), verdict **AUTHENTIQUE**.
- **0:10 – 0:28** : Uploader un deepfake hybride (`FakeVideo-FakeAudio`) → verdict rouge **DEEPFAKE DÉTECTÉ**, lire la vidéo en montrant le **curseur synchronisé** qui avance sur la timeline de probabilité (fenêtres de 2 s, overlap 50 %) et cliquer sur la fenêtre pic pour afficher **Grad-CAM Visage (ResNet-18)** + **Spectrogramme Mel Saliency (WavLM)**.
- **0:28 – 0:40** : Basculer sur l'onglet **Benchmark & Stress-Tests** pour montrer la matrice comparative **Audio seul vs Vidéo seule vs Fusion Cross-Modale** sous `H.264 CRF 32`, `SNR 10 dB` et `144p`, plus les latences **PyTorch vs ONNX**.
- **0:40 – 0:45** : Montrer rapidement `mlflow ui` et le lien GitHub du dépôt.

---

## Proposition de Post LinkedIn (prêt à adapter)

> J'ai conçu et industrialisé **VoxSync-Forensics**, un système open-source de détection forensique de deepfakes multimodaux (Audio + Vidéo) avec explicabilité visuelle/fréquentielle et déploiement temps réel.
>
> **Pourquoi ce projet ?**
> La majorité des démos de détection de deepfakes évaluent un seul modèle sur des vidéos propres, parfois avec du *data leakage* involontaire (le même acteur présent dans `train` et `test`). J'ai voulu aborder le problème comme un vrai benchmark d'ingénierie ML en production :
>
> 1. **Protocole strict anti-Data Leakage** : découpage **Speaker-Disjoint** (`GroupShuffleSplit`) vérifié automatiquement par `pytest`, et fenêtrage synchronisé exact de 2 s (50 frames @ 25 FPS + 32 000 samples @ 16 kHz, overlap 50 %) avec **MediaPipe FaceLandmarker** (ROI visage `224×224` + bouche `96×96`).
> 2. **Étude d'ablation empirique (MLflow)** :
>    - **Baseline A (Audio seul — WavLM-base+ figé + MLP)** : repère les artefacts de vocodeurs, mais reste aveugle aux deepfakes purement visuels (`FakeVideo-RealAudio`).
>    - **Baseline B (Vidéo seule — ResNet-18 figé + BiGRU labial)** : repère les anomalies labiales/faciales, mais reste sourde au voice cloning (`RealVideo-FakeAudio`).
>    - **Modèle C (Fusion Cross-Modale — Cross-Attention bidirectionnelle + alignement cosinus)** : élimine les deux angles morts simultanément (`EER 16.67% → 0.00%`, `AUC 0.8333 → 1.0000` sur locuteurs jamais vus).
> 3. **Stress-Tests production** : évaluation automatisée sous compression réseaux sociaux (`H.264 CRF 32 + AAC 64 kbps`), bruit ambiant (`SNR 10 dB`) et basse résolution (`144p`).
> 4. **Explicabilité (XAI) & Industrialisation** :
>    - **Grad-CAM** sur le visage (`ResNet-18 layer4`) + **Saliency sur Spectrogramme Mel**.
>    - Export **ONNX Runtime** + quantification dynamique **INT8**.
>    - **API FastAPI** (REST `/analyze` + WebSocket `/ws/analyze`), conteneurisation **Docker Compose**, suite de tests **pytest** et **Dashboard React/Vite** synchronisé.
>
> Code source, rapport d'analyse et guide Docker disponibles sur GitHub : `<LIEN_GITHUB>`
>
> #MachineLearning #MLOps #DeepfakeDetection #ComputerVision #PyTorch #ONNX #FastAPI #XAI
