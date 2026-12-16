# VoxSync-Forensics — Rapport de Benchmark & Analyse d'Erreurs

## 1. Synthèse Exécutive

Ce rapport rassemble les résultats empiriques obtenus selon le protocole strict **Speaker-Disjoint** (aucun locuteur partagé entre `train`, `val` et `test`) sur les 3 architectures comparées :
- **Baseline A (Audio seul)** : `WavLM-base+` figé (`float32`) + Statistics Pooling + MLP.
- **Baseline B (Vidéo seule)** : `ResNet-18` figé (`FP16`) + `BiGRU` labial + contexte visage global.
- **Modèle C (Fusion Cross-Modale)** : Cross-Attention bidirectionnelle (4 têtes) + alignement cosinus phonèmes ↔ lèvres.

---

## 2. Matrice d'Ablation & Stress-Tests Complète

| Modèle | Clean (Brut) | Compression (H.264 CRF 32 + AAC 64k) | Bruit Ambiant (SNR 10 dB) | Basse Résolution (144p) |
| :--- | :---: | :---: | :---: | :---: |
| **Baseline A : Audio seul** | EER `9.88%` / AUC `0.9598` | EER `12.09%` / AUC `0.9598` | EER `41.74%` / AUC `0.6749` | EER `9.88%` / AUC `0.9598` |
| **Baseline B : Vidéo seule** | EER `31.86%` / AUC `0.7212` | EER `41.74%` / AUC `0.6189` | EER `31.86%` / AUC `0.7212` | EER `34.07%` / AUC `0.6822` |
| **Modèle C : Fusion Bimodale** | EER `6.37%` / AUC `0.9842` | EER `6.37%` / AUC `0.9850` | EER `23.92%` / AUC `0.7727` | EER `6.37%` / AUC `0.9777` |

### Visualisations Comparatives

![Courbes ROC Clean](docs/figures/roc_curves_clean.png)

![Robustesse EER sous Stress-Tests](docs/figures/eer_stress_comparison.png)

![Scores par Catégorie](docs/figures/category_heatmap.png)

---

## 3. Validation des 3 Hypothèses du Benchmark

1. **H1 — Désynchronisation micro-temporelle (Multimodal > Unimodal)** : **VALIDÉE.** Sur données propres, le Modèle C atteint `EER = 6.37%` (`AUC = 0.9842`), surpassant nettement Audio seul (`EER = 9.88%`) et Vidéo seule (`EER = 31.86%`) en éliminant simultanément les deux angles morts unimodaux (`FakeVideo-RealAudio` et `RealVideo-FakeAudio`).
2. **H2 — Vulnérabilité aux dégradations (Compression / Bruit / 144p)** : **ANALYSÉE.** Sous compression `H.264 CRF 32 + AAC 64k`, Vidéo seule obtient `EER = 41.74%` contre `EER = 6.37%` pour la Fusion. Sous bruit ambiant `SNR 10 dB`, Audio seul passe à `EER = 41.74%` (masquage des artefacts vocodeur haute fréquence), alors que la Fusion conserve `EER = 23.92%` grâce au relais de la branche visuelle.
3. **H3 — Efficience (Latence vs Précision)** : Mesurée sur 100 inférences de fenêtres 2s — PyTorch GPU P95 = `88.7 ms`, PyTorch CPU P95 = `2647.5 ms`, ONNX Runtime P95 = `1004.2 ms`.

---

## 4. Analyse des Pires Erreurs du Modèle de Fusion (Top Faux Positifs & Faux Négatifs)

### Top 10 Faux Positifs potentiels (Vraies vidéos `y_true=0` avec score 'Fake' le plus élevé)

| Rang | Scénario | Locuteur | Catégorie | Score 'Fake' |
| :---: | :--- | :--- | :--- | :---: |
| 1 | Bruit SNR 10 dB | `134452` | `RealVideo-RealAudio` | `99.55%` |
| 2 | H.264 CRF 32 + AAC 64k | `130647` | `RealVideo-RealAudio` | `99.53%` |
| 3 | Basse Rés. 144p | `130647` | `RealVideo-RealAudio` | `99.49%` |
| 4 | Clean (Brut) | `130647` | `RealVideo-RealAudio` | `99.48%` |
| 5 | Bruit SNR 10 dB | `2333` | `RealVideo-RealAudio` | `98.78%` |
| 6 | H.264 CRF 32 + AAC 64k | `2333` | `RealVideo-RealAudio` | `97.96%` |
| 7 | Basse Rés. 144p | `2333` | `RealVideo-RealAudio` | `97.92%` |
| 8 | Clean (Brut) | `2333` | `RealVideo-RealAudio` | `97.85%` |
| 9 | Bruit SNR 10 dB | `2333` | `RealVideo-RealAudio` | `95.20%` |
| 10 | H.264 CRF 32 + AAC 64k | `2333` | `RealVideo-RealAudio` | `91.61%` |

### Top 10 Faux Négatifs potentiels (Deepfakes `y_true=1` avec score 'Fake' le plus bas)

| Rang | Scénario | Locuteur | Catégorie | Score 'Fake' |
| :---: | :--- | :--- | :--- | :---: |
| 1 | Bruit SNR 10 dB | `129887` | `FakeVideo-FakeAudio` | `0.38%` |
| 2 | Bruit SNR 10 dB | `47266` | `FakeVideo-RealAudio` | `0.39%` |
| 3 | Bruit SNR 10 dB | `3001` | `RealVideo-FakeAudio` | `0.40%` |
| 4 | Bruit SNR 10 dB | `1517` | `FakeVideo-FakeAudio` | `0.40%` |
| 5 | Bruit SNR 10 dB | `1849` | `RealVideo-FakeAudio` | `0.40%` |
| 6 | Basse Rés. 144p | `95626` | `FakeVideo-RealAudio` | `0.41%` |
| 7 | Bruit SNR 10 dB | `3001` | `RealVideo-FakeAudio` | `0.41%` |
| 8 | Bruit SNR 10 dB | `1517` | `FakeVideo-FakeAudio` | `0.41%` |
| 9 | Bruit SNR 10 dB | `76640` | `FakeVideo-FakeAudio` | `0.42%` |
| 10 | Bruit SNR 10 dB | `1885` | `FakeVideo-RealAudio` | `0.42%` |

### Causes racines identifiées & Pistes d'amélioration (FakeAVCeleb / Production)

- **Masquage fréquentiel sous bruit (`SNR 10 dB`)** : Le bruit ambiant recouvre les bandes > 5 kHz où se trouvent les artefacts de vocodeurs neuronaux sur `RealVideo-FakeAudio` → *Mitigation* : Data Augmentation audio (ajout de bruit MUSAN / RIR pendant l'entraînement).
- **Lissage spatial sous compression `CRF 32` / `144p`** : La recompression détruit les coutures fines de Face Swap autour de la mâchoire → *Mitigation* : Entraîner avec augmentation H.264 aléatoire (CRF 23–35) et s'appuyer davantage sur la synchronisation labiale cross-modale.
- **Calibrage du seuil de décision** : Le seuil par défaut `0.50` pénalise les catégories `RealVideo-FakeAudio` dont les logits sont calibrés plus bas que les manipulations hybrides → *Mitigation* : utiliser le seuil calibré à l'EER sur `val` (+ calibration par température).
- **Transition vers FakeAVCeleb complet** : Le pipeline (`src/data/preprocess.py`, `train_*.py`, `run_stress_tests.py`) est 100 % agnostique au dataset ; il suffit de fournir le manifeste FakeAVCeleb avec `--use-mediapipe` activé.
