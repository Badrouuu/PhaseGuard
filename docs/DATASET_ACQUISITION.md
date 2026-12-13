# Acquisition de Données Réelles (FakeAVCeleb / Vidéos Réelles)

Le pipeline **VoxSync-Forensics** est 100 % agnostique au dataset : tout le code de prétraitement (`src/data/preprocess.py`), d'entraînement (`src/training/train_*.py`) et de stress-test (`src/evaluation/run_stress_tests.py`) lit simplement un fichier CSV `manifest_raw.csv` contenant 4 colonnes :

```csv
video_path,speaker_id,label,category
F:/datasets/FakeAVCeleb/RealVideo-RealAudio/African/men/id00076/00109.mp4,id00076,0,RealVideo-RealAudio
F:/datasets/FakeAVCeleb/FakeVideo-RealAudio/African/men/id00076/00109_faceswap.mp4,id00076,1,FakeVideo-RealAudio
```

## 1. Obtenir FakeAVCeleb (Dataset Académique de Référence)

1. Faites une demande d'accès sur le dépôt officiel [DASH-Lab/FakeAVCeleb](https://github.com/DASH-Lab/FakeAVCeleb) (formulaire Google Form académique).
2. Décompressez le dataset sur un volume disposant d'au moins 40 Go libres (ex. `F:\datasets\FakeAVCeleb`).
3. Convertissez son fichier `meta_data.csv` en `manifest_raw.csv` (colonnes `video_path`, `speaker_id`, `label`, `category`).
4. Lancez exactement le même pipeline **avec MediaPipe activé** (par défaut) :

```bash
python -m src.data.preprocess --manifest F:/datasets/FakeAVCeleb/manifest_raw.csv --output-dir F:/datasets/voxsync_processed
```

5. Mettez à jour `paths.processed_data_dir` dans `configs/default.yaml`, puis relancez :
```bash
python -u -m src.training.train_audio
python -u -m src.training.train_video
python -u -m src.training.train_fusion
python -u -m src.evaluation.run_stress_tests --use-mediapipe
python -u -m src.evaluation.error_analysis
python -u -m src.api.export_onnx
```

## 2. Tester rapidement sur vos propres vidéos de démonstration

Vous pouvez directement uploader n'importe quelle vidéo `.mp4` (interview, clip réel vs deepfake) dans le dashboard React (`http://localhost:5173`) ou via `curl` sur `POST http://localhost:8000/analyze` !
