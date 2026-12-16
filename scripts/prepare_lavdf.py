"""Téléchargement en streaming partiel de ControlNet/LAV-DF directement sur F:\\ (zéro octet sur C:\\).

Pourquoi ce script est malin :
- `LAV-DF.tar` fait 25,6 Go, mais `metadata.min.json` est tout au début de l'archive !
- On lit `metadata.min.json` au fil de l'eau, puis on n'extrait qu'un sous-ensemble
  équilibré sur nos 4 catégories (RealVideo-RealAudio, RealVideo-FakeAudio,
  FakeVideo-RealAudio, FakeVideo-FakeAudio) avant de couper le flux HTTP automatiquement.
- Supporte aussi un fichier local `--local-tar F:\\datasets\\LAV-DF\\LAV-DF.tar`.

Usage :
  $env:HF_TOKEN="hf_..."
  python -u -m scripts.prepare_lavdf --output-dir F:/datasets/lavdf_sample --per-category 100
"""

from __future__ import annotations

import argparse
import json
import os
import tarfile
from pathlib import Path
from typing import Any

import pandas as pd
import requests

LAVDF_TAR_URL = "https://huggingface.co/datasets/ControlNet/LAV-DF/resolve/main/LAV-DF.tar"


def _categorize_entry(entry: dict[str, Any]) -> tuple[str, int]:
    mod_v = bool(entry.get("modify_video", False))
    mod_a = bool(entry.get("modify_audio", False))
    if not mod_v and not mod_a:
        return "RealVideo-RealAudio", 0
    if not mod_v and mod_a:
        return "RealVideo-FakeAudio", 1
    if mod_v and not mod_a:
        return "FakeVideo-RealAudio", 1
    return "FakeVideo-FakeAudio", 1


def _speaker_group_id(entry: dict[str, Any]) -> str:
    """Regroupe chaque vidéo réelle avec tous ses deepfakes dérivés (anti-leakage)."""
    orig = entry.get("original")
    if orig:
        return Path(str(orig)).stem
    return Path(str(entry["file"])).stem


def stream_extract_lavdf(
    output_dir: Path,
    per_category: int = 100,
    hf_token: str | None = None,
    local_tar: Path | None = None,
) -> Path:
    """Extrait `per_category * 4` vidéos humaines équilibrées et crée `manifest_raw.csv`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    videos_dir = output_dir / "videos"
    videos_dir.mkdir(parents=True, exist_ok=True)

    counts = {
        "RealVideo-RealAudio": 0,
        "RealVideo-FakeAudio": 0,
        "FakeVideo-RealAudio": 0,
        "FakeVideo-FakeAudio": 0,
    }
    meta_by_file: dict[str, dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []

    resp: requests.Response | None = None
    if local_tar is not None:
        print(f"[INFO] Lecture locale de {local_tar} ...", flush=True)
        tf = tarfile.open(str(local_tar), mode="r|")
    else:
        token = hf_token or os.environ.get("HF_TOKEN")
        if not token:
            raise RuntimeError("Variable d'environnement HF_TOKEN manquante.")
        print(f"[INFO] Ouverture du flux HTTP streaming vers {LAVDF_TAR_URL} ...", flush=True)
        resp = requests.get(
            LAVDF_TAR_URL,
            headers={"Authorization": f"Bearer {token}"},
            stream=True,
            timeout=60,
        )
        resp.raise_for_status()
        resp.raw.decode_content = True
        tf = tarfile.open(fileobj=resp.raw, mode="r|")

    bytes_extracted = 0
    try:
        for member in tf:
            name = member.name.lstrip("./")

            # 1. Lecture de metadata.min.json (en tout début d'archive)
            if name.endswith("metadata.min.json"):
                print("[INFO] Chargement de metadata.min.json depuis le flux...", flush=True)
                fobj = tf.extractfile(member)
                if fobj is not None:
                    raw_meta = json.loads(fobj.read().decode("utf-8"))
                    (output_dir / "metadata.min.json").write_text(
                        json.dumps(raw_meta[:50], indent=2), encoding="utf-8"
                    )
                    for item in raw_meta:
                        rel_file = str(item["file"]).replace("\\", "/")
                        meta_by_file[rel_file] = item
                    print(
                        f"[OK] {len(meta_by_file):,} entrées indexées depuis metadata.min.json",
                        flush=True,
                    )
                continue

            if not meta_by_file or not name.endswith(".mp4"):
                continue

            # Normalisation "LAV-DF/test/045769.mp4" -> "test/045769.mp4"
            rel_key = name[len("LAV-DF/") :] if name.startswith("LAV-DF/") else name
            entry = meta_by_file.get(rel_key)
            if entry is None:
                continue

            category, label = _categorize_entry(entry)
            if counts[category] >= per_category:
                if all(c >= per_category for c in counts.values()):
                    print("[OK] Quota équilibré atteint sur les 4 catégories — arrêt du flux !", flush=True)
                    break
                continue

            fobj = tf.extractfile(member)
            if fobj is None:
                continue
            data = fobj.read()
            bytes_extracted += len(data)

            out_name = f"{Path(rel_key).parent.name}_{Path(rel_key).name}"
            out_path = videos_dir / out_name
            out_path.write_bytes(data)

            counts[category] += 1
            rows.append(
                {
                    "video_path": out_path.as_posix(),
                    "speaker_id": _speaker_group_id(entry),
                    "label": label,
                    "category": category,
                    "lavdf_split": str(entry.get("split", "unknown")),
                    "duration": float(entry.get("duration", 0.0)),
                    "fake_periods": json.dumps(entry.get("fake_periods", [])),
                }
            )

            total = sum(counts.values())
            if total % 50 == 0:
                print(
                    f"  Extrait {total}/{per_category * 4} vidéos "
                    f"({bytes_extracted / (1024 * 1024):.1f} Mo) | {counts}",
                    flush=True,
                )

            if all(c >= per_category for c in counts.values()):
                print("[OK] Quota équilibré atteint sur les 4 catégories — arrêt du flux !", flush=True)
                break
    finally:
        tf.close()
        if resp is not None:
            resp.close()

    manifest_path = output_dir / "manifest_raw.csv"
    df = pd.DataFrame(rows)
    df.to_csv(manifest_path, index=False)
    print(f"\n=== Extraction LAV-DF terminée ===", flush=True)
    print(f"Vidéos extraites : {len(df)} ({bytes_extracted / (1024 * 1024):.1f} Mo sur disque)", flush=True)
    print(f"Locuteurs/groupes: {df['speaker_id'].nunique() if len(df) else 0}", flush=True)
    print(f"Répartition      : {counts}", flush=True)
    print(f"Manifeste créé   : {manifest_path}", flush=True)
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Extrait un sous-ensemble équilibré de LAV-DF.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("F:/datasets/lavdf_sample"),
        help="Dossier de sortie sur F:.",
    )
    parser.add_argument(
        "--per-category",
        type=int,
        default=100,
        help="Nombre de vidéos par catégorie (x4 au total).",
    )
    parser.add_argument("--local-tar", type=Path, default=None, help="Chemin vers LAV-DF.tar local.")
    args = parser.parse_args()

    stream_extract_lavdf(
        output_dir=args.output_dir,
        per_category=args.per_category,
        local_tar=args.local_tar,
    )


if __name__ == "__main__":
    main()
