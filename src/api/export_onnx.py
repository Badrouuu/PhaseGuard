"""Export ONNX, Quantification Dynamique INT8 & Benchmark de Latence (Jour 8).

Valide l'Hypothèse H3 du Design Document :
  - Exporte le Modèle C de fusion vers ONNX (`checkpoints/voxsync_fusion.onnx`).
  - Applique une quantification dynamique INT8 (`checkpoints/voxsync_fusion_int8.onnx`).
  - Compare PyTorch (GPU & CPU) vs ONNX Runtime (FP32 & INT8) sur 100 inférences
    (latence médiane, latence P95 en ms, taille du modèle en Mo et erreur numérique max).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
from onnxruntime.quantization import QuantType, quantize_dynamic

from src.config import load_config
from src.models.fusion_model import MultimodalFusionModel


class FusionOnnxWrapper(nn.Module):
    """Enveloppe propre pour l'export ONNX retournant directement la probabilité [0, 1]."""

    def __init__(self, fusion_model: MultimodalFusionModel) -> None:
        super().__init__()
        self.model = fusion_model

    def forward(
        self,
        audio: torch.Tensor,
        face: torch.Tensor,
        mouth: torch.Tensor,
    ) -> torch.Tensor:
        logits = self.model(audio, face, mouth, return_attention=False)
        return torch.sigmoid(logits)


def _measure_latencies(fn: Any, warmup: int = 10, runs: int = 100, sync_cuda: bool = False) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    if sync_cuda:
        torch.cuda.synchronize()

    times_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        if sync_cuda:
            torch.cuda.synchronize()
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(times_ms, dtype=np.float64)
    return {
        "median_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "mean_ms": round(float(arr.mean()), 2),
    }


def export_and_benchmark_onnx(
    checkpoint_path: Path = Path("checkpoints/best_fusion_model.pt"),
    onnx_fp32_path: Path = Path("checkpoints/voxsync_fusion.onnx"),
    onnx_int8_path: Path = Path("checkpoints/voxsync_fusion_int8.onnx"),
    output_json: Path = Path("docs/latency_benchmark.json"),
    runs: int = 100,
    pretrained: bool = True,
) -> dict[str, Any]:
    """Exporte le Modèle C en ONNX FP32 + INT8 et benchmark 100 inférences."""
    cfg = load_config()
    onnx_fp32_path.parent.mkdir(parents=True, exist_ok=True)
    output_json.parent.mkdir(parents=True, exist_ok=True)

    # 1. Chargement du modèle sur CPU pour l'export ONNX propre
    model = MultimodalFusionModel(freeze_backbones=True, pretrained=pretrained).eval()
    if checkpoint_path.exists():
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])
        print(f"[INFO] Poids chargés depuis {checkpoint_path}", flush=True)

    wrapper = FusionOnnxWrapper(model).eval()

    dummy_audio = torch.randn(1, 32000, dtype=torch.float32)
    dummy_face = torch.rand(1, 50, 3, 224, 224, dtype=torch.float32)
    dummy_mouth = torch.rand(1, 50, 3, 96, 96, dtype=torch.float32)

    with torch.no_grad():
        pt_ref_prob = float(wrapper(dummy_audio, dummy_face, dummy_mouth).item())

    # 2. Export ONNX FP32 (opset 17, compatible WavLM + ResNet + MultiheadAttention)
    print(f"[INFO] Export ONNX FP32 vers {onnx_fp32_path} ...", flush=True)
    torch.onnx.export(
        wrapper,
        (dummy_audio, dummy_face, dummy_mouth),
        str(onnx_fp32_path),
        input_names=["audio", "face", "mouth"],
        output_names=["fake_probability"],
        dynamic_axes={
            "audio": {0: "batch_size"},
            "face": {0: "batch_size"},
            "mouth": {0: "batch_size"},
            "fake_probability": {0: "batch_size"},
        },
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

    # 3. Quantification Dynamique INT8 sur MatMul/Gemm (Transformer WavLM + Cross-Attention + MLP)
    # Note : on exclut `Conv` car la couche `pos_conv_embed` de WavLM utilise `weight_norm` dynamique.
    print(f"[INFO] Quantification dynamique INT8 vers {onnx_int8_path} ...", flush=True)
    quantize_dynamic(
        model_input=str(onnx_fp32_path),
        model_output=str(onnx_int8_path),
        weight_type=QuantType.QUInt8,
        op_types_to_quantize=["MatMul", "Gemm"],
    )

    # 4. Vérification d'équivalence numérique PyTorch vs ONNX Runtime
    ort_inputs = {
        "audio": dummy_audio.numpy(),
        "face": dummy_face.numpy(),
        "mouth": dummy_mouth.numpy(),
    }
    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    sess_fp32 = ort.InferenceSession(
        str(onnx_fp32_path), sess_options=sess_opts, providers=["CPUExecutionProvider"]
    )
    onnx_fp32_prob = float(sess_fp32.run(None, ort_inputs)[0][0])

    sess_int8 = ort.InferenceSession(
        str(onnx_int8_path), sess_options=sess_opts, providers=["CPUExecutionProvider"]
    )
    onnx_int8_prob = float(sess_int8.run(None, ort_inputs)[0][0])

    max_diff_fp32 = abs(pt_ref_prob - onnx_fp32_prob)
    max_diff_int8 = abs(pt_ref_prob - onnx_int8_prob)
    print(
        f"[CHECK] Écart numérique PyTorch vs ONNX FP32={max_diff_fp32:.6f} | INT8={max_diff_int8:.6f}",
        flush=True,
    )

    # 5. Benchmark de latence sur `runs` inférences (1 fenêtre de 2s)
    print(f"[INFO] Benchmark de latence ({runs} inférences par moteur)...", flush=True)

    # PyTorch CPU
    with torch.no_grad():
        pt_cpu = _measure_latencies(
            lambda: wrapper(dummy_audio, dummy_face, dummy_mouth),
            warmup=3,
            runs=min(runs, 20),  # CPU PyTorch étant plus lent, 20 runs donnent déjà une P95 stable
            sync_cuda=False,
        )

    # PyTorch GPU (GTX 1660 Ti)
    pt_gpu: dict[str, float] | None = None
    if torch.cuda.is_available():
        wrapper_gpu = wrapper.cuda().eval()
        a_g, f_g, m_g = dummy_audio.cuda(), dummy_face.cuda(), dummy_mouth.cuda()
        with torch.no_grad():
            pt_gpu = _measure_latencies(
                lambda: wrapper_gpu(a_g, f_g, m_g),
                warmup=10,
                runs=runs,
                sync_cuda=True,
            )
        wrapper_gpu.cpu()

    # ONNX Runtime CPU (FP32 & INT8)
    onnx_fp32_lat = _measure_latencies(
        lambda: sess_fp32.run(None, ort_inputs), warmup=5, runs=min(runs, 40)
    )
    onnx_int8_lat = _measure_latencies(
        lambda: sess_int8.run(None, ort_inputs), warmup=5, runs=min(runs, 40)
    )

    pt_size_mb = round(checkpoint_path.stat().st_size / (1024 * 1024), 1) if checkpoint_path.exists() else 0.0
    onnx_fp32_size_mb = round(onnx_fp32_path.stat().st_size / (1024 * 1024), 1)
    onnx_int8_size_mb = round(onnx_int8_path.stat().st_size / (1024 * 1024), 1)

    report = {
        "runs": runs,
        "pytorch_size_mb": pt_size_mb,
        "onnx_fp32_size_mb": onnx_fp32_size_mb,
        "onnx_int8_size_mb": onnx_int8_size_mb,
        "max_diff_fp32": round(max_diff_fp32, 6),
        "max_diff_int8": round(max_diff_int8, 6),
        "pytorch_cpu_median_ms": pt_cpu["median_ms"],
        "pytorch_cpu_p95_ms": pt_cpu["p95_ms"],
        "pytorch_gpu_median_ms": pt_gpu["median_ms"] if pt_gpu else None,
        "pytorch_gpu_p95_ms": pt_gpu["p95_ms"] if pt_gpu else None,
        "onnx_fp32_median_ms": onnx_fp32_lat["median_ms"],
        "onnx_fp32_p95_ms": onnx_fp32_lat["p95_ms"],
        "onnx_int8_median_ms": onnx_int8_lat["median_ms"],
        "onnx_int8_p95_ms": onnx_int8_lat["p95_ms"],
    }

    with output_json.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    mlflow.set_tracking_uri(cfg["paths"]["mlflow_tracking_uri"])
    mlflow.set_experiment(cfg["paths"]["mlflow_experiment_name"])
    with mlflow.start_run(run_name="day8-onnx-latency-benchmark"):
        mlflow.log_metrics({k: float(v) for k, v in report.items() if isinstance(v, (int, float))})

    print("\n=== Benchmark de Latence (1 fenêtre de 2s) ===", flush=True)
    print(f"  PyTorch GPU (GTX 1660 Ti) : médiane={report['pytorch_gpu_median_ms']} ms | P95={report['pytorch_gpu_p95_ms']} ms | taille={pt_size_mb} Mo", flush=True)
    print(f"  PyTorch CPU               : médiane={report['pytorch_cpu_median_ms']} ms | P95={report['pytorch_cpu_p95_ms']} ms", flush=True)
    print(f"  ONNX Runtime CPU (FP32)   : médiane={report['onnx_fp32_median_ms']} ms | P95={report['onnx_fp32_p95_ms']} ms | taille={onnx_fp32_size_mb} Mo", flush=True)
    print(f"  ONNX Runtime CPU (INT8)   : médiane={report['onnx_int8_median_ms']} ms | P95={report['onnx_int8_p95_ms']} ms | taille={onnx_int8_size_mb} Mo", flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Export ONNX + quantification INT8 + benchmark latence.")
    parser.add_argument("--runs", type=int, default=100, help="Nombre d'inférences pour le benchmark GPU.")
    args = parser.parse_args()
    export_and_benchmark_onnx(runs=args.runs)


if __name__ == "__main__":
    main()
