import React, { useEffect, useMemo, useRef, useState } from "react";

const API_URL = import.meta.env.VITE_API_URL || "http://localhost:8000";

function TimelineChart({ timeline, duration, currentTime, threshold, selectedIdx, onSelect }) {
  const width = 620;
  const height = 210;
  const padL = 42;
  const padR = 16;
  const padT = 16;
  const padB = 30;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;
  const maxDur = Math.max(duration || 2, ...timeline.map((w) => w.end_sec));

  const xOf = (sec) => padL + (sec / maxDur) * plotW;
  const yOf = (prob) => padT + (1 - prob) * plotH;

  const polylinePoints = timeline
    .map((w) => `${xOf((w.start_sec + w.end_sec) / 2).toFixed(1)},${yOf(w.probability).toFixed(1)}`)
    .join(" ");

  return (
    <svg className="timeline-svg" viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Timeline de falsification">
      {[0, 0.25, 0.5, 0.75, 1].map((v) => (
        <g key={v}>
          <line x1={padL} y1={yOf(v)} x2={width - padR} y2={yOf(v)} stroke="#23304f" strokeDasharray="3 3" />
          <text x={padL - 8} y={yOf(v) + 4} textAnchor="end" fill="#93a4c7" fontSize="10">
            {Math.round(v * 100)}%
          </text>
        </g>
      ))}

      {/* Seuil de décision */}
      <line
        x1={padL}
        y1={yOf(threshold)}
        x2={width - padR}
        y2={yOf(threshold)}
        stroke="#ef4444"
        strokeWidth="1.4"
        strokeDasharray="6 4"
      />
      <text x={width - padR} y={yOf(threshold) - 5} textAnchor="end" fill="#fca5a5" fontSize="10">
        Seuil {Math.round(threshold * 100)}%
      </text>

      {/* Barres de fenêtres cliquables */}
      {timeline.map((w) => {
        const x1 = xOf(w.start_sec);
        const x2 = xOf(w.end_sec);
        const y = yOf(w.probability);
        const isFake = w.probability >= threshold;
        const isSelected = w.window_idx === selectedIdx;
        return (
          <rect
            key={w.window_idx}
            x={x1 + 2}
            y={y}
            width={Math.max(4, x2 - x1 - 4)}
            height={padT + plotH - y}
            rx="4"
            fill={isFake ? "rgba(239,68,68,0.28)" : "rgba(16,185,129,0.25)"}
            stroke={isSelected ? "#60a5fa" : "transparent"}
            strokeWidth="2"
            style={{ cursor: "pointer" }}
            onClick={() => onSelect(w.window_idx)}
          />
        );
      })}

      {/* Courbe continue */}
      {timeline.length > 1 && (
        <polyline fill="none" stroke="#60a5fa" strokeWidth="2.5" points={polylinePoints} />
      )}
      {timeline.map((w) => (
        <circle
          key={`pt-${w.window_idx}`}
          cx={xOf((w.start_sec + w.end_sec) / 2)}
          cy={yOf(w.probability)}
          r={w.window_idx === selectedIdx ? 6 : 4}
          fill={w.probability >= threshold ? "#ef4444" : "#10b981"}
          stroke="#ffffff"
          strokeWidth="1.5"
          style={{ cursor: "pointer" }}
          onClick={() => onSelect(w.window_idx)}
        />
      ))}

      {/* Curseur synchronisé avec le lecteur vidéo */}
      <line
        x1={xOf(Math.min(currentTime, maxDur))}
        y1={padT}
        x2={xOf(Math.min(currentTime, maxDur))}
        y2={padT + plotH}
        stroke="#f59e0b"
        strokeWidth="2"
      />

      {/* Axe temps */}
      <text x={padL} y={height - 6} fill="#93a4c7" fontSize="10">
        0.0s
      </text>
      <text x={width - padR} y={height - 6} textAnchor="end" fill="#93a4c7" fontSize="10">
        {maxDur.toFixed(1)}s
      </text>
    </svg>
  );
}

export default function App() {
  const [activeTab, setActiveTab] = useState("analyze");
  const [health, setHealth] = useState(null);
  const [benchmark, setBenchmark] = useState(null);
  const [file, setFile] = useState(null);
  const [videoUrl, setVideoUrl] = useState(null);
  const [xaiAll, setXaiAll] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);
  const [selectedWindow, setSelectedWindow] = useState(0);
  const [currentTime, setCurrentTime] = useState(0);
  const videoRef = useRef(null);

  useEffect(() => {
    fetch(`${API_URL}/health`)
      .then((r) => r.json())
      .then(setHealth)
      .catch(() => setHealth({ status: "offline" }));

    fetch(`${API_URL}/benchmark`)
      .then((r) => r.json())
      .then(setBenchmark)
      .catch(() => setBenchmark(null));
  }, []);

  useEffect(() => {
    return () => {
      if (videoUrl) URL.revokeObjectURL(videoUrl);
    };
  }, [videoUrl]);

  const handleFileChange = (e) => {
    const picked = e.target.files?.[0];
    if (!picked) return;
    if (videoUrl) URL.revokeObjectURL(videoUrl);
    setFile(picked);
    setVideoUrl(URL.createObjectURL(picked));
    setResult(null);
    setError("");
  };

  const handleAnalyze = async () => {
    if (!file) return;
    setLoading(true);
    setError("");
    try {
      const formData = new FormData();
      formData.append("file", file);
      const res = await fetch(
        `${API_URL}/analyze?include_xai=true&xai_all_windows=${xaiAll ? "true" : "false"}`,
        { method: "POST", body: formData }
      );
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || "Erreur lors de l'analyse");
      }
      setResult(data);
      setSelectedWindow(data.peak_window_idx || 0);
    } catch (err) {
      setError(err.message || "Impossible de contacter l'API FastAPI.");
    } finally {
      setLoading(false);
    }
  };

  const activeWindowData = useMemo(() => {
    if (!result?.timeline?.length) return null;
    return result.timeline[selectedWindow] || result.timeline[result.peak_window_idx || 0];
  }, [result, selectedWindow]);

  const handleSelectWindow = (idx) => {
    setSelectedWindow(idx);
    const w = result?.timeline?.[idx];
    if (w && videoRef.current) {
      videoRef.current.currentTime = w.start_sec;
    }
  };

  const handleTimeUpdate = () => {
    if (!videoRef.current) return;
    const t = videoRef.current.currentTime;
    setCurrentTime(t);
    if (result?.timeline?.length) {
      const match = result.timeline.find((w) => t >= w.start_sec && t <= w.end_sec);
      if (match && match.face_heatmap_b64) {
        setSelectedWindow(match.window_idx);
      }
    }
  };

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <h1>VoxSync-Forensics</h1>
          <p>Détection Forensique Multimodale (Audio + Vidéo) • Cross-Attention • Grad-CAM • ONNX</p>
        </div>
        <div className="status-pill">
          <span className={`dot ${health?.status === "ok" ? "ok" : "err"}`} />
          <span>
            {health?.status === "ok"
              ? `API en ligne • ${health.engine}`
              : `API hors-ligne (${API_URL})`}
          </span>
        </div>
      </header>

      <nav className="tabs">
        <button
          className={`tab-btn ${activeTab === "analyze" ? "active" : ""}`}
          onClick={() => setActiveTab("analyze")}
        >
          Analyse Vidéo & Grad-CAM
        </button>
        <button
          className={`tab-btn ${activeTab === "benchmark" ? "active" : ""}`}
          onClick={() => setActiveTab("benchmark")}
        >
          Benchmark & Stress-Tests
        </button>
      </nav>

      {activeTab === "analyze" && (
        <>
          <section className="card">
            <h2>1. Importer une vidéo Talking Head (.mp4)</h2>
            <div className="upload-row">
              <input
                className="file-input"
                type="file"
                accept="video/mp4,video/quicktime,.mp4,.mov,.avi,.mkv"
                onChange={handleFileChange}
              />
              <label className="checkbox-label">
                <input
                  type="checkbox"
                  checked={xaiAll}
                  onChange={(e) => setXaiAll(e.target.checked)}
                />
                Grad-CAM sur toutes les fenêtres
              </label>
              <button className="primary-btn" onClick={handleAnalyze} disabled={!file || loading}>
                {loading ? "Analyse forensique en cours..." : "Lancer l'analyse"}
              </button>
            </div>
            {error && <div className="error-box">{error}</div>}
          </section>

          {result && (
            <section className={`verdict-banner ${result.verdict === "DEEPFAKE" ? "fake" : "real"}`}>
              <div>
                <div className="verdict-title">
                  {result.verdict === "DEEPFAKE" ? "ALERTE : DEEPFAKE DÉTECTÉ" : "VERDICT : VIDÉO AUTHENTIQUE"}
                </div>
                <div className="muted">
                  Fichier : {result.filename} • Moteur : {result.engine}
                </div>
              </div>
              <div className="metrics-strip">
                <div className="metric-box">
                  <span className="label">Score Max 'Fake'</span>
                  <span className="val">{(result.overall_probability * 100).toFixed(1)}%</span>
                </div>
                <div className="metric-box">
                  <span className="label">Latence / fenêtre 2s</span>
                  <span className="val">{result.avg_window_latency_ms} ms</span>
                </div>
                <div className="metric-box">
                  <span className="label">Fenêtres analysées</span>
                  <span className="val">{result.num_windows}</span>
                </div>
                <div className="metric-box">
                  <span className="label">Détection Visage</span>
                  <span className="val">{Math.round(result.face_detection_rate * 100)}%</span>
                </div>
              </div>
            </section>
          )}

          {(videoUrl || result) && (
            <div className="grid-2">
              <section className="card">
                <h3>2. Lecteur Vidéo Synchronisé</h3>
                {videoUrl ? (
                  <video
                    ref={videoRef}
                    src={videoUrl}
                    controls
                    className="preview-player"
                    onTimeUpdate={handleTimeUpdate}
                  />
                ) : (
                  <p className="muted">Sélectionnez un fichier .mp4 pour la prévisualisation.</p>
                )}
              </section>

              <section className="card">
                <h3>3. Timeline de Probabilité de Falsification (Fenêtres de 2s)</h3>
                {result ? (
                  <>
                    <TimelineChart
                      timeline={result.timeline}
                      duration={result.duration_sec}
                      currentTime={currentTime}
                      threshold={result.decision_threshold}
                      selectedIdx={selectedWindow}
                      onSelect={handleSelectWindow}
                    />
                    <div className="window-chips">
                      {result.timeline.map((w) => (
                        <button
                          key={w.window_idx}
                          className={`win-chip ${w.window_idx === selectedWindow ? "selected" : ""}`}
                          onClick={() => handleSelectWindow(w.window_idx)}
                        >
                          [{w.start_sec}s–{w.end_sec}s] {(w.probability * 100).toFixed(1)}%
                        </button>
                      ))}
                    </div>
                  </>
                ) : (
                  <p className="muted">Lancez l'analyse pour afficher la courbe temporelle.</p>
                )}
              </section>
            </div>
          )}

          {activeWindowData && (
            <section className="card">
              <h3>
                4. Explicabilité Forensique (Grad-CAM) — Fenêtre [{activeWindowData.start_sec}s –{" "}
                {activeWindowData.end_sec}s] (Score : {(activeWindowData.probability * 100).toFixed(1)}%)
              </h3>
              {activeWindowData.face_heatmap_b64 ? (
                <div className="grid-2">
                  <div>
                    <p className="muted">Branche Vidéo — Grad-CAM Visage (ResNet-18 layer4)</p>
                    <img
                      className="xai-img"
                      src={`data:image/png;base64,${activeWindowData.face_heatmap_b64}`}
                      alt="Grad-CAM Visage"
                    />
                  </div>
                  <div>
                    <p className="muted">Branche Audio — Spectrogramme Mel & Saliency (WavLM)</p>
                    <img
                      className="xai-img"
                      src={`data:image/png;base64,${activeWindowData.spectrogram_heatmap_b64}`}
                      alt="Grad-CAM Spectrogramme Audio"
                    />
                  </div>
                </div>
              ) : (
                <p className="muted">
                  Grad-CAM calculé sur la fenêtre pic (#{result.peak_window_idx}). Cliquez dessus ou activez
                  « Grad-CAM sur toutes les fenêtres ».
                </p>
              )}
            </section>
          )}
        </>
      )}

      {activeTab === "benchmark" && (
        <>
          <section className="card">
            <h2>Matrice d'Ablation & Stress-Tests (Speaker-Disjoint)</h2>
            {benchmark?.benchmark ? (
              <table className="bench-table">
                <thead>
                  <tr>
                    <th>Modèle</th>
                    {benchmark.benchmark.scenarios.map((sc) => (
                      <th key={sc}>{sc}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(benchmark.benchmark.models).map(([key, m]) => (
                    <tr key={key}>
                      <td>
                        <strong>{m.name}</strong>
                      </td>
                      {benchmark.benchmark.scenarios.map((sc) => {
                        const met = m.scenarios[sc].metrics;
                        return (
                          <td key={sc}>
                            EER {(met.eer * 100).toFixed(2)}% / AUC {met.auc_roc.toFixed(4)}
                          </td>
                        );
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>
            ) : (
              <p className="muted">
                Connectez l'API FastAPI (`uvicorn src.api.main:app`) pour charger `docs/benchmark_results.json`.
              </p>
            )}
          </section>

          <section className="card">
            <h2>Benchmark de Latence & Quantification ONNX (Fenêtre de 2s)</h2>
            {benchmark?.latency ? (
              <div className="metrics-strip">
                <div className="metric-box">
                  <span className="label">PyTorch GPU (P95)</span>
                  <span className="val">{benchmark.latency.pytorch_gpu_p95_ms ?? "N/A"} ms</span>
                </div>
                <div className="metric-box">
                  <span className="label">PyTorch CPU (P95)</span>
                  <span className="val">{benchmark.latency.pytorch_cpu_p95_ms} ms</span>
                </div>
                <div className="metric-box">
                  <span className="label">ONNX FP32 CPU (P95)</span>
                  <span className="val">{benchmark.latency.onnx_fp32_p95_ms} ms</span>
                </div>
                <div className="metric-box">
                  <span className="label">ONNX INT8 CPU (P95)</span>
                  <span className="val">{benchmark.latency.onnx_int8_p95_ms} ms</span>
                </div>
                <div className="metric-box">
                  <span className="label">Taille ONNX FP32 → INT8</span>
                  <span className="val">
                    {benchmark.latency.onnx_fp32_size_mb} Mo → {benchmark.latency.onnx_int8_size_mb} Mo
                  </span>
                </div>
              </div>
            ) : (
              <p className="muted">Métriques de latence disponibles via `/benchmark`.</p>
            )}
          </section>
        </>
      )}
    </div>
  );
}
