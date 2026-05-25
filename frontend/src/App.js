import React, { useState, useRef, useCallback } from "react";
import axios from "axios";
import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid,
  Tooltip, ReferenceLine, ResponsiveContainer, Cell
} from "recharts";

const API = "http://localhost:8000";

const verdictColor = (v) => v === "DEEPFAKE" ? "#ef4444" : v === "REAL" ? "#22c55e" : "#f59e0b";
const verdictBg    = (v) => v === "DEEPFAKE" ? "rgba(239,68,68,0.15)" : v === "REAL" ? "rgba(34,197,94,0.15)" : "rgba(245,158,11,0.15)";
const fmtPct       = (n) => `${(n * 100).toFixed(1)}%`;

// ── Upload Zone ───────────────────────────────────────────────────────────────
function UploadZone({ onFile, disabled }) {
  const inputRef = useRef();
  const [drag, setDrag] = useState(false);

  const handle = (file) => {
    if (!file) return;
    if (!file.name.match(/\.(mp4|avi|mov|mkv|webm)$/i)) {
      alert("Please upload a video file: mp4, avi, mov, mkv or webm");
      return;
    }
    onFile(file);
  };

  return (
    <div
      onClick={() => !disabled && inputRef.current.click()}
      onDragOver={(e) => { e.preventDefault(); setDrag(true); }}
      onDragLeave={() => setDrag(false)}
      onDrop={(e) => { e.preventDefault(); setDrag(false); handle(e.dataTransfer.files[0]); }}
      style={{
        border: `2px dashed ${drag ? "#818cf8" : "#334155"}`,
        borderRadius: 16,
        padding: "48px 24px",
        textAlign: "center",
        cursor: disabled ? "not-allowed" : "pointer",
        background: drag ? "rgba(129,140,248,0.08)" : "rgba(15,23,42,0.6)",
        transition: "all 0.2s",
        opacity: disabled ? 0.5 : 1,
      }}
    >
      <div style={{ fontSize: 48, marginBottom: 12 }}>🎬</div>
      <div style={{ color: "#94a3b8", fontSize: 15 }}>
        Drag & drop a video or{" "}
        <span style={{ color: "#818cf8", fontWeight: 600 }}>browse</span>
      </div>
      <div style={{ color: "#475569", fontSize: 12, marginTop: 6 }}>
        Supports mp4 · avi · mov · mkv · webm
      </div>
      <input
        ref={inputRef}
        type="file"
        accept="video/*"
        style={{ display: "none" }}
        onChange={(e) => handle(e.target.files[0])}
      />
    </div>
  );
}

// ── Progress Bar ──────────────────────────────────────────────────────────────
function ProgressBar({ value, stage }) {
  return (
    <div style={{ marginTop: 24 }}>
      <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 6 }}>
        <span style={{ color: "#94a3b8", fontSize: 13 }}>{stage}</span>
        <span style={{ color: "#818cf8", fontWeight: 600, fontSize: 13 }}>{value}%</span>
      </div>
      <div style={{ background: "#1e293b", borderRadius: 99, height: 10, overflow: "hidden" }}>
        <div style={{
          width: `${value}%`,
          height: "100%",
          background: "linear-gradient(90deg,#6366f1,#8b5cf6,#a855f7)",
          borderRadius: 99,
          transition: "width 0.4s ease",
          boxShadow: "0 0 12px #8b5cf6aa",
        }} />
      </div>
    </div>
  );
}

// ── Verdict Card ──────────────────────────────────────────────────────────────
function VerdictCard({ result }) {
  const v   = result.verdict;
  const col = verdictColor(v);
  const bg  = verdictBg(v);
  const icon = v === "DEEPFAKE" ? "⚠️" : v === "REAL" ? "✅" : v === "SUSPECTED_FAKE" ? "🔶" : "❓";

  return (
    <div style={{
      background: bg,
      border: `2px solid ${col}`,
      borderRadius: 16,
      padding: "28px 32px",
      textAlign: "center",
      marginBottom: 24,
    }}>
      <div style={{ fontSize: 52 }}>{icon}</div>
      <div style={{ color: col, fontSize: 36, fontWeight: 800, letterSpacing: 3, margin: "8px 0 4px" }}>
        {v}
      </div>
      <div style={{ color: "#94a3b8", fontSize: 15 }}>
        Confidence:{" "}
        <span style={{ color: col, fontWeight: 700 }}>{result.confidence}%</span>
      </div>
      {result.warning && (
        <div style={{
          marginTop: 12, background: "rgba(245,158,11,0.1)",
          border: "1px solid #f59e0b", borderRadius: 8,
          padding: "8px 14px", color: "#f59e0b", fontSize: 13,
        }}>
          ⚠️ {result.warning}
        </div>
      )}
    </div>
  );
}

// ── Stat Grid ─────────────────────────────────────────────────────────────────
function StatGrid({ result }) {
  const fakeRatioPct = result.fake_frame_ratio != null
    ? `${(result.fake_frame_ratio * 100).toFixed(1)}%`
    : "-";

  const stats = [
    { label: "Frames Analyzed",  value: result.frames_analyzed,                          icon: "🎞️" },
    { label: "Faces Detected",   value: result.faces_found,                               icon: "👤" },
    { label: "Fake Frames",      value: fakeRatioPct,                                     icon: "🔴" },
    { label: "Fake Probability", value: fmtPct(result.overall_fake_probability),          icon: "📊" },
    { label: "Duration",         value: `${result.video_info?.duration_seconds ?? "-"}s`, icon: "⏱️" },
    { label: "FPS",              value: result.video_info?.fps ?? "-",                    icon: "📽️" },
  ];

  return (
    <div style={{ display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: 12, marginBottom: 24 }}>
      {stats.map((s) => (
        <div key={s.label} style={{
          background: "#1e293b", borderRadius: 12,
          padding: "14px 16px", textAlign: "center",
        }}>
          <div style={{ fontSize: 22 }}>{s.icon}</div>
          <div style={{ color: "#f8fafc", fontWeight: 700, fontSize: 18, margin: "4px 0 2px" }}>
            {s.value}
          </div>
          <div style={{ color: "#64748b", fontSize: 11 }}>{s.label}</div>
        </div>
      ))}
    </div>
  );
}

// ── Frame Chart ───────────────────────────────────────────────────────────────
function FrameChart({ frames }) {
  if (!frames?.length) return null;

  const data = frames.map((f) => ({
    name:   f.frame_index,
    fake:   parseFloat((f.fake_probability * 100).toFixed(1)),
    isFake: f.is_fake,
  }));

  return (
    <div style={{ background: "#1e293b", borderRadius: 14, padding: "20px 16px", marginBottom: 24 }}>
      <h3 style={{ color: "#e2e8f0", marginBottom: 16, fontSize: 15 }}>
        📊 Frame-by-Frame Analysis
      </h3>
      <ResponsiveContainer width="100%" height={220}>
        <BarChart data={data} margin={{ top: 4, right: 8, left: -10, bottom: 4 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#334155" />
          <XAxis
            dataKey="name"
            tick={{ fill: "#64748b", fontSize: 10 }}
            label={{ value: "Frame #", position: "insideBottom", fill: "#64748b", dy: 10 }}
          />
          <YAxis domain={[0, 100]} tick={{ fill: "#64748b", fontSize: 10 }} unit="%" />
          <Tooltip
            contentStyle={{ background: "#0f172a", border: "1px solid #334155", borderRadius: 8 }}
            labelStyle={{ color: "#94a3b8" }}
            formatter={(v) => [`${v}%`, "Fake Probability"]}
          />
          <ReferenceLine
            y={50} stroke="#f59e0b" strokeDasharray="4 4"
            label={{ value: "Threshold 50%", fill: "#f59e0b", fontSize: 10 }}
          />
          <Bar dataKey="fake" radius={[4, 4, 0, 0]}>
            {data.map((d, i) => (
              <Cell key={i} fill={d.isFake ? "#ef4444" : "#22c55e"} />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>

      <div style={{ display: "flex", gap: 16, justifyContent: "center", marginTop: 8 }}>
        {[
          ["#ef4444", "Fake Frame"],
          ["#22c55e", "Real Frame"],
          ["#f59e0b", "Threshold (50%)"],
        ].map(([c, l]) => (
          <div key={l} style={{ display: "flex", alignItems: "center", gap: 5 }}>
            <div style={{ width: 12, height: 12, borderRadius: 2, background: c }} />
            <span style={{ color: "#64748b", fontSize: 11 }}>{l}</span>
          </div>
        ))}
      </div>
    </div>
  );
}

// ── Frame Table ───────────────────────────────────────────────────────────────
function FrameTable({ frames }) {
  if (!frames?.length) return null;

  return (
    <div style={{
      background: "#1e293b", borderRadius: 14,
      padding: "20px 16px", marginBottom: 24, overflowX: "auto",
    }}>
      <h3 style={{ color: "#e2e8f0", marginBottom: 14, fontSize: 15 }}>
        🔍 Frame Detail Table
      </h3>
      <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 13 }}>
        <thead>
          <tr style={{ borderBottom: "1px solid #334155" }}>
            {["Frame #", "Fake %", "Real %", "Faces", "Result"].map((h) => (
              <th key={h} style={{
                color: "#64748b", padding: "8px 12px",
                textAlign: "center", fontWeight: 600,
              }}>
                {h}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {frames.map((f, i) => (
            <tr key={i} style={{
              borderBottom: "1px solid #0f172a",
              background: i % 2 ? "#0f172a" : "transparent",
            }}>
              <td style={{ color: "#94a3b8", padding: "7px 12px", textAlign: "center" }}>{f.frame_index}</td>
              <td style={{ color: "#ef4444",  padding: "7px 12px", textAlign: "center" }}>{fmtPct(f.fake_probability)}</td>
              <td style={{ color: "#22c55e",  padding: "7px 12px", textAlign: "center" }}>{fmtPct(f.real_probability)}</td>
              <td style={{ color: "#94a3b8",  padding: "7px 12px", textAlign: "center" }}>{f.faces_detected}</td>
              <td style={{ padding: "7px 12px", textAlign: "center" }}>
                <span style={{
                  background: f.is_fake ? "rgba(239,68,68,0.15)" : "rgba(34,197,94,0.15)",
                  color:      f.is_fake ? "#ef4444" : "#22c55e",
                  borderRadius: 99, padding: "2px 10px",
                  fontSize: 11, fontWeight: 600,
                }}>
                  {f.is_fake ? "FAKE" : "REAL"}
                </span>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

// ── Main App ──────────────────────────────────────────────────────────────────
export default function App() {
  const [file,     setFile]     = useState(null);
  const [jobId,    setJobId]    = useState(null);
  const [status,   setStatus]   = useState("idle");
  const [progress, setProgress] = useState(0);
  const [stage,    setStage]    = useState("");
  const [result,   setResult]   = useState(null);
  const [error,    setError]    = useState("");
  const pollRef = useRef(null);

  const reset = () => {
    clearInterval(pollRef.current);
    setFile(null); setJobId(null); setStatus("idle");
    setProgress(0); setStage(""); setResult(null); setError("");
  };

  const poll = useCallback((id) => {
    pollRef.current = setInterval(async () => {
      try {
        const { data } = await axios.get(`${API}/status/${id}`);
        setProgress(data.progress);
        setStage(data.stage);

        if (data.status === "done") {
          clearInterval(pollRef.current);
          const res = await axios.get(`${API}/result/${id}`);
          setResult(res.data);
          setStatus("done");
        } else if (data.status === "error") {
          clearInterval(pollRef.current);
          setError(data.error || "Analysis failed");
          setStatus("error");
        }
      } catch {
        clearInterval(pollRef.current);
        setError("Lost connection to server. Is backend running?");
        setStatus("error");
      }
    }, 1200);
  }, []);

  const handleAnalyze = async () => {
    if (!file) return;
    setStatus("uploading");
    setProgress(0);
    setStage("Uploading video...");
    setError("");
    try {
      const form = new FormData();
      form.append("file", file);
      const { data } = await axios.post(`${API}/analyze`, form, {
        headers: { "Content-Type": "multipart/form-data" },
      });
      setJobId(data.job_id);
      setStatus("processing");
      poll(data.job_id);
    } catch (e) {
      setError(e.response?.data?.detail || "Upload failed. Is the backend running?");
      setStatus("error");
    }
  };

  const busy = status === "uploading" || status === "processing";

  return (
    <div style={{
      minHeight: "100vh",
      background: "linear-gradient(135deg,#0f172a 0%,#1a0533 100%)",
      fontFamily: "'Segoe UI', system-ui, sans-serif",
      color: "#f8fafc",
    }}>

      {/* ── Header ── */}
      <div style={{
        borderBottom: "1px solid #1e293b",
        background: "rgba(15,23,42,0.8)",
        backdropFilter: "blur(12px)",
        padding: "16px 24px",
        display: "flex",
        alignItems: "center",
        gap: 12,
        position: "sticky", top: 0, zIndex: 10,
      }}>
        <span style={{ fontSize: 28 }}>🕵️</span>
        <div>
          <div style={{ fontWeight: 800, fontSize: 18, letterSpacing: 1 }}>DeepFake Detector</div>
          <div style={{ color: "#64748b", fontSize: 11 }}>AI-Powered Face-Swap Detection System</div>
        </div>
        <div style={{ marginLeft: "auto" }}>
          <span style={{
            background: "rgba(99,102,241,0.15)", border: "1px solid #6366f1",
            color: "#818cf8", borderRadius: 99, padding: "4px 12px", fontSize: 11,
          }}>
            🟢 API Connected
          </span>
        </div>
      </div>

      <div style={{ maxWidth: 820, margin: "0 auto", padding: "32px 20px" }}>

        {/* ── Upload Card ── */}
        {status === "idle" && (
          <div style={{
            background: "rgba(30,41,59,0.7)", borderRadius: 20,
            padding: 28, marginBottom: 24, border: "1px solid #1e293b",
          }}>
            <h2 style={{ marginBottom: 20, fontSize: 18, color: "#e2e8f0" }}>
              📤 Upload Video for Analysis
            </h2>

            <UploadZone onFile={setFile} disabled={busy} />

            {file && (
              <div style={{
                marginTop: 16, background: "#0f172a", borderRadius: 10,
                padding: "12px 16px", display: "flex", alignItems: "center", gap: 12,
              }}>
                <span style={{ fontSize: 24 }}>🎥</span>
                <div style={{ flex: 1 }}>
                  <div style={{ color: "#e2e8f0", fontWeight: 600, fontSize: 14 }}>{file.name}</div>
                  <div style={{ color: "#475569", fontSize: 12 }}>
                    {(file.size / 1024 / 1024).toFixed(2)} MB
                  </div>
                </div>
                <button onClick={reset} style={{
                  background: "none", border: "none",
                  color: "#ef4444", cursor: "pointer", fontSize: 18,
                }}>✕</button>
              </div>
            )}

            <button
              onClick={handleAnalyze}
              disabled={!file || busy}
              style={{
                marginTop: 20, width: "100%", padding: "14px 0",
                background: !file ? "#1e293b" : "linear-gradient(90deg,#6366f1,#8b5cf6)",
                color: !file ? "#475569" : "white",
                border: "none", borderRadius: 12, fontSize: 16,
                fontWeight: 700, cursor: !file ? "not-allowed" : "pointer",
                transition: "all 0.2s",
                boxShadow: file ? "0 0 20px rgba(99,102,241,0.4)" : "none",
              }}
            >
              🔍 Analyze Video
            </button>
          </div>
        )}

        {/* ── Processing ── */}
        {busy && (
          <div style={{
            background: "rgba(30,41,59,0.7)", borderRadius: 20,
            padding: 28, border: "1px solid #1e293b", marginBottom: 24,
          }}>
            <h2 style={{ fontSize: 18, color: "#e2e8f0", marginBottom: 8 }}>⚙️ Analyzing Video...</h2>
            <div style={{ color: "#64748b", fontSize: 13, marginBottom: 4 }}>
              File: <span style={{ color: "#94a3b8" }}>{file?.name}</span>
            </div>
            <ProgressBar value={progress} stage={stage} />
            <div style={{ color: "#475569", fontSize: 12, marginTop: 16, textAlign: "center" }}>
              This may take 30–90 seconds depending on video length
            </div>
          </div>
        )}

        {/* ── Error ── */}
        {status === "error" && (
          <div style={{
            background: "rgba(239,68,68,0.1)", border: "1px solid #ef4444",
            borderRadius: 16, padding: 24, marginBottom: 24, textAlign: "center",
          }}>
            <div style={{ fontSize: 36, marginBottom: 8 }}>❌</div>
            <div style={{ color: "#ef4444", fontWeight: 700, fontSize: 16, marginBottom: 6 }}>
              Analysis Failed
            </div>
            <div style={{ color: "#94a3b8", fontSize: 13, marginBottom: 16 }}>{error}</div>
            <button onClick={reset} style={{
              background: "#ef4444", color: "white", border: "none",
              borderRadius: 10, padding: "10px 24px", cursor: "pointer", fontWeight: 600,
            }}>
              Try Again
            </button>
          </div>
        )}

        {/* ── Results ── */}
        {status === "done" && result && (
          <div>
            <VerdictCard result={result} />

            {result.thumb_url && (
              <div style={{
                marginBottom: 24, borderRadius: 14,
                overflow: "hidden", border: "2px solid #1e293b",
              }}>
                <img
                  src={`${API}${result.thumb_url}`}
                  alt="Analyzed frame with face detection"
                  style={{ width: "100%", maxHeight: 320, objectFit: "cover", display: "block" }}
                />
              </div>
            )}

            <StatGrid result={result} />
            <FrameChart frames={result.frame_results} />
            <FrameTable frames={result.frame_results} />

            <div style={{ display: "flex", gap: 12, marginBottom: 32 }}>
              <a
                href={`${API}${result.report_url}`}
                target="_blank"
                rel="noreferrer"
                style={{
                  flex: 1, display: "block", textAlign: "center",
                  background: "linear-gradient(90deg,#6366f1,#8b5cf6)",
                  color: "white", borderRadius: 12, padding: "13px 0",
                  fontWeight: 700, textDecoration: "none", fontSize: 15,
                  boxShadow: "0 0 16px rgba(99,102,241,0.4)",
                }}
              >
                📄 Download PDF Report
              </a>
              <button
                onClick={reset}
                style={{
                  flex: 1, background: "#1e293b", color: "#94a3b8",
                  border: "1px solid #334155", borderRadius: 12,
                  padding: "13px 0", cursor: "pointer",
                  fontWeight: 600, fontSize: 15,
                }}
              >
                🔄 Analyze Another Video
              </button>
            </div>
          </div>
        )}

        {/* ── Footer ── */}
        <div style={{ textAlign: "center", color: "#334155", fontSize: 12, paddingBottom: 16 }}>
          DeepFake Detector • AI & Machine Learning Hackathon • EfficientNet + FastAPI + React
        </div>

      </div>
    </div>
  );
}
