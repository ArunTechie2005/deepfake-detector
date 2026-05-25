from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import uvicorn
import shutil
import os
import uuid
import json
import time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from pathlib import Path
from datetime import datetime

from face_extractor import FaceExtractor
from detector import DeepFakeDetector
from report_generator import generate_pdf_report

# ─────────────────────────────────────────────
#  App Setup
# ─────────────────────────────────────────────
app = FastAPI(title="DeepFake Detector API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Folders
UPLOAD_DIR  = Path("uploads")
OUTPUT_DIR  = Path("outputs")
UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

# Mount outputs so frontend can fetch charts / PDFs via URL
app.mount("/outputs", StaticFiles(directory="outputs"), name="outputs")

# ─────────────────────────────────────────────
#  Load AI Models once at startup
# ─────────────────────────────────────────────
print("🚀 Loading AI models...")
face_extractor = FaceExtractor()
detector       = DeepFakeDetector()
print("✅ All models ready!")

# In-memory job store  {job_id: {...}}
jobs = {}

# ─────────────────────────────────────────────
#  Helper: Generate timeline chart
# ─────────────────────────────────────────────
def generate_chart(frame_results: list, job_id: str) -> str:
    if not frame_results:
        return None

    frames      = [r["frame_index"]       for r in frame_results]
    fake_probs  = [r["fake_probability"]  for r in frame_results]
    colors_bars = ["#dc2626" if p > 0.5 else "#16a34a" for p in fake_probs]

    fig, ax = plt.subplots(figsize=(12, 4))
    fig.patch.set_facecolor('#0f172a')
    ax.set_facecolor('#1e293b')

    ax.bar(range(len(frames)), fake_probs, color=colors_bars, alpha=0.85, width=0.7)
    ax.axhline(y=0.5, color='#f59e0b', linestyle='--', linewidth=1.5, label='Decision Threshold (0.5)')

    ax.set_xlabel("Frame Index", color='white', fontsize=11)
    ax.set_ylabel("Fake Probability", color='white', fontsize=11)
    ax.set_title("Frame-by-Frame DeepFake Analysis", color='white', fontsize=13, fontweight='bold')
    ax.tick_params(colors='white')
    ax.set_ylim(0, 1)

    for spine in ax.spines.values():
        spine.set_edgecolor('#334155')

    fake_patch = mpatches.Patch(color='#dc2626', label='Fake Frame')
    real_patch = mpatches.Patch(color='#16a34a', label='Real Frame')
    ax.legend(handles=[fake_patch, real_patch, ax.get_lines()[0]],
              facecolor='#1e293b', labelcolor='white', fontsize=9)

    # x-tick labels — show actual frame numbers spaced out
    step = max(1, len(frames) // 10)
    ax.set_xticks(range(0, len(frames), step))
    ax.set_xticklabels([str(frames[i]) for i in range(0, len(frames), step)], color='white')

    plt.tight_layout()
    chart_path = str(OUTPUT_DIR / f"{job_id}_chart.png")
    plt.savefig(chart_path, dpi=120, bbox_inches='tight', facecolor='#0f172a')
    plt.close()
    return chart_path


# ─────────────────────────────────────────────
#  Helper: Generate annotated thumbnail
# ─────────────────────────────────────────────
def generate_thumbnail(frames_with_faces, job_id: str, verdict: str) -> str:
    try:
        import cv2
        # Pick the first frame that has faces
        best_frame = None
        best_faces = []
        for frame_idx, frame, faces in frames_with_faces:
            if faces:
                best_frame = frame.copy()
                best_faces = faces
                break
        if best_frame is None and frames_with_faces:
            best_frame = frames_with_faces[0][1].copy()

        if best_frame is None:
            return None

        # color = (220, 38, 38) if verdict == "DEEPFAKE" else (22, 163, 74)
        color = (22, 163, 74) if verdict == "REAL" else (220, 38, 38)

        for face in best_faces:
            x, y, fw, fh = face["bbox"]
            cv2.rectangle(best_frame, (x, y), (x+fw, y+fh), color, 3)
            label = f"{'FAKE' if verdict == 'DEEPFAKE' else 'REAL'} {round(face['confidence']*100)}%"
            cv2.putText(best_frame, label, (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        # Add verdict banner
        h, w = best_frame.shape[:2]
        overlay = best_frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 50), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, best_frame, 0.4, 0, best_frame)
        cv2.putText(best_frame, f"VERDICT: {verdict}", (10, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)

        thumb_path = str(OUTPUT_DIR / f"{job_id}_thumb.jpg")
        cv2.imwrite(thumb_path, best_frame)
        return thumb_path
    except Exception as e:
        print("Thumbnail error:", e)
        return None


# ─────────────────────────────────────────────
#  Background Analysis Task
# ─────────────────────────────────────────────
def run_analysis(job_id: str, video_path: str, filename: str):
    try:
        jobs[job_id]["status"]   = "processing"
        jobs[job_id]["progress"] = 5
        jobs[job_id]["stage"]    = "Extracting frames..."

        # 1. Extract frames
        frames, fps, total_frames, duration = face_extractor.extract_frames(video_path, max_frames=30)

        if not frames:
            jobs[job_id]["status"] = "error"
            jobs[job_id]["error"]  = "No frames extracted from video. Try a different file."
            return

        jobs[job_id]["progress"] = 20
        jobs[job_id]["stage"]    = f"Detected {len(frames)} frames. Detecting faces..."

        # 2. Detect faces in each frame
        frame_face_pairs  = []   # for detector
        frames_with_faces = []   # for thumbnail (includes raw frame)

        for i, (frame_idx, frame) in enumerate(frames):
            faces = face_extractor.extract_faces(frame)
            frame_face_pairs.append((frame_idx, faces))
            frames_with_faces.append((frame_idx, frame, faces))

            progress = 20 + int((i + 1) / len(frames) * 40)
            jobs[job_id]["progress"] = progress
            jobs[job_id]["stage"]    = f"Analyzing frame {i+1}/{len(frames)}..."

        jobs[job_id]["progress"] = 65
        jobs[job_id]["stage"]    = "Running deepfake detection model..."

        # 3. Run AI detection
        result = detector.analyze_frames(frame_face_pairs)

        jobs[job_id]["progress"] = 80
        jobs[job_id]["stage"]    = "Generating visualizations..."

        # 4. Generate chart
        chart_path = generate_chart(result["frame_results"], job_id)

        # 5. Generate thumbnail
        thumb_path = generate_thumbnail(frames_with_faces, job_id, result["verdict"])

        jobs[job_id]["progress"] = 90
        jobs[job_id]["stage"]    = "Generating PDF report..."

        # 6. PDF report
        pdf_path = str(OUTPUT_DIR / f"{job_id}_report.pdf")
        generate_pdf_report(result, filename, pdf_path)

        jobs[job_id]["progress"] = 100
        jobs[job_id]["stage"]    = "Complete!"
        jobs[job_id]["status"]   = "done"
        jobs[job_id]["result"]   = {
            **result,
            "video_info": {
                "filename": filename,
                "fps": round(fps, 2),
                "total_frames": total_frames,
                "duration_seconds": round(duration, 2)
            },
            "chart_url":  f"/outputs/{job_id}_chart.png"  if chart_path else None,
            "thumb_url":  f"/outputs/{job_id}_thumb.jpg"  if thumb_path else None,
            "report_url": f"/outputs/{job_id}_report.pdf",
        }

        # Cleanup uploaded video
        os.remove(video_path)

    except Exception as e:
        jobs[job_id]["status"] = "error"
        jobs[job_id]["error"]  = str(e)
        print(f"❌ Analysis error for job {job_id}: {e}")


# ─────────────────────────────────────────────
#  API Routes
# ─────────────────────────────────────────────

@app.get("/")
def root():
    return {"message": "DeepFake Detector API is running 🚀", "version": "1.0.0"}


@app.post("/analyze")
async def analyze_video(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...)
):
    # Validate file type
    allowed = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
    ext = Path(file.filename).suffix.lower()
    if ext not in allowed:
        raise HTTPException(status_code=400, detail=f"Unsupported format: {ext}. Use mp4/avi/mov/mkv/webm")

    # Save uploaded file
    job_id    = str(uuid.uuid4())[:8]
    save_path = str(UPLOAD_DIR / f"{job_id}{ext}")

    with open(save_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    # Register job
    jobs[job_id] = {
        "job_id":   job_id,
        "filename": file.filename,
        "status":   "queued",
        "progress": 0,
        "stage":    "Queued...",
        "result":   None,
        "error":    None,
        "created":  datetime.now().isoformat()
    }

    # Run in background
    background_tasks.add_task(run_analysis, job_id, save_path, file.filename)

    return {"job_id": job_id, "message": "Analysis started", "filename": file.filename}


@app.get("/status/{job_id}")
def get_status(job_id: str):
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    job = jobs[job_id]
    return {
        "job_id":   job_id,
        "status":   job["status"],
        "progress": job["progress"],
        "stage":    job["stage"],
        "error":    job.get("error"),
    }


from fastapi.responses import JSONResponse  # make sure this is imported

@app.get("/result/{job_id}")
def get_result(job_id: str):
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")

    job = jobs[job_id]

    if job["status"] != "done":
        return {
            "status": job["status"],
            "message": "Processing not complete yet"
        }

    if job.get("result") is None:
        return {
            "status": "error",
            "message": "Result not generated properly"
        }

    return JSONResponse(content=job["result"])


@app.get("/report/{job_id}")
def download_report(job_id: str):
    pdf_path = OUTPUT_DIR / f"{job_id}_report.pdf"
    if not pdf_path.exists():
        raise HTTPException(status_code=404, detail="Report not found")
    return FileResponse(str(pdf_path), media_type="application/pdf",
                        filename=f"deepfake_report_{job_id}.pdf")


@app.get("/jobs")
def list_jobs():
    return [{"job_id": k, "filename": v["filename"],
             "status": v["status"], "created": v["created"]} for k, v in jobs.items()]


@app.delete("/jobs/{job_id}")
def delete_job(job_id: str):
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    # Remove output files
    for suffix in ["_chart.png", "_thumb.jpg", "_report.pdf"]:
        f = OUTPUT_DIR / f"{job_id}{suffix}"
        if f.exists():
            f.unlink()
    del jobs[job_id]
    return {"message": f"Job {job_id} deleted"}


# ─────────────────────────────────────────────
#  Run server
# ─────────────────────────────────────────────
if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)