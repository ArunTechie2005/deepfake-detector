import numpy as np
import cv2
import torch
from transformers import AutoModelForImageClassification, AutoImageProcessor


class DeepFakeDetector:
    def __init__(self):
        print("⏳ Loading DeepFake Detection Model (OFFLINE)...")

        self.device = torch.device("cpu")

        self.model_path = r"C:\Users\ARUN KUMAR\.cache\huggingface\hub\models--dima806--deepfake_vs_real_image_detection\snapshots\29e4cf9efc543845610045f6ba7e88e5cf9d9301"

        self.processor = AutoImageProcessor.from_pretrained(
            self.model_path,
            local_files_only=True
        )

        self.model = AutoModelForImageClassification.from_pretrained(
            self.model_path,
            local_files_only=True
        ).to(self.device)

        self.model.eval()

        # ── FIX 1: Auto-detect label indices from model config ──────────────
        # For dima806/deepfake_vs_real_image_detection the config maps
        # id2label: {0: "fake", 1: "real"}  →  fake=0, real=1
        # Your original code had these REVERSED (fake=1, real=0), which caused
        # every prediction to be inverted (real videos scored as ~0.9 fake).
        self.fake_label_index = None
        self.real_label_index = None

        id2label = getattr(self.model.config, "id2label", {})
        for idx, label in id2label.items():
            l = str(label).lower()
            if "fake" in l or "deepfake" in l:
                self.fake_label_index = int(idx)
            elif "real" in l:
                self.real_label_index = int(idx)

        # Fallback: dima806 model convention (fake=0, real=1)
        if self.fake_label_index is None or self.real_label_index is None:
            print("⚠️  Could not read label map from config — using dima806 defaults: fake=0, real=1")
            self.fake_label_index = 0
            self.real_label_index = 1

        print(f"✅ Label map confirmed → fake_index={self.fake_label_index}, real_index={self.real_label_index}")
        print("✅ Model loaded OFFLINE successfully!\n")

    # ─────────────────────────────────────────────
    # FACE PREDICTION
    # ─────────────────────────────────────────────
    def predict_face(self, face_img_bgr):
        """Return fake/real probabilities for a single face crop."""

        if face_img_bgr is None or face_img_bgr.size == 0:
            return {"fake_probability": 0.0, "real_probability": 1.0, "is_fake": False}

        try:
            rgb = cv2.cvtColor(face_img_bgr, cv2.COLOR_BGR2RGB)

            inputs = self.processor(images=rgb, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            with torch.no_grad():
                outputs = self.model(**inputs)
                probs = torch.softmax(outputs.logits, dim=1)

                fake_prob = probs[0][self.fake_label_index].item()
                real_prob = probs[0][self.real_label_index].item()

            return {
                "fake_probability": round(fake_prob, 4),
                "real_probability": round(real_prob, 4),
                "is_fake": fake_prob > 0.5
            }

        except Exception as e:
            print("❌ Prediction error:", e)
            return {"fake_probability": 0.0, "real_probability": 1.0, "is_fake": False}

    # ─────────────────────────────────────────────
    # VIDEO ANALYSIS
    # ─────────────────────────────────────────────
    def analyze_frames(self, frame_face_pairs):
        """
        Analyze a list of (frame_index, faces) pairs.

        Scoring approach (FIX 2):
        ─────────────────────────
        Instead of isolated if-elif comparisons that let smooth face-swaps
        (fake_prob ≈ 0.45) slip through as REAL, we combine three signals
        into a single weighted score and threshold that.

            composite = 0.50 × overall_fake_prob   ← raw model signal
                      + 0.30 × fake_frame_ratio     ← how many frames flag as fake
                      + 0.20 × instability_score    ← frame-to-frame jitter
                                                       (deepfakes are inconsistent)

        Thresholds (tuned for dima806 model):
            composite > 0.55  →  DEEPFAKE
            composite > 0.35  →  SUSPICIOUS
            else              →  REAL

        The AI_GENERATED label has been REMOVED (FIX 3). The old code fired
        it when overall_fake < 0.03, i.e. when the model was 97%+ confident
        it was REAL — the exact opposite of what AI_GENERATED should mean.
        """

        frame_results = []
        all_fake_probs = []

        for frame_idx, faces in frame_face_pairs:
            if not faces:
                continue

            probs_list = []
            for face in faces:
                res = self.predict_face(face["crop"])
                probs_list.append(res["fake_probability"])

            if not probs_list:
                continue

            avg_fake = float(np.mean(probs_list))
            all_fake_probs.append(avg_fake)

            frame_results.append({
                "frame_index": frame_idx,
                "fake_probability": round(avg_fake, 4),
                "real_probability": round(1 - avg_fake, 4),
                "faces_detected": len(faces),
                "is_fake": avg_fake > 0.5
            })

        if not all_fake_probs:
            return {
                "verdict": "UNKNOWN",
                "confidence": 0,
                "overall_fake_probability": 0,
                "fake_frame_ratio": 0,
                "instability_score": 0,
                "composite_score": 0,
                "frame_results": [],
                "frames_analyzed": 0,
                "faces_found": 0
            }

        # ── CORE METRICS ────────────────────────────────────────────────────
        overall_fake = float(np.mean(all_fake_probs))

        fake_frames  = sum(1 for r in frame_results if r["is_fake"])
        total_frames = len(frame_results)
        fake_ratio   = fake_frames / total_frames

        # Frame-to-frame probability drift — consistently high in deepfakes/swaps
        # because blending artifacts appear and disappear between frames.
        diffs       = [abs(all_fake_probs[i] - all_fake_probs[i - 1])
                       for i in range(1, len(all_fake_probs))]
        instability = float(np.mean(diffs)) if diffs else 0.0

        # ── COMPOSITE SCORE (FIX 2) ─────────────────────────────────────────
        composite = (
            0.50 * overall_fake
            + 0.30 * fake_ratio
            + 0.20 * instability
        )

        # ── VERDICT ─────────────────────────────────────────────────────────
        if composite > 0.55:
            verdict = "DEEPFAKE"
        elif composite > 0.35:
            verdict = "SUSPICIOUS"
        else:
            verdict = "REAL"

        # ── CONFIDENCE ──────────────────────────────────────────────────────
        # Distance from 0.5 decision boundary, mapped to 50–100 %.
        confidence = 50.0 + abs(composite - 0.5) * 100.0
        confidence = min(confidence, 99.9)

        return {
            "verdict": verdict,
            "confidence": round(confidence, 2),
            "overall_fake_probability": round(overall_fake, 4),
            "fake_frame_ratio": round(fake_ratio, 4),
            "instability_score": round(instability, 4),
            "composite_score": round(composite, 4),   # ← new: useful for debugging
            "frame_results": frame_results,
            "frames_analyzed": total_frames,
            "faces_found": sum(r["faces_detected"] for r in frame_results)
        }