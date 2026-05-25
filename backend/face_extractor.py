import cv2
import numpy as np


class FaceExtractor:
    def __init__(self):
        # Load OpenCV Haar Cascade
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )

    def extract_frames(self, video_path: str, max_frames: int = 30):
        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            print("❌ Error: Cannot open video:", video_path)
            return [], 0, 0, 0

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        duration = total_frames / fps if fps > 0 else 0

        if total_frames == 0:
            print("❌ No frames found")
            cap.release()
            return [], fps, 0, 0

        indices = np.linspace(0, total_frames - 1, min(max_frames, total_frames), dtype=int)

        frames = []
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ret, frame = cap.read()
            if ret and frame is not None:
                frames.append((int(idx), frame))

        cap.release()
        return frames, fps, total_frames, duration

    def extract_faces(self, frame, padding=0.3):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        h, w = frame.shape[:2]

        detections = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.3,
            minNeighbors=5,
            minSize=(30, 30)
        )

        faces = []

        for (x, y, fw, fh) in detections:
            # Add padding
            px = int(padding * fw)
            py = int(padding * fh)

            x1 = max(0, x - px)
            y1 = max(0, y - py)
            x2 = min(w, x + fw + px)
            y2 = min(h, y + fh + py)

            face_crop = frame[y1:y2, x1:x2]

            if face_crop.size == 0:
                continue

            face_resized = cv2.resize(face_crop, (224, 224))

            faces.append({
                "crop": face_resized,
                "bbox": (x1, y1, x2 - x1, y2 - y1),
                # "confidence": 1.0
                "confidence": round(min(1.0, (fw * fh) / (w * h) * 10), 2)
            })

        return faces