from face_extractor import FaceExtractor
from detector import DeepFakeDetector

video_path = "uploads/test.mp4"

extractor = FaceExtractor()
detector = DeepFakeDetector()

frames, fps, total_frames, duration = extractor.extract_frames(video_path)

frame_face_pairs = []

for idx, frame in frames:
    faces = extractor.extract_faces(frame)
    frame_face_pairs.append((idx, faces))

result = detector.analyze_frames(frame_face_pairs)

print("\nFINAL RESULT:")
print(result)