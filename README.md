# 🕵️ DeepFake Detection System

An AI-powered web application that detects whether a video is REAL or DEEPFAKE using frame-by-frame analysis, visualization, and report generation.

---

## 🚀 Features

- 🎥 Upload video for analysis
- 🧠 AI-based deepfake detection
- 📊 Frame-by-frame probability chart
- 🔍 Detailed frame analysis table
- 🖼️ Thumbnail preview
- 📄 Downloadable PDF report
- ⚡ FastAPI backend + React frontend

---

## 📁 Project Structure
deepfake-detector/
│
├── backend/ # FastAPI + AI model
├── frontend/ # React UI
├── README.md


---

## ⚙️ BACKEND SETUP (IMPORTANT)

### 1. Go to project folder

```bash
cd C:\Users\ARUN KUMAR\OneDrive\Desktop\deepfake-detector

2. Create Virtual Environment
python -m venv venv

3. Activate Virtual Environment
venv\Scripts\activate.bat

4. Install Dependencies
pip install fastapi uvicorn opencv-python torch torchvision timm numpy pillow matplotlib

5. Run Backend Server
cd backend
python main.py

✅ Backend will run on:
http://localhost:8000


 FRONTEND SETUP

 1. Open new terminal
cd C:\Users\ARUN KUMAR\OneDrive\Desktop\deepfake-detector\frontend
2. Install Dependencies
npm install
npm install axios recharts lucide-react
3. Start Frontend
npm start
✅ Frontend will open at:
http://localhost:3000

HOW TO USE
Open frontend UI (localhost:3000)
Upload a video file (mp4, avi, mov, mkv, webm)
Click Analyze Video
Wait for processing
View:
Verdict (REAL / DEEPFAKE)
Confidence score
Frame analysis chart
Frame table
Thumbnail
Download PDF report


OUTPUT

The system generates:

📊 Chart (frame-level probability)
🖼️ Thumbnail image
📄 PDF report

Stored in:

backend/outputs/