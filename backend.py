"""
==============================================================================
 FILE: backend.py
 ROLE: Custom REST API Backend — Real-Time Crowd Management System
 STACK: FastAPI + SQLAlchemy ORM + SQLite (crowd_data.db)

 ENDPOINTS:
   POST /api/alerts        — Receive a crowd-alert payload and persist to DB
   GET  /api/alerts        — Return all stored alerts, newest first
   GET  /api/latest-alert  — Return only the most recent alert
   GET  /video-feed        — Stream live CCTV frames as MJPEG to browser
   GET  /                  — Serve the main dashboard HTML page

 HOW TO RUN (Terminal 1):
   uvicorn backend:app --reload --port 8000
==============================================================================
"""

from datetime import datetime
from typing import List
import threading
import cv2
from ultralytics import YOLO

from fastapi import FastAPI, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel
from sqlalchemy import Column, Integer, String, DateTime, create_engine, desc
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

# ─────────────────────────────────────────────
# 1. DATABASE SETUP
# ─────────────────────────────────────────────

DATABASE_URL = "sqlite:///./crowd_data.db"

engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


class Base(DeclarativeBase):
    pass


class AlertModel(Base):
    """ORM model for crowd alert events."""
    __tablename__ = "alerts"

    id        = Column(Integer, primary_key=True, index=True, autoincrement=True)
    camera_id = Column(String(64),  nullable=False)
    location  = Column(String(128), nullable=False)
    count     = Column(Integer,     nullable=False)
    timestamp = Column(DateTime,    default=datetime.utcnow, nullable=False)


Base.metadata.create_all(bind=engine)


# ─────────────────────────────────────────────
# 2. PYDANTIC SCHEMAS
# ─────────────────────────────────────────────

class AlertCreate(BaseModel):
    camera_id: str
    location:  str
    count:     int


class AlertResponse(BaseModel):
    id:        int
    camera_id: str
    location:  str
    count:     int
    timestamp: datetime
    model_config = {"from_attributes": True}


# ─────────────────────────────────────────────
# 3. FASTAPI APP
# ─────────────────────────────────────────────

app = FastAPI(title="Crowd Management API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


# ─────────────────────────────────────────────
# 4. VIDEO STREAMING SETUP
# ─────────────────────────────────────────────

# Global frame buffer — cctv_pipeline writes here, /video-feed reads from here
latest_frame = None
frame_lock   = threading.Lock()

# Constants (must match cctv_pipeline.py)
CROWD_LIMIT     = 15
PERSON_CLASS_ID = 0
VIDEO_PATH      = "crowd_feed.mp4"
MODEL_WEIGHTS   = "yolov8n.pt"
COLOR_GREEN     = (0, 220, 0)
COLOR_RED       = (0, 0, 255)
COLOR_WHITE     = (255, 255, 255)
COLOR_DARK      = (30, 30, 30)
FONT            = cv2.FONT_HERSHEY_DUPLEX


def draw_overlays(frame, person_count: int, is_critical: bool):
    """Draw HUD overlays on the video frame."""
    frame_h, frame_w = frame.shape[:2]
    badge_color = COLOR_RED if is_critical else COLOR_GREEN

    # Count badge
    cv2.rectangle(frame, (10, 10), (340, 75), COLOR_DARK, -1)
    cv2.rectangle(frame, (10, 10), (340, 75), badge_color, 2)
    cv2.putText(frame, f"Persons Detected: {person_count}", (20, 38),
                FONT, 0.65, badge_color, 2)
    cv2.putText(frame, f"Crowd Limit: {CROWD_LIMIT}", (20, 62),
                FONT, 0.65, COLOR_WHITE, 1)

    # Critical banner
    if is_critical:
        banner = "!! CRITICAL OVERCROWDING DETECTED !!"
        (tw, th), bl = cv2.getTextSize(banner, FONT, 1.0, 2)
        x = (frame_w - tw) // 2
        y = frame_h // 2
        p = 14
        cv2.rectangle(frame, (x-p, y-th-p), (x+tw+p, y+bl+p), COLOR_DARK, -1)
        cv2.rectangle(frame, (x-p, y-th-p), (x+tw+p, y+bl+p), COLOR_RED, 3)
        cv2.putText(frame, banner, (x, y), FONT, 1.0, COLOR_RED, 2)
        cv2.rectangle(frame, (3, 3), (frame_w-3, frame_h-3), COLOR_RED, 6)

    # Camera label
    cv2.putText(frame, "CAM-01 | Main Entrance",
                (frame_w - 320, 30), FONT, 0.55, COLOR_WHITE, 1)


def run_video_pipeline():
    """
    Runs YOLOv8 on crowd_feed.mp4 in a background thread.
    Writes annotated frames into the global latest_frame buffer
    so the /video-feed endpoint can stream them to the browser.
    Also POSTs alerts to the backend with a 10-second cooldown.
    """
    global latest_frame

    import time
    import requests as req

    print("[VIDEO] Loading YOLOv8 model...")
    model = YOLO(MODEL_WEIGHTS)
    print("[VIDEO] Model loaded. Processing video...")

    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print(f"[VIDEO] ERROR: Cannot open '{VIDEO_PATH}'")
        return

    last_alert_time = 0.0

    while True:
        ret, frame = cap.read()
        if not ret:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue

        results = model(frame, classes=[PERSON_CLASS_ID], verbose=False)
        person_count = len(results[0].boxes)
        is_critical  = person_count > CROWD_LIMIT

        annotated = results[0].plot()
        draw_overlays(annotated, person_count, is_critical)

        # Write to global frame buffer
        with frame_lock:
            latest_frame = annotated.copy()

        # POST alert with cooldown
        if is_critical:
            now = time.time()
            if now - last_alert_time >= 10:
                try:
                    req.post(
                        "http://127.0.0.1:8000/api/alerts",
                        json={
                            "camera_id": "CAM-01",
                            "location":  "Main Entrance",
                            "count":     person_count
                        },
                        timeout=3
                    )
                    last_alert_time = now
                    print(f"[VIDEO] Alert posted. Count={person_count}")
                except Exception as e:
                    print(f"[VIDEO] Alert post failed: {e}")

    cap.release()


# Start video pipeline in background thread when server starts
video_thread = threading.Thread(target=run_video_pipeline, daemon=True)
video_thread.start()


# ─────────────────────────────────────────────
# 5. VIDEO STREAM ENDPOINT
# ─────────────────────────────────────────────

def generate_frames():
    """
    Generator that yields JPEG-encoded frames from the global buffer
    in multipart format — this is the standard MJPEG streaming protocol
    that browsers can display natively in an <img> tag.
    """
    import time
    while True:
        with frame_lock:
            frame = latest_frame

        if frame is None:
            time.sleep(0.05)
            continue

        _, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" +
            buffer.tobytes() +
            b"\r\n"
        )
        time.sleep(0.033)  # ~30fps


@app.get("/video-feed")
def video_feed():
    """Streams live annotated CCTV frames as MJPEG to the browser."""
    return StreamingResponse(
        generate_frames(),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )


# ─────────────────────────────────────────────
# 6. ALERT API ROUTES
# ─────────────────────────────────────────────

@app.post("/api/alerts", response_model=AlertResponse, status_code=201)
def create_alert(payload: AlertCreate, db: Session = Depends(get_db)):
    """Receives alert from CCTV pipeline and saves to DB."""
    new_alert = AlertModel(
        camera_id = payload.camera_id,
        location  = payload.location,
        count     = payload.count,
        timestamp = datetime.utcnow()
    )
    db.add(new_alert)
    db.commit()
    db.refresh(new_alert)
    print(
        f"\n[ALERT] ID={new_alert.id} | "
        f"Location='{new_alert.location}' | "
        f"Count={new_alert.count} | "
        f"Time={new_alert.timestamp.strftime('%Y-%m-%d %H:%M:%S')} UTC"
    )
    return new_alert


@app.get("/api/alerts", response_model=List[AlertResponse])
def get_alerts(db: Session = Depends(get_db)):
    """Returns all alerts sorted newest first."""
    return db.query(AlertModel).order_by(desc(AlertModel.timestamp)).all()


@app.get("/api/latest-alert", response_model=AlertResponse)
def get_latest_alert(db: Session = Depends(get_db)):
    """Returns only the most recent alert."""
    alert = db.query(AlertModel).order_by(desc(AlertModel.timestamp)).first()
    if not alert:
        from fastapi import HTTPException
        raise HTTPException(status_code=404, detail="No alerts yet.")
    return alert


@app.get("/health")
def health_check():
    return {"status": "ok", "message": "Crowd Management API is running."}


# ─────────────────────────────────────────────
# 7. SERVE DASHBOARD HTML
# ─────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
def serve_dashboard():
    """Serves the main dashboard HTML page."""
    with open("index.html", "r", encoding="utf-8") as f:
        return f.read()
