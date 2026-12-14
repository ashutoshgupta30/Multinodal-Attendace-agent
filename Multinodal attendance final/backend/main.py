import os
from contextlib import asynccontextmanager
from typing import List, Optional

import cv2
import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, Field

from .core.ai_suggestions import AISuggestionEngine
from .core.analytics_service import AnalyticsService
from .core.audio_analysis import AudioAnalyzer
from .core.camera_service import CameraService
from .core.database import init_db
from .core.face_detection import FaceDetector
from .core.face_recognition import FaceRecognizer
from .core.llm_insights import InsightGenerator
from .core.recomendations_engine import RecommendationsEngine
from .core.teacher_profiles import TeacherProfileService

load_dotenv()

analytics_service = AnalyticsService()
audio_analyzer = AudioAnalyzer()
camera_service = CameraService()
face_detector = FaceDetector()
face_recognizer = FaceRecognizer(db_path=os.path.join(os.path.dirname(__file__), "student_db"))
ai_suggestions = AISuggestionEngine()
insight_generator = InsightGenerator()
recommendations_engine = RecommendationsEngine()
teacher_profiles = TeacherProfileService()

latest_state = {
    "session_id": 1,
    "audio": {"audio_status": "Quiet", "speech_ratio": 0.0, "noise_level_db": -60.0},
    "people": [],
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    sessions = analytics_service.list_sessions(limit=1)
    if not sessions:
        created = analytics_service.create_session(teacher_id="teacher_1", course_name="Live Classroom")
        latest_state["session_id"] = created["id"]
    else:
        latest_state["session_id"] = sessions[0]["id"]
    yield
    camera_service.stop()


app = FastAPI(
    title="Multimodal Attendance & Engagement Agent",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class SessionCreateRequest(BaseModel):
    teacher_id: str = "teacher_1"
    course_name: str = "General Session"


class PersonMetricInput(BaseModel):
    id: str = "student_1"
    attention: float = Field(default=80.0, ge=0.0, le=100.0)
    emotion: str = "neutral"


class MetricsRecordRequest(BaseModel):
    people: List[PersonMetricInput]


class RecommendationsRequest(BaseModel):
    people: List[dict] = Field(default_factory=list)
    speech_ratio: Optional[float] = None
    noise_level_db: Optional[float] = None


class SuggestionsRequest(BaseModel):
    engagement_score: str = "Medium"
    audio_status: str = "Normal"


class InsightsRequest(BaseModel):
    presence_score: float = 75.0
    speech_ratio: float = 0.3
    noise_level_db: float = -35.0


@app.get("/")
def serve_dashboard():
    index_path = os.path.join(os.path.dirname(__file__), "static", "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return {"message": "Multimodal Attendance Agent API is running", "docs": "/docs"}


@app.get("/api/health")
def health_check():
    return {
        "status": "ok",
        "active_session_id": latest_state["session_id"],
        "camera_running": camera_service.is_running,
        "registered_students": len(face_recognizer.list_registered_students()),
    }


@app.get("/api/sessions")
def list_sessions():
    return {"sessions": analytics_service.list_sessions()}


@app.post("/api/sessions")
def create_session(payload: SessionCreateRequest):
    session = analytics_service.create_session(teacher_id=payload.teacher_id, course_name=payload.course_name)
    latest_state["session_id"] = session["id"]
    return session


@app.get("/api/sessions/{session_id}/trends")
def get_session_trends(session_id: int):
    return analytics_service.get_session_trends(session_id)


@app.post("/api/sessions/{session_id}/metrics")
def record_session_metrics(session_id: int, payload: MetricsRecordRequest):
    people = [p.model_dump() for p in payload.people]
    latest_state["people"] = people
    saved = analytics_service.record_metrics(session_id, people)
    recs = recommendations_engine.generate_realtime_recommendations(
        {
            "people": people,
            "speech_ratio": latest_state["audio"].get("speech_ratio"),
            "noise_level_db": latest_state["audio"].get("noise_level_db"),
        }
    )
    return {"saved": saved, "recommendations": recs}


@app.post("/api/video/analyze-frame")
async def analyze_video_frame(file: UploadFile = File(...), session_id: Optional[int] = None):
    raw = await file.read()
    arr = np.frombuffer(raw, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=400, detail="Invalid image file")

    detections = face_detector.process_frame(frame)
    recognitions = face_recognizer.recognize(frame)

    people = []
    for idx, det in enumerate(detections):
        label = recognitions[idx]["student_id"] if idx < len(recognitions) else f"Student_{idx + 1}"
        people.append({"id": label, "attention": 85.0, "emotion": "focused", "bbox": det["bbox"]})

    target_session = session_id or latest_state["session_id"]
    if people:
        analytics_service.record_metrics(target_session, people)
    latest_state["people"] = people

    recs = recommendations_engine.generate_realtime_recommendations(
        {
            "people": people,
            "speech_ratio": latest_state["audio"].get("speech_ratio"),
            "noise_level_db": latest_state["audio"].get("noise_level_db"),
        }
    )

    return {
        "session_id": target_session,
        "faces_detected": len(detections),
        "detections": detections,
        "recognitions": recognitions,
        "people": people,
        "recommendations": recs,
    }


@app.get("/api/students")
def list_students():
    return {"students": face_recognizer.list_registered_students()}


@app.post("/api/students/register")
async def register_student(student_id: str = Form(...), file: UploadFile = File(...)):
    raw = await file.read()
    arr = np.frombuffer(raw, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=400, detail="Invalid image file")
    result = face_recognizer.register_student(frame, student_id)
    return {"status": "registered", **result}


@app.post("/api/camera/start")
def start_camera(camera_id: int = 0):
    camera_service.camera_id = camera_id
    started = camera_service.start()
    if not started:
        return JSONResponse(status_code=503, content={"started": False, "error": camera_service.last_error})
    return {"started": True, "camera_id": camera_id}


@app.post("/api/camera/stop")
def stop_camera():
    camera_service.stop()
    return {"stopped": True}


@app.get("/api/camera/snapshot")
def camera_snapshot():
    frame = camera_service.get_frame()
    if frame is None:
        raise HTTPException(status_code=503, detail=camera_service.last_error or "Camera not running or unavailable")
    detections = face_detector.process_frame(frame)
    annotated = face_detector.annotate_frame(frame, detections)
    ok, buf = cv2.imencode(".jpg", annotated)
    if not ok:
        raise HTTPException(status_code=500, detail="Failed to encode frame")
    return Response(content=buf.tobytes(), media_type="image/jpeg")


@app.post("/api/audio/analyze")
async def analyze_audio_upload(file: UploadFile = File(...)):
    raw = await file.read()
    metrics = audio_analyzer.analyze_audio_chunk(raw)
    if metrics is None:
        raise HTTPException(status_code=400, detail="Empty or unreadable audio payload")
    latest_state["audio"] = metrics
    return metrics


@app.websocket("/ws/audio")
async def audio_websocket(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            message = await websocket.receive()
            if message["type"] == "websocket.disconnect":
                break

            audio_bytes = message.get("bytes")
            if audio_bytes is not None:
                metrics = audio_analyzer.analyze_audio_chunk(audio_bytes)
                if metrics:
                    latest_state["audio"] = metrics
                    await websocket.send_json(metrics)
            elif message.get("text"):
                await websocket.send_json({"status": "ok", "latest_audio": latest_state["audio"]})
    except WebSocketDisconnect:
        pass


@app.post("/api/recommendations")
def get_recommendations(payload: RecommendationsRequest):
    return {"recommendations": recommendations_engine.generate_realtime_recommendations(payload.model_dump())}


@app.post("/api/suggestions")
def get_ai_suggestions(payload: SuggestionsRequest):
    return ai_suggestions.generate_suggestions(payload.model_dump())


@app.post("/api/insights")
def get_llm_insights(payload: InsightsRequest):
    return insight_generator.generate_classroom_insight(payload.model_dump())


@app.get("/api/teachers/{teacher_id}/profile")
def get_teacher_profile(teacher_id: str):
    return teacher_profiles.get_profile(teacher_id)
