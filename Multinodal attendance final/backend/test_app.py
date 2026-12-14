import py_compile
import numpy as np
import cv2

from backend.main import (
    app,
    health_check,
    create_session,
    list_sessions,
    record_session_metrics,
    get_session_trends,
    get_teacher_profile,
    get_ai_suggestions,
    get_llm_insights,
    get_recommendations,
    analyze_audio_upload,
    analyze_video_frame,
    SessionCreateRequest,
    MetricsRecordRequest,
    PersonMetricInput,
    SuggestionsRequest,
    InsightsRequest,
    RecommendationsRequest,
)
from backend.core.audio_analysis import AudioAnalyzer
from backend.core.database import init_db
from backend.core.face_detection import FaceDetector
from backend.core.recomendations_engine import RecommendationsEngine


def test_audio_analyzer():
    analyzer = AudioAnalyzer()
    t = np.linspace(0, 0.5, 8000, endpoint=False)
    pcm = (0.3 * np.sin(2 * np.pi * 440 * t) * 32767).astype(np.int16).tobytes()
    result = analyzer.analyze_audio_chunk(pcm)
    assert result is not None
    assert "noise_level_db" in result
    assert "speech_ratio" in result
    assert result["is_speech"] is True


def test_face_detector():
    detector = FaceDetector()
    blank = np.zeros((240, 320, 3), dtype=np.uint8)
    detections = detector.process_frame(blank)
    assert isinstance(detections, list)


def test_recommendations_engine():
    engine = RecommendationsEngine()
    recs = engine.generate_realtime_recommendations(
        {
            "people": [
                {"id": "s1", "attention": 30},
                {"id": "s2", "attention": 50},
                {"id": "s3", "attention": 45},
            ],
            "speech_ratio": 0.02,
        }
    )
    types = {r["type"] for r in recs}
    assert "alert" in types
    assert "warning" in types


def test_backend_handlers_and_db():
    init_db()
    health = health_check()
    assert health["status"] == "ok"

    created = create_session(SessionCreateRequest(teacher_id="teacher_test", course_name="CS101"))
    session_id = created["id"]
    assert any(s["id"] == session_id for s in list_sessions()["sessions"])

    saved = record_session_metrics(
        session_id,
        MetricsRecordRequest(people=[PersonMetricInput(id="Alice", attention=90, emotion="happy")]),
    )
    assert saved["saved"]["recorded"] == 1

    trends = get_session_trends(session_id)
    assert trends["total_points"] >= 1

    profile = get_teacher_profile("teacher_test")
    assert profile["source"] == "database"

    sug = get_ai_suggestions(SuggestionsRequest(engagement_score="High", audio_status="Normal"))
    assert "suggestions" in sug

    ins = get_llm_insights(InsightsRequest(presence_score=85, speech_ratio=0.4, noise_level_db=-30))
    assert "insight" in ins

    recs = get_recommendations(RecommendationsRequest(people=[{"id": "s1", "attention": 35}], speech_ratio=0.01))
    assert len(recs["recommendations"]) >= 1

    class _MockUpload:
        def __init__(self, data: bytes):
            self._data = data

        async def read(self):
            return self._data

    # Verify async FastAPI upload endpoints via coroutine stepping (no socket needed)
    img = np.zeros((120, 120, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    coro = analyze_video_frame(file=_MockUpload(buf.tobytes()), session_id=session_id)
    try:
        coro.send(None)
    except StopIteration as stop:
        vid_out = stop.value
    assert "faces_detected" in vid_out

    t = np.linspace(0, 0.2, 3200, endpoint=False)
    pcm = (0.25 * np.sin(2 * np.pi * 300 * t) * 32767).astype(np.int16).tobytes()
    coro_aud = analyze_audio_upload(file=_MockUpload(pcm))
    try:
        coro_aud.send(None)
    except StopIteration as stop:
        aud_out = stop.value
    assert aud_out["is_speech"] is True


def test_streamlit_compiles():
    py_compile.compile("frontend/streamlit_app.py", doraise=True)
    assert app.title == "Multimodal Attendance & Engagement Agent"


if __name__ == "__main__":
    test_audio_analyzer()
    test_face_detector()
    test_recommendations_engine()
    test_backend_handlers_and_db()
    test_streamlit_compiles()
    print("ALL TESTS PASSED")
