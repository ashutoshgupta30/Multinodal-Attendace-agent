import io
import os
import requests
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw

DEFAULT_API_URL = os.getenv("BACKEND_API_URL", "http://127.0.0.1:8000")

st.set_page_config(
    page_title="Multimodal Attendance & Engagement Agent",
    page_icon="🎓",
    layout="wide",
)


def api_get(base_url: str, path: str):
    resp = requests.get(f"{base_url.rstrip('/')}{path}", timeout=10)
    resp.raise_for_status()
    return resp.json()


def api_post(base_url: str, path: str, json_data=None, files=None, data=None, params=None):
    resp = requests.post(
        f"{base_url.rstrip('/')}{path}",
        json=json_data,
        files=files,
        data=data,
        params=params,
        timeout=20,
    )
    resp.raise_for_status()
    return resp.json()


def draw_detections(image_bytes: bytes, detections: list, people: list) -> Image.Image:
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    draw = ImageDraw.Draw(img)
    for idx, det in enumerate(detections):
        x, y, w, h = det["bbox"]
        label = people[idx]["id"] if idx < len(people) else f"Student_{idx + 1}"
        draw.rectangle([x, y, x + w, y + h], outline="#22c55e", width=3)
        draw.text((x + 4, max(4, y - 16)), label, fill="#22c55e")
    return img


st.title("🎓 Multimodal Attendance & Engagement Agent")
st.caption("Streamlit Dashboard · FastAPI + OpenCV + Audio Analysis + SQLAlchemy + Groq")

with st.sidebar:
    st.header("Configuration")
    api_url = st.text_input("Backend API URL", value=DEFAULT_API_URL)

    health = None
    try:
        health = api_get(api_url, "/api/health")
        st.success(f"Backend Online (Active Session #{health.get('active_session_id')})")
    except Exception as exc:
        st.error(f"Backend unreachable: {exc}")
        st.info("Start FastAPI with: uvicorn backend.main:app --reload")

    st.divider()
    st.subheader("Session Management")
    sessions = []
    if health:
        try:
            sessions = api_get(api_url, "/api/sessions").get("sessions", [])
        except Exception:
            sessions = []

    session_options = {f"#{s['id']} · {s['course_name']} ({s['teacher_id']})": s["id"] for s in sessions}
    if session_options:
        selected_label = st.selectbox("Active Session", list(session_options.keys()))
        active_session_id = session_options[selected_label]
    else:
        active_session_id = (health or {}).get("active_session_id", 1)
        st.write(f"Using Session #{active_session_id}")

    with st.form("new_session_form"):
        new_teacher = st.text_input("Teacher ID", value="teacher_1")
        new_course = st.text_input("Course Name", value="CS101 Live")
        if st.form_submit_button("Create Session") and health:
            created = api_post(api_url, "/api/sessions", json_data={"teacher_id": new_teacher, "course_name": new_course})
            st.success(f"Created session #{created['id']}")
            st.rerun()

tab_video, tab_audio, tab_analytics, tab_ai = st.tabs(
    ["📷 Attendance & Vision", "🎙️ Audio Analysis", "📊 Session Analytics", "🤖 AI Insights & Teacher Profile"]
)

with tab_video:
    col1, col2 = st.columns([3, 2])
    with col1:
        st.subheader("Analyze Classroom Frame")
        source_mode = st.radio("Image Source", ["Upload Image", "Browser Webcam"], horizontal=True)
        uploaded_img = None
        if source_mode == "Upload Image":
            uploaded_img = st.file_uploader("Choose classroom image", type=["jpg", "jpeg", "png"])
        else:
            uploaded_img = st.camera_input("Capture frame from webcam")

        if uploaded_img is not None and st.button("Detect Faces & Record Attendance", type="primary"):
            if not health:
                st.warning("Backend must be running to analyze frames.")
            else:
                raw_bytes = uploaded_img.getvalue()
                result = api_post(
                    api_url,
                    "/api/video/analyze-frame",
                    files={"file": ("frame.jpg", raw_bytes, "image/jpeg")},
                    params={"session_id": active_session_id},
                )
                annotated = draw_detections(raw_bytes, result.get("detections", []), result.get("people", []))
                st.image(annotated, caption=f"Detected {result.get('faces_detected', 0)} face(s)", use_container_width=True)
                st.json(result)

    with col2:
        st.subheader("Register Student")
        with st.form("register_student_form"):
            student_id = st.text_input("Student ID / Name", placeholder="e.g. Priya")
            student_photo = st.file_uploader("Reference Photo", type=["jpg", "jpeg", "png"], key="reg_photo")
            if st.form_submit_button("Register Student"):
                if not health:
                    st.warning("Backend must be running.")
                elif not student_id or not student_photo:
                    st.warning("Provide both Student ID and reference photo.")
                else:
                    res = api_post(
                        api_url,
                        "/api/students/register",
                        data={"student_id": student_id},
                        files={"file": (student_photo.name, student_photo.getvalue(), "image/jpeg")},
                    )
                    st.success(f"Registered {res.get('student_id')}")

        if health:
            students = api_get(api_url, "/api/students").get("students", [])
            st.write("**Registered Students:**", students if students else "None registered yet")

with tab_audio:
    st.subheader("Classroom Audio Engagement")
    audio_file = None
    if hasattr(st, "audio_input"):
        mic_audio = st.audio_input("Record microphone clip")
        if mic_audio is not None:
            audio_file = mic_audio

    uploaded_audio = st.file_uploader("Or upload audio file (WAV / PCM)", type=["wav", "pcm", "raw"])
    if uploaded_audio is not None:
        audio_file = uploaded_audio

    if audio_file is not None and st.button("Analyze Audio"):
        if not health:
            st.warning("Backend must be running.")
        else:
            metrics = api_post(
                api_url,
                "/api/audio/analyze",
                files={"file": (audio_file.name, audio_file.getvalue(), "application/octet-stream")},
            )
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Status", metrics.get("audio_status", "Unknown"))
            c2.metric("Noise (dB)", metrics.get("noise_level_db", 0))
            c3.metric("Speech Ratio", metrics.get("speech_ratio", 0))
            c4.metric("Loudness", f"{metrics.get('loudness_score', 0)}%")
            st.json(metrics)

with tab_analytics:
    st.subheader(f"Session #{active_session_id} Trends")
    if health:
        col_a, col_b = st.columns([2, 1])
        with col_b:
            st.write("**Log Student Attention Snapshot**")
            with st.form("log_metrics_form"):
                s_name = st.text_input("Student Name", value="Priya")
                s_att = st.slider("Attention %", 0, 100, 82)
                s_emo = st.selectbox("Emotion", ["focused", "happy", "neutral", "confused", "distracted"])
                if st.form_submit_button("Record Metric"):
                    rec_out = api_post(
                        api_url,
                        f"/api/sessions/{active_session_id}/metrics",
                        json_data={"people": [{"id": s_name, "attention": s_att, "emotion": s_emo}]},
                    )
                    st.success("Metric saved!")
                    for rec in rec_out.get("recommendations", []):
                        st.info(f"[{rec['type'].upper()}] {rec['message']}")

        with col_a:
            trends = api_get(api_url, f"/api/sessions/{active_session_id}/trends")
            m1, m2 = st.columns(2)
            m1.metric("Recorded Samples", trends.get("total_points", 0))
            m2.metric("Avg Attention", f"{trends.get('avg_attention', 0)}%")

            timeline = trends.get("timeline", [])
            if timeline:
                df = pd.DataFrame(timeline)
                st.line_chart(df.set_index("timestamp")[["avg_attention"]])
            else:
                st.info("No metric points recorded for this session yet. Log a metric or analyze a frame.")

            emotions = trends.get("emotion_distribution", {})
            if emotions:
                emo_df = pd.DataFrame(list(emotions.items()), columns=["Emotion", "Count"]).set_index("Emotion")
                st.bar_chart(emo_df)

with tab_ai:
    c_left, c_right = st.columns(2)
    with c_left:
        st.subheader("AI Teaching Suggestions & Insights")
        eng = st.selectbox("Engagement Level", ["High", "Medium", "Low"], index=1)
        aud = st.selectbox("Audio State", ["Active", "Normal", "Quiet", "Noisy"], index=1)
        if st.button("Generate AI Suggestions") and health:
            st.json(api_post(api_url, "/api/suggestions", json_data={"engagement_score": eng, "audio_status": aud}))

        pres = st.slider("Presence Score %", 0, 100, 82)
        sr = st.slider("Speech Ratio", 0.0, 1.0, 0.35)
        db = st.slider("Noise Level (dB)", -70.0, 0.0, -32.0)
        if st.button("Generate Classroom Insights") and health:
            st.json(
                api_post(
                    api_url,
                    "/api/insights",
                    json_data={"presence_score": pres, "speech_ratio": sr, "noise_level_db": db},
                )
            )

    with c_right:
        st.subheader("Teacher Effectiveness Profile")
        t_id = st.text_input("Profile Teacher ID", value="teacher_1")
        if health:
            profile = api_get(api_url, f"/api/teachers/{t_id}/profile")
            p1, p2 = st.columns(2)
            p1.metric("Effectiveness Score", f"{profile.get('effectiveness_score', 0)}%", delta=f"{profile.get('trend', 0)}%")
            p2.metric("Data Source", profile.get("source", "sample"))

            history = profile.get("class_history", [])
            if history:
                st.bar_chart(pd.DataFrame(history).set_index("name"))

            students_df = pd.DataFrame(profile.get("student_trends", []))
            if not students_df.empty:
                st.dataframe(students_df, use_container_width=True)

            for strength in profile.get("strengths", []):
                st.write(f"- {strength}")
