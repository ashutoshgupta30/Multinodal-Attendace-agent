from datetime import datetime, timezone
from .database import SessionLocal, Session as SessionModel, SessionPerson, PersonMetric, init_db


class AnalyticsService:
    def __init__(self):
        init_db()

    def create_session(self, teacher_id: str = "teacher_1", course_name: str = "General Session") -> dict:
        db = SessionLocal()
        try:
            session = SessionModel(teacher_id=teacher_id, course_name=course_name, status="active")
            db.add(session)
            db.commit()
            db.refresh(session)
            return {
                "id": session.id,
                "teacher_id": session.teacher_id,
                "course_name": session.course_name,
                "started_at": session.started_at.isoformat() if session.started_at else None,
                "status": session.status,
            }
        finally:
            db.close()

    def list_sessions(self, limit: int = 20) -> list:
        db = SessionLocal()
        try:
            sessions = db.query(SessionModel).order_by(SessionModel.id.desc()).limit(limit).all()
            return [
                {
                    "id": s.id,
                    "teacher_id": s.teacher_id,
                    "course_name": s.course_name,
                    "started_at": s.started_at.isoformat() if s.started_at else None,
                    "ended_at": s.ended_at.isoformat() if s.ended_at else None,
                    "avg_engagement": round(s.avg_engagement or 0.0, 2),
                    "status": s.status,
                }
                for s in sessions
            ]
        finally:
            db.close()

    def record_metrics(self, session_id: int, people: list) -> dict:
        db = SessionLocal()
        try:
            session = db.query(SessionModel).filter(SessionModel.id == session_id).first()
            if not session:
                session = SessionModel(id=session_id, teacher_id="teacher_1", course_name="Live Session")
                db.add(session)
                db.flush()

            now = datetime.now(timezone.utc)
            attentions = []
            for p in people:
                pid = str(p.get("id", "unknown"))
                attention = float(p.get("attention", 0.0))
                emotion = str(p.get("emotion", "neutral"))
                attentions.append(attention)

                db.add(
                    PersonMetric(
                        session_id=session.id,
                        person_id=pid,
                        timestamp=now,
                        attention=attention,
                        emotion=emotion,
                    )
                )

                existing_person = (
                    db.query(SessionPerson)
                    .filter(SessionPerson.session_id == session.id, SessionPerson.person_label == pid)
                    .first()
                )
                if existing_person:
                    existing_person.attention_score = attention
                    existing_person.dominant_emotion = emotion
                    existing_person.last_seen = now
                else:
                    db.add(
                        SessionPerson(
                            session_id=session.id,
                            person_label=pid,
                            attention_score=attention,
                            dominant_emotion=emotion,
                            first_seen=now,
                            last_seen=now,
                        )
                    )

            if attentions:
                session.avg_engagement = sum(attentions) / len(attentions)

            db.commit()
            return {"session_id": session.id, "recorded": len(people), "avg_engagement": session.avg_engagement}
        finally:
            db.close()

    def get_session_trends(self, session_id: int) -> dict:
        db = SessionLocal()
        try:
            # Fetch last 1000 points to avoid overload
            metrics = (
                db.query(PersonMetric)
                .filter(PersonMetric.session_id == session_id)
                .order_by(PersonMetric.timestamp.asc())
                .limit(1000)
                .all()
            )

            # Group by timestamp (seconds)
            timeline = {}
            emotion_totals = {}
            all_attentions = []

            for m in metrics:
                ts_str = m.timestamp.strftime("%H:%M:%S") if m.timestamp else "00:00:00"
                if ts_str not in timeline:
                    timeline[ts_str] = {"att": [], "emo": {}}
                timeline[ts_str]["att"].append(m.attention)
                timeline[ts_str]["emo"][m.emotion] = timeline[ts_str]["emo"].get(m.emotion, 0) + 1

                all_attentions.append(m.attention)
                emotion_totals[m.emotion] = emotion_totals.get(m.emotion, 0) + 1

            points = [
                {
                    "timestamp": ts,
                    "avg_attention": round(sum(bucket["att"]) / len(bucket["att"]), 2),
                    "person_count": len(bucket["att"]),
                    "emotions": bucket["emo"],
                }
                for ts, bucket in timeline.items()
            ]

            avg_attention = round(sum(all_attentions) / len(all_attentions), 2) if all_attentions else 0.0
            return {
                "session_id": session_id,
                "total_points": len(metrics),
                "avg_attention": avg_attention,
                "emotion_distribution": emotion_totals,
                "timeline": points,
            }
        finally:
            db.close()
