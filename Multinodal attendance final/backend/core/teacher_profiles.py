from .database import SessionLocal, Session as SessionModel, SessionPerson, init_db


class TeacherProfileService:
    def __init__(self):
        init_db()

    def get_profile(self, teacher_id: str) -> dict:
        db = SessionLocal()
        try:
            sessions = (
                db.query(SessionModel)
                .filter(SessionModel.teacher_id == teacher_id)
                .order_by(SessionModel.id.desc())
                .limit(10)
                .all()
            )

            if sessions:
                scores = [float(s.avg_engagement or 0.0) for s in sessions]
                avg_score = round(sum(scores) / len(scores), 1)
                trend = round(scores[0] - scores[-1], 1) if len(scores) > 1 else 0.0

                class_history = [
                    {
                        "name": f"{s.course_name} (#{s.id})",
                        "engagement": round(float(s.avg_engagement or 0.0), 1),
                    }
                    for s in sessions[:5]
                ]

                recent_people = (
                    db.query(SessionPerson)
                    .filter(SessionPerson.session_id == sessions[0].id)
                    .limit(10)
                    .all()
                )
                student_trends = [
                    {
                        "name": p.person_label,
                        "change": round(float(p.attention_score or 0.0) - avg_score, 1),
                        "status": "improved" if (p.attention_score or 0.0) >= avg_score else "declining",
                    }
                    for p in recent_people
                ]

                strengths = []
                if avg_score >= 75:
                    strengths.append(f"High engagement sessions ({avg_score}% average)")
                else:
                    strengths.append("Consistent session tracking active")
                strengths.append("Multimodal audio + visual monitoring enabled")

                return {
                    "teacher_id": teacher_id,
                    "effectiveness_score": avg_score,
                    "trend": trend,
                    "class_history": class_history,
                    "student_trends": student_trends,
                    "strengths": strengths,
                    "source": "database",
                }
        finally:
            db.close()

        # Fallback sample profile when no sessions are recorded yet
        return {
            "teacher_id": teacher_id,
            "effectiveness_score": 87.5,
            "trend": 12.0,
            "class_history": [
                {"name": "CS101 (Today)", "engagement": 85},
                {"name": "CS101 (Yesterday)", "engagement": 78},
                {"name": "Math Workshop", "engagement": 92},
            ],
            "student_trends": [
                {"name": "Priya", "change": 15, "status": "improved"},
                {"name": "Kumar", "change": 8, "status": "improved"},
                {"name": "Asha", "change": -5, "status": "declining"},
            ],
            "strengths": [
                "High engagement sessions (85%+)",
                "Emotion diversity management",
            ],
            "source": "sample",
        }
