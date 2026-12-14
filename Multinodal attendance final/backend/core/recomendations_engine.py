class RecommendationsEngine:
    def generate_realtime_recommendations(self, session_status: dict) -> list:
        """
        Rule-based recommendations for immediate feedback.
        Input: Session status dict (people, emotions, attention, audio)
        Output: List of { type: 'alert'|'warning'|'info', message: str }
        """
        recs = []

        avg_att = 0.0
        people = session_status.get("people", [])
        if people:
            avg_att = sum(float(p.get("attention", 0)) for p in people) / len(people)

            for p in people:
                att = float(p.get("attention", 0))
                if att < 40:
                    recs.append(
                        {
                            "type": "alert",
                            "message": f"Student {p.get('id', 'unknown')} is distracted ({att:.0f}%).",
                        }
                    )

        # Global attention warning
        if len(people) > 2 and avg_att < 60:
            recs.append(
                {
                    "type": "warning",
                    "message": f"Class average attention is low ({avg_att:.0f}%). Consider an interactive check-in or poll.",
                }
            )
        elif people and avg_att >= 75:
            recs.append(
                {
                    "type": "info",
                    "message": f"Strong class engagement ({avg_att:.0f}% average attention).",
                }
            )
        elif not people:
            recs.append(
                {
                    "type": "info",
                    "message": "No faces detected yet. Verify camera placement and lighting.",
                }
            )

        # Multimodal audio signals
        speech_ratio = session_status.get("speech_ratio")
        noise_db = session_status.get("noise_level_db")
        if speech_ratio is not None and speech_ratio < 0.05:
            recs.append(
                {
                    "type": "info",
                    "message": "Very low speech activity detected. Prompt students with an open question.",
                }
            )
        if noise_db is not None and noise_db > -15.0:
            recs.append(
                {
                    "type": "warning",
                    "message": f"Elevated room noise ({noise_db:.1f} dB). Check microphone gain or background chatter.",
                }
            )

        return recs
