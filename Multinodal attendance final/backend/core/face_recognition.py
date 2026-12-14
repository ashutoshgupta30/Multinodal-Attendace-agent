import os
import shutil
import cv2

try:
    from deepface import DeepFace
except ImportError:
    DeepFace = None


class FaceRecognizer:
    def __init__(self, db_path="student_db"):
        self.db_path = db_path
        os.makedirs(self.db_path, exist_ok=True)

    def register_student(self, img_source, student_id: str) -> dict:
        """
        Register a student reference image into db_path so DeepFace.find can match it.
        Supports either an image file path (str) or an OpenCV numpy frame.
        """
        safe_id = "".join(c for c in student_id if c.isalnum() or c in ("-", "_")) or "student"
        student_dir = os.path.join(self.db_path, safe_id)
        os.makedirs(student_dir, exist_ok=True)
        dest_path = os.path.join(student_dir, f"{safe_id}.jpg")

        if isinstance(img_source, str):
            if not os.path.exists(img_source):
                raise FileNotFoundError(f"Image not found: {img_source}")
            shutil.copyfile(img_source, dest_path)
        else:
            ok = cv2.imwrite(dest_path, img_source)
            if not ok:
                raise ValueError("Failed to encode image frame for registration")

        return {"student_id": safe_id, "image_path": dest_path}

    def list_registered_students(self) -> list:
        if not os.path.exists(self.db_path):
            return []
        return sorted(
            entry
            for entry in os.listdir(self.db_path)
            if os.path.isdir(os.path.join(self.db_path, entry)) or entry.lower().endswith((".jpg", ".jpeg", ".png"))
        )

    def recognize(self, frame) -> list:
        if DeepFace is None:
            return []

        if not os.path.exists(self.db_path) or not os.listdir(self.db_path):
            return []

        try:
            dfs = DeepFace.find(
                img_path=frame,
                db_path=self.db_path,
                silent=True,
                enforce_detection=False,
            )
            matches = []
            for df in dfs:
                if df is None or df.empty:
                    continue
                best = df.iloc[0]
                identity_path = str(best.get("identity", ""))
                student_name = os.path.basename(os.path.dirname(identity_path)) or os.path.splitext(os.path.basename(identity_path))[0]
                distance = float(best.get("distance", 0.0)) if "distance" in best else None
                matches.append({"student_id": student_name, "identity_path": identity_path, "distance": distance})
            return matches
        except Exception as e:
            print(f"Face recognition error: {e}")
            return []
