import cv2


class FaceDetector:
    def __init__(self):
        # Use OpenCV's built-in Haarcascade for face detection
        # This is more robust across Python versions than MediaPipe
        haarcascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.face_cascade = cv2.CascadeClassifier(haarcascade_path)
        if self.face_cascade.empty():
            print("Error: Could not load face cascade xml")

    def process_frame(self, frame):
        if frame is None or self.face_cascade.empty():
            return []

        # Convert to grayscale for detection
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Detect faces: scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
        faces = self.face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(30, 30))

        detections = []
        for (x, y, w, h) in faces:
            detections.append({"bbox": (int(x), int(y), int(w), int(h)), "score": 1.0})

        return detections

    def annotate_frame(self, frame, detections, labels=None):
        annotated = frame.copy()
        for idx, det in enumerate(detections):
            x, y, w, h = det["bbox"]
            label = labels[idx] if labels and idx < len(labels) else f"Student #{idx + 1}"
            cv2.rectangle(annotated, (x, y), (x + w, y + h), (34, 197, 94), 2)
            cv2.putText(
                annotated,
                label,
                (x, max(20, y - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (34, 197, 94),
                2,
            )
        return annotated
