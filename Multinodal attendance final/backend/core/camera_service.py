import cv2


class CameraService:
    def __init__(self, camera_id=0):
        self.camera_id = camera_id
        self.cap = None
        self.is_running = False
        self.last_error = None

    def start(self) -> bool:
        if self.cap is None:
            self.cap = cv2.VideoCapture(self.camera_id)
            if not self.cap.isOpened():
                self.cap.release()
                self.cap = None
                self.is_running = False
                self.last_error = f"Unable to open camera {self.camera_id}"
                return False
            self.is_running = True
            self.last_error = None
        return True

    def stop(self):
        if self.cap:
            self.cap.release()
            self.cap = None
        self.is_running = False

    def get_frame(self):
        if self.is_running and self.cap:
            ret, frame = self.cap.read()
            if ret:
                return frame
        return None

    def get_jpeg_frame(self):
        frame = self.get_frame()
        if frame is None:
            return None
        ok, buf = cv2.imencode(".jpg", frame)
        if not ok:
            return None
        return buf.tobytes()
