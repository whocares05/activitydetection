from threading import Thread, Lock
import cv2

class WebcamVideoStream:
    """Threaded webcam/RTSP video stream."""

    def __init__(self, src=0):
        url = src
        if isinstance(src, str) and src.lower().startswith("rtsp://") and ("rtsp_transport=" not in src):
            url = src + ("&" if "?" in src else "?") + "rtsp_transport=tcp"

        if isinstance(src, int) or (isinstance(src, str) and src.isdigit()):
            # Use default backend (Auto or DSHOW on Windows) for webcam index
            self.stream = cv2.VideoCapture(int(src))
        else:
            # Use FFMPEG for streams/files
            self.stream = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
        (self.grabbed, self.frame) = self.stream.read()
        self.stopped = False
        self.lock = Lock()
        self.src = src

    def start(self):
        t = Thread(target=self.update, daemon=True)
        t.start()
        return self

    def update(self):
        while not self.stopped:
            (grabbed, frame) = self.stream.read()
            with self.lock:
                self.grabbed = grabbed
                if grabbed and frame is not None:
                    self.frame = frame
                else:
                    # Retry connection if failed
                    if isinstance(self.src, int) or (isinstance(self.src, str) and self.src.isdigit()):
                         self.stream = cv2.VideoCapture(int(self.src))
                    else:
                        if isinstance(self.src, str) and self.src.lower().startswith("rtsp://") and ("rtsp_transport=" not in self.src):
                            url = self.src + ("&" if "?" in self.src else "?") + "rtsp_transport=tcp"
                        self.stream = cv2.VideoCapture(url, cv2.CAP_FFMPEG)

    def read(self):
        with self.lock:
            return self.frame.copy() if self.grabbed else None

    def stop(self):
        self.stopped = True
        self.stream.release()
