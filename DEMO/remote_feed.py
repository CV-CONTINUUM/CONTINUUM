"""Read the latest decoded frame from a user-authorized stream."""
from urllib.parse import urlsplit
import threading,time

def validate_url(value):
    p=urlsplit(value)
    if p.scheme not in ('https','http','rtsp','rtsps') or not p.hostname:
        raise ValueError('Enter a direct HTTP(S) or RTSP camera stream URL.')
    if p.hostname.lower().rstrip('.') in ('youtube.com','www.youtube.com','m.youtube.com','youtu.be','youtube-nocookie.com','www.youtube-nocookie.com'):
        raise ValueError('YouTube watch pages use the browser tab sharing option.')
    return value

class RemoteFeed:
    def __init__(self,url):
        self.url=validate_url(url)
        self.stop_event=threading.Event()
        self.condition=threading.Condition()
        self.latest=None
        self.seq=0
        self.error=None
        self.thread=threading.Thread(target=self.read,daemon=True)
        self.thread.start()

    def read(self):
        cap=None
        try:
            import cv2
            cap=cv2.VideoCapture(self.url,cv2.CAP_FFMPEG,[cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,8000,cv2.CAP_PROP_READ_TIMEOUT_MSEC,8000])
            if not cap.isOpened():raise RuntimeError('Could not open the stream. Check the direct URL, access and camera connection.')
            while not self.stop_event.is_set():
                ok,img=cap.read()
                if not ok:raise RuntimeError('Stream ended or stopped delivering frames. Reconnect to continue.')
                h,w=img.shape[:2]
                scale=min(1,960/max(w,h))
                img=cv2.resize(img,(max(1,int(w*scale)),max(1,int(h*scale))))
                with self.condition:
                    self.latest=img
                    self.seq+=1
                    self.condition.notify_all()
        except Exception as exc:
            with self.condition:
                self.error=str(exc) if isinstance(exc,RuntimeError) else 'Stream decoder failed.'
                self.condition.notify_all()
        finally:
            if cap is not None:cap.release()

    def next(self,previous):
        with self.condition:
            if not self.condition.wait_for(lambda:self.seq>previous or self.error or self.stop_event.is_set(),timeout=12):
                raise RuntimeError('No new stream frame arrived. Reconnect.')
            if self.stop_event.is_set():raise RuntimeError('Stream stopped.')
            if self.error:raise RuntimeError(self.error)
            return self.seq,self.latest.copy()

    def close(self):
        self.stop_event.set()
        with self.condition:self.condition.notify_all()
