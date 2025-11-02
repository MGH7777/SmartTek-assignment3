# tracking.py
from __future__ import annotations
from typing import Optional, Tuple, List

import time
import numpy as np
import cv2 as cv

# ---------- Optional YOLO (ultralytics), cached once ----------
try:
    from ultralytics import YOLO as _UL_YOLO
    _HAS_YOLO = True
except Exception:
    _HAS_YOLO = False
    _UL_YOLO = None

_YOLO_MODEL = None  # module-level cache


# ---------- Motion gate ----------
class MotionGate:
    def __init__(self,
                 low_fps: float = 4.0,
                 high_fps: float = 24.0,
                 thresh_up: float = 3.0,
                 thresh_down: float = 2.0,
                 ema: float = 0.8,
                 min_high_sec: float = 0.5,
                 min_low_sec: float = 0.6) -> None:
        self.low_fps = float(low_fps)
        self.high_fps = float(high_fps)
        self.thresh_up = float(thresh_up)
        self.thresh_down = float(thresh_down)
        self.ema = float(ema)
        self.score = 0.0
        self._high = False
        self._last_flip = 0.0
        self._min_high = float(min_high_sec)
        self._min_low = float(min_low_sec)

    def _maybe_flip(self, want_high: bool):
        now = time.time()
        dwell = self._min_high if self._high else self._min_low
        if (now - self._last_flip) < dwell:
            return
        if want_high != self._high:
            self._high = want_high
            self._last_flip = now

    def update_with(self, motion_value: float) -> float:
        self.score = self.ema * self.score + (1.0 - self.ema) * float(motion_value)
        if self._high:
            self._maybe_flip(self.score >= self.thresh_down)
        else:
            self._maybe_flip(self.score >= self.thresh_up)
        return self.current_fps()

    def current_fps(self) -> float:
        return self.high_fps if self._high else self.low_fps


# ---------- helpers ----------
def _clip_xywh(b: Tuple[int, int, int, int], W: int, H: int) -> Tuple[int, int, int, int]:
    x, y, w, h = b
    x = max(0, min(x, W - 1))
    y = max(0, min(y, H - 1))
    w = max(1, min(w, W - x))
    h = max(1, min(h, H - y))
    return (x, y, w, h)

def _iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ax2, ay2 = ax + aw, ay + ah
    bx2, by2 = bx + bw, by + bh
    ix1, iy1 = max(ax, bx), max(ay, by)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    uni = aw * ah + bw * bh - inter
    return inter / uni if uni > 0 else 0.0


# ---------- KLT (Lucas–Kanade) tracker ----------
class KLTTracker:
    def __init__(self):
        self.prev_gray: Optional[np.ndarray] = None
        self.pts: Optional[np.ndarray] = None  # Nx1x2 float32
        self.roi: Optional[Tuple[int, int, int, int]] = None
        self.last_seed_n = 0 

    def _seed_points(self, gray: np.ndarray, roi_xywh: Tuple[int, int, int, int]):
        x, y, w, h = roi_xywh
        mask = np.zeros_like(gray, np.uint8)
        mask[y:y + h, x:x + w] = 255
        roi = gray 
        self.pts = cv.goodFeaturesToTrack(
            gray,
            maxCorners=400,
            qualityLevel=0.003,  # was 0.01
            minDistance=4,       # was 7
            blockSize=5,         # was 7
            mask=mask,
            useHarrisDetector=False
        )
    
        
        if self.pts is not None:
            self.pts = self.pts.astype(np.float32)
            self.last_seed_n = len(self.pts)          # <-- add this
        else:
            self.last_seed_n = 0                      # <-- and this

        self.prev_gray = gray.copy()

    def init(self, frame: np.ndarray, roi_xywh) -> bool:
        H, W = frame.shape[:2]
        self.roi = _clip_xywh(tuple(map(int, roi_xywh)), W, H)
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        self.prev_gray = gray.copy()
        self._seed_points(gray, self.roi)
        return self.last_seed_n > 0  # strict: only “ready” if corners exist



    def update(self, frame: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
        if self.prev_gray is None or self.roi is None:
            return None
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)

        # If we lost points, try reseeding
        if self.pts is None or len(self.pts) < 8:
            self._seed_points(gray, self.roi)
            if self.last_seed_n < 8:
                self.prev_gray = gray
                return None  # still pending

        nxt, st, _ = cv.calcOpticalFlowPyrLK(
            self.prev_gray, gray, self.pts, None,
            winSize=(21, 21), maxLevel=3,
            criteria=(cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 30, 0.01)
        )
        if nxt is None or st is None:
            self.prev_gray = gray
            return self.roi

        good = nxt[st.flatten() == 1]
        if good is None or len(good) < 8:
            self.prev_gray = gray
            return self.roi

        xs = good[:, 0]; ys = good[:, 1]
        x1, y1 = int(np.clip(xs.min(), 0, frame.shape[1] - 1)), int(np.clip(ys.min(), 0, frame.shape[0] - 1))
        x2, y2 = int(np.clip(xs.max(), 0, frame.shape[1] - 1)), int(np.clip(ys.max(), 0, frame.shape[0] - 1))
        w, h = max(1, x2 - x1), max(1, y2 - y1)
        self.roi = (x1, y1, w, h)

        self.prev_gray = gray
        self.pts = good.reshape(-1, 1, 2).astype(np.float32)
        return self.roi


# ---------- CAMShift tracker ----------
class CAMShiftTracker:
    def __init__(self):
        self.roi_box: Optional[Tuple[int, int, int, int]] = None
        self.roi_hist: Optional[np.ndarray] = None

    def init(self, frame: np.ndarray, roi_xywh: Tuple[int, int, int, int]) -> bool:
        H, W = frame.shape[:2]
        x, y, w, h = _clip_xywh(tuple(map(int, roi_xywh)), W, H)
        hsv = cv.cvtColor(frame, cv.COLOR_BGR2HSV)
        roi_hsv = hsv[y:y + h, x:x + w]
        mask = cv.inRange(roi_hsv, (0, 30, 32), (180, 255, 255))
        hist = cv.calcHist([roi_hsv], [0], mask, [180], [0, 180])
        self.roi_hist = cv.normalize(hist, hist, 0, 255, cv.NORM_MINMAX)
        self.roi_box = (x, y, w, h)
        return True

    def update(self, frame: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
        if self.roi_hist is None or self.roi_box is None:
            return None
        hsv = cv.cvtColor(frame, cv.COLOR_BGR2HSV)
        backproj = cv.calcBackProject([hsv], [0], self.roi_hist, [0, 180], 1)
        x, y, w, h = self.roi_box
        _, win = cv.CamShift(
            backproj, (int(x), int(y), int(w), int(h)),
            (cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 10, 1)
        )
        self.roi_box = _clip_xywh(win, frame.shape[1], frame.shape[0])
        return self.roi_box


# ---------- YOLO tracker ----------
class YOLOTracker:
    def __init__(self):
        if not _HAS_YOLO:
            raise RuntimeError("YOLO not available. Install 'ultralytics' to enable YOLO mode.")
        global _YOLO_MODEL
        if _YOLO_MODEL is None:
            _YOLO_MODEL = _UL_YOLO("yolov8n.pt")
        self.model = _YOLO_MODEL
        self.bbox: Optional[Tuple[int, int, int, int]] = None

    def init(self, frame: np.ndarray, roi_xywh: Tuple[int, int, int, int]) -> bool:
        H, W = frame.shape[:2]
        self.bbox = _clip_xywh(tuple(map(int, roi_xywh)), W, H)
        return True

    def update(self, frame: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
        if self.bbox is None:
            return None
        H, W = frame.shape[:2]
        x, y, w, h = self.bbox
        pad = 24
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(W, x + w + pad), min(H, y + h + pad)
        crop = frame[y0:y1, x0:x1]
        if crop.size == 0:
            return self.bbox

        try:
            res = self.model.predict(source=crop, imgsz=max(crop.shape[:2]), conf=0.25, verbose=False, stream=False, device="cpu")
        except Exception:
            return self.bbox

        best = None
        if res and len(res) > 0 and getattr(res[0], "boxes", None) is not None:
            for b in res[0].boxes:
                conf = float(getattr(b.conf, "item", lambda: b.conf)())
                if conf < 0.25: continue
                bx, by, bw, bh = b.xywh[0].tolist()
                gx = int(x0 + (bx - bw / 2)); gy = int(y0 + (by - bh / 2))
                gw = int(bw); gh = int(bh)
                cand = _clip_xywh((gx, gy, gw, gh), W, H)
                score = conf * (0.6 + 0.4 * _iou(self.bbox, cand))
                if best is None or score > best[0]:
                    best = (score, cand)

        if best is not None:
            self.bbox = best[1]
        return self.bbox


# ---------- Unified wrapper ----------
class ROITracker:
    def __init__(self, mode: str = "klt") -> None:
        mode = (mode or "klt").lower()
        self.mode = mode
        if mode == "klt":
            self._impl = KLTTracker()
        elif mode == "camshift":
            self._impl = CAMShiftTracker()
        elif mode == "yolo":
            self._impl = YOLOTracker()
        else:
            self.mode = "klt"
            self._impl = KLTTracker()

    def reset(self):
        self.__init__(self.mode)

    def init(self, frame: np.ndarray, bbox: Tuple[int, int, int, int]) -> bool:
        return self._impl.init(frame, bbox)

    def update(self, frame: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
        return self._impl.update(frame)
