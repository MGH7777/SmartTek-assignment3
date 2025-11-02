# server_hls.py — HLS (H.264) streaming + adaptive ROI tracking/segmentation
# - Streams with ffmpeg (H.264) -> HLS playlist/segments
# - Separate Analyzer thread handles ROI motion, adaptive FPS, tracking, segmentation
# - Windows-safe ffmpeg start/stop; analyzer status exposed so UI overlay never "disappears"

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import time
import math
import shutil
import signal
import subprocess
import threading
from pathlib import Path
from typing import Optional, Tuple, List

import cv2 as cv
import numpy as np
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import JSONResponse, Response, FileResponse
from fastapi.staticfiles import StaticFiles

from tracking import MotionGate, ROITracker

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
HLS_DIR = BASE_DIR / "hls_out"
HLS_DIR.mkdir(exist_ok=True)

LOG_FILE = HLS_DIR / "ffmpeg.log"

def _tail_text(path: Path, lines: int = 40) -> str:
    try:
        txt = path.read_text(errors="ignore")
        return "\n".join(txt.splitlines()[-lines:])
    except Exception:
        return ""

app = FastAPI(title="HLS (H.264) Streaming Server")
app.mount("/hls/stream", StaticFiles(directory=str(HLS_DIR), html=False), name="hlsstream")

ffmpeg_proc: Optional[subprocess.Popen] = None
current_src: Optional[str] = None

# ------------------ TELESRATION STATE ------------------
# (frontend sends drawings; we store them here and expose via /status)
DRAWINGS: List[dict] = []

@app.get("/")
def index():
    return FileResponse(str(STATIC_DIR / "index.html"))

@app.get("/hls/stream/index.m3u8")
def hls_index():
    p = HLS_DIR / "index.m3u8"
    if not p.exists():
        raise HTTPException(status_code=404, detail="playlist not ready")
    return Response(p.read_bytes(), media_type="application/vnd.apple.mpegurl")

@app.get("/hls/stream/{seg_name}")
def hls_seg(seg_name: str):
    p = HLS_DIR / seg_name
    if not p.exists():
        raise HTTPException(status_code=404, detail="segment not found")
    return Response(p.read_bytes(), media_type="video/MP2T")

def _kill_ffmpeg():
    global ffmpeg_proc
    if ffmpeg_proc and ffmpeg_proc.poll() is None:
        try:
            if os.name == "nt":
                ffmpeg_proc.send_signal(signal.CTRL_BREAK_EVENT)
                try:
                    ffmpeg_proc.wait(timeout=2)
                except Exception:
                    pass
            ffmpeg_proc.terminate()
        except Exception:
            pass
        try:
            ffmpeg_proc.wait(timeout=2)
        except Exception:
            try:
                ffmpeg_proc.kill()
            except Exception:
                pass
    ffmpeg_proc = None

def _clean_dir():
    if HLS_DIR.exists():
        for p in HLS_DIR.glob("*"):
            try:
                if p.is_file():
                    p.unlink()
                else:
                    shutil.rmtree(p, ignore_errors=True)
            except Exception:
                pass
    HLS_DIR.mkdir(exist_ok=True)
    try:
        if LOG_FILE.exists():
            LOG_FILE.unlink()
    except Exception:
        pass

@app.post("/hls/start")
async def hls_start(req: Request):
    """
    Body: {"source": "test"} or {"source": "C:\\full\\path\\video.mp4"}
    Produces: BASE_DIR/hls_out/index.m3u8 + seg*.ts
    """
    global ffmpeg_proc, current_src

    data = await req.json()
    src = str(data.get("source", "")).strip()
    if not src:
        return JSONResponse({"ok": False, "error": "Missing 'source'."}, status_code=400)

    _kill_ffmpeg()
    _clean_dir()

    index_path = str((HLS_DIR / "index.m3u8").as_posix())
    seg_pattern = str((HLS_DIR / "seg%03d.ts").as_posix())

    if src.lower() == "test":
        ffmpeg_cmd = [
            "ffmpeg",
            "-re",
            "-f", "lavfi",
            "-i", "testsrc=size=640x360:rate=25",
            "-pix_fmt", "yuv420p",
            "-c:v", "libx264",
            "-preset", "veryfast",
            "-tune", "zerolatency",
            "-profile:v", "baseline",
            "-g", "50", "-keyint_min", "50",
            "-sc_threshold", "0",
            "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo",
            "-shortest",
            "-c:a", "aac",
            "-ar", "48000",
            "-ac", "2",
            "-f", "hls",
            "-hls_time", "1",
            "-hls_list_size", "5",
            "-hls_flags", "delete_segments+append_list+independent_segments",
            "-hls_segment_filename", seg_pattern,
            index_path,
        ]
    else:
        if not os.path.exists(src):
            return JSONResponse({"ok": False, "error": f"Path not found: {src}"}, status_code=400)
        ffmpeg_cmd = [
            "ffmpeg",
            "-re",
            "-i", src,
            "-pix_fmt", "yuv420p",
            "-c:v", "libx264",
            "-preset", "veryfast",
            "-tune", "zerolatency",
            "-profile:v", "baseline",
            "-g", "48", "-keyint_min", "48",
            "-sc_threshold", "0",
            "-c:a", "aac",
            "-ar", "48000",
            "-ac", "2",
            "-f", "hls",
            "-hls_time", "1",
            "-hls_list_size", "5",
            "-hls_flags", "delete_segments+append_list+independent_segments",
            "-hls_segment_filename", seg_pattern,
            index_path,
        ]

    try:
        log_fh = open(LOG_FILE, "ab", buffering=0)

        # Windows-friendly new process group so we can send CTRL_BREAK_EVENT
        creationflags = 0
        if os.name == "nt":
            creationflags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW

        ffmpeg_proc = subprocess.Popen(
            ffmpeg_cmd,
            stdout=subprocess.DEVNULL,
            stderr=log_fh,
            creationflags=creationflags,
        )
        current_src = src

        # Wait up to 4s for first playlist
        idx = HLS_DIR / "index.m3u8"
        for _ in range(40):
            if idx.exists() and idx.stat().st_size > 0:
                break
            time.sleep(0.1)
        else:
            _kill_ffmpeg()
            return JSONResponse(
                {"ok": False, "error": "ffmpeg did not produce index.m3u8", "log_tail": _tail_text(LOG_FILE)},
                status_code=500
            )

        ANALYZER.start(current_src)
        return {"ok": True, "index": "/hls/stream/index.m3u8", "source": src}
    except Exception as e:
        _kill_ffmpeg()
        return JSONResponse({"ok": False, "error": f"ffmpeg spawn failed: {e}", "log_tail": _tail_text(LOG_FILE)}, status_code=500)

@app.post("/hls/stop")
async def hls_stop():
    _kill_ffmpeg()
    ANALYZER.stop()
    DRAWINGS.clear()  # clear telestration on stop
    return {"ok": True}

@app.get("/hls/status")
async def hls_status():
    running = ffmpeg_proc is not None and ffmpeg_proc.poll() is None
    return {"running": running, "source": current_src, "playlist": "/hls/stream/index.m3u8" if running else None}

# ------------------ ADAPTIVE ROI ANALYZER ------------------

class AnState:
    def __init__(self):
        # default to klt (you can switch via /mode)
        self.tracker_mode: str = "klt"
        self.segmentation: bool = False
        self.roi: Optional[Tuple[int,int,int,int]] = None
        self.size: Tuple[int,int] = (640, 360)

        self.motion_score: float = 0.0
        self.target_proc_fps: float = 4.0
        self.actual_proc_fps: float = 0.0
        self.running: bool = False

        self.bbox: Optional[Tuple[int,int,int,int]] = None
        self.segments: List[Tuple[int,int,int,int]] = []
        self.affine = np.array([[1,0,0],[0,1,0]], dtype=np.float32)  # NEW: cumulative ref->current


AN_STATE = AnState()

class Analyzer:
    """Reads frames, computes ROI/Global motion -> target FPS, tracking & optional segmentation, and global camera motion."""
    def __init__(self, st: AnState):
        self.st = st
        self.cap = None
        self.src = "test"
        self.stop_flag = threading.Event()
        self.thread: Optional[threading.Thread] = None

        self.gate = MotionGate(
            low_fps=4.0, high_fps=24.0,
            thresh_up=4.0, thresh_down=2.2,
            ema=0.85, min_high_sec=0.8, min_low_sec=0.8,
        )

        # Single-ROI tracker (klt / camshift / yolo)
        self.tracker = ROITracker(mode=self.st.tracker_mode)
        self.tracker_ready = False

        # Previous grayscale frames for: (a) ROI motion gating, (b) whole-frame gating, (c) global affine
        self.prev_roi_gray = None         # ROI-only gating
        self.prev_gate_gray = None        # whole-frame gating when no ROI
        self.prev_gray_full = None        # global motion / affine

        # Optional segmentation
        self.bg = None

    def _open(self, src: str):
        s = (src or "").strip().replace("\\", "/")
        if s.lower() == "test":
            return None
        return cv.VideoCapture(s)

    def _read(self):
        if self.cap is None:
            t = time.time()
            w,h = self.st.size
            img = np.zeros((h,w,3),np.uint8); img[:]=(35,25,25)
            x = int((w-80)*(0.5+0.5*math.sin(t)))
            y = int((h-80)*(0.5+0.5*math.cos(1.2*t)))
            cv.rectangle(img,(x,y),(x+80,y+80),(0,255,0),3)
            cv.putText(img,"TEST",(10,28),cv.FONT_HERSHEY_SIMPLEX,0.7,(200,200,255),2)
            return img
        ok, frame = self.cap.read()
        if not ok:
            try: self.cap.release()
            except: pass
            self.cap = self._open(self.src)
            return np.zeros((self.st.size[1], self.st.size[0], 3), np.uint8)
        return cv.resize(frame, self.st.size, interpolation=cv.INTER_AREA)

    def _roi_patch(self, gray):
        if self.st.roi is None:
            return gray
        x,y,w,h = self.st.roi
        x = max(0,x); y=max(0,y)
        x2 = min(gray.shape[1], x+w); y2 = min(gray.shape[0], y+h)
        if x2<=x or y2<=y: return gray
        return gray[y:y2, x:x2]

    def _maybe_init_tracker(self, frame):
        # (re)initialize tracker whenever we have an ROI and not yet ready
        if self.st.roi is not None and not self.tracker_ready:
            try:
                self.tracker = ROITracker(self.st.tracker_mode)  # "klt" | "camshift" | "yolo"
                ok = self.tracker.init(frame, self.st.roi)
                self.tracker_ready = bool(ok)
            except Exception:
                self.tracker_ready = False

    def start(self, src: Optional[str]):
        self.stop()
        self.src = src or "test"
        self.cap = self._open(self.src)
        self.stop_flag.clear()

        # reset gating / motion / tracker state
        self.gate.score = 0.0
        self.st.affine = np.array([[1,0,0],[0,1,0]], dtype=np.float32)

        self.prev_roi_gray = None
        self.prev_gate_gray = None
        self.prev_gray_full = None

        self.tracker_ready = False
        self.bg = None

        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()
        self.st.running = True

    def stop(self):
        self.stop_flag.set()
        try:
            if self.thread: self.thread.join(timeout=1.0)
        except Exception:
            pass
        try:
            if self.cap: self.cap.release()
        except Exception:
            pass
        self.thread = None
        self.cap = None
        self.st.running = False

    def _loop(self):
        t0 = time.time()
        proc_cnt = 0
        while not self.stop_flag.is_set():
            iter_start = time.time()  # <-- start timing at the top

            raw = self._read()

            # grayscale + mild blur for stability
            gray = cv.cvtColor(raw, cv.COLOR_BGR2GRAY)
            gray = cv.GaussianBlur(gray, (5, 5), 0)

            # =====================================================================
            # ---- Global camera motion (affine) for telestration tracking ----
            # Maintain a cumulative transform: reference_frame -> current_frame
            # =====================================================================
            try:
                if self.prev_gray_full is None:
                    self.prev_gray_full = gray.copy()
                else:
                    # detect sparse features on previous frame
                    p0 = cv.goodFeaturesToTrack(
                        self.prev_gray_full, maxCorners=600, qualityLevel=0.003,
                        minDistance=6, blockSize=7
                    )
                    if p0 is not None and len(p0) >= 8:
                        p1, st, _ = cv.calcOpticalFlowPyrLK(
                            self.prev_gray_full, gray, p0, None,
                            winSize=(21,21), maxLevel=3,
                            criteria=(cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 30, 0.01)
                        )
                        if p1 is not None and st is not None:
                            g0 = p0[st[:,0] == 1]
                            g1 = p1[st[:,0] == 1]
                            if g0 is not None and g1 is not None and len(g0) >= 8:
                                A, inl = cv.estimateAffinePartial2D(
                                    g0, g1, method=cv.RANSAC, ransacReprojThreshold=3.0,
                                    maxIters=2000, confidence=0.995, refineIters=10
                                )
                                if A is not None:
                                    # compose: new cumulative = A @ cumulative
                                    self.st.affine = (A @ np.vstack([self.st.affine, [0,0,1]]))[:2,:].astype(np.float32)
                    self.prev_gray_full = gray.copy()
            except Exception:
                # if anything fails, keep last good affine
                self.prev_gray_full = gray.copy()

            # =====================================================================
            # ---- Motion gating: use the stronger of ROI vs Global (UPDATED) -----
            # =====================================================================

            # --- Global motion ---
            if self.prev_gate_gray is None:
                self.prev_gate_gray = gray.copy()
                glob_m = 0.0
            else:
                gdiff = cv.absdiff(gray, self.prev_gate_gray)
                _, gdiff = cv.threshold(gdiff, 4, 255, cv.THRESH_TOZERO)
                gdiff = cv.morphologyEx(gdiff, cv.MORPH_OPEN, np.ones((3, 3), np.uint8))
                glob_m = float(np.mean(gdiff))
                self.prev_gate_gray = gray.copy()

            # --- ROI motion (if any) ---
            roi_m = 0.0
            if self.st.roi is not None:
                x, y, w, h = self.st.roi
                H, W = gray.shape[:2]
                x = max(0, min(x, W - 1)); y = max(0, min(y, H - 1))
                w = max(1, min(w, W - x)); h = max(1, min(h, H - y))
                roi_gray = gray[y:y + h, x:x + w]

                if roi_gray.size > 0:
                    if self.prev_roi_gray is None:
                        self.prev_roi_gray = roi_gray.copy()
                        roi_m = 0.0
                    else:
                        rdiff = cv.absdiff(roi_gray, self.prev_roi_gray)
                        _, rdiff = cv.threshold(rdiff, 4, 255, cv.THRESH_TOZERO)
                        rdiff = cv.morphologyEx(rdiff, cv.MORPH_OPEN, np.ones((3, 3), np.uint8))
                        roi_m = float(np.mean(rdiff))
                        self.prev_roi_gray = roi_gray.copy()
            else:
                # No ROI -> drop stale ROI history so the next ROI seeds cleanly
                self.prev_roi_gray = None

            # --- Drive the gate with the stronger signal ---
            motion_for_gate = max(roi_m, glob_m * 0.8)
            self.gate.update_with(motion_for_gate)
            self.st.motion_score = self.gate.score
            target = self.gate.current_fps()
            self.st.target_proc_fps = target

            # ---- Tracker (KLT / CAMShift / YOLO) ----
            self._maybe_init_tracker(raw)
            if self.tracker_ready:
                try:
                    bb = self.tracker.update(raw)
                except Exception:
                    bb = None
                self.st.bbox = bb

            # ---- Optional segmentation ----
            seg_rects: List[Tuple[int,int,int,int]] = []
            if self.st.segmentation:
                if self.bg is None:
                    self.bg = cv.createBackgroundSubtractorMOG2(history=300, varThreshold=25, detectShadows=True)
                fg = self.bg.apply(raw)
                fg = cv.medianBlur(fg, 5)
                contours,_ = cv.findContours(fg, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
                for c in contours:
                    if cv.contourArea(c) < 600:
                        continue
                    x,y,w,h = cv.boundingRect(c)
                    seg_rects.append((x,y,w,h))
            self.st.segments = seg_rects

            # ---- actual processing fps ----
            proc_cnt += 1
            now = time.time()
            if now - t0 >= 1.0:
                self.st.actual_proc_fps = proc_cnt / max(now - t0, 1e-6)
                proc_cnt = 0
                t0 = now

            # Budgeted sleep (don’t oversleep if we’re behind)
            period = 1.0 / max(target, 0.001)
            elapsed = time.time() - iter_start
            delay = period - elapsed
            if delay > 0:
                time.sleep(delay)


ANALYZER = Analyzer(AN_STATE)

# -------- controls & status for the UI overlay --------

@app.post("/roi")
async def set_roi(req: Request):
    data = await req.json()
    try:
        x = int(data.get("x",0)); y = int(data.get("y",0))
        w = int(data.get("w",0)); h = int(data.get("h",0))
    except Exception:
        return JSONResponse({"ok": False, "error": "Invalid ROI params"}, status_code=400)
    if w<=0 or h<=0:
        return JSONResponse({"ok": False, "error": "Invalid ROI"}, status_code=400)

    AN_STATE.roi = (x,y,w,h)
    # force tracker to re-init with the new ROI and reset the motion window
    ANALYZER.tracker_ready = False
    ANALYZER.prev_roi_gray = None
    return {"ok": True, "roi": AN_STATE.roi}

@app.post("/mode")
async def set_mode(req: Request):
    data = await req.json()
    msg = None

    if "tracker" in data:
        new_mode = str(data["tracker"]).strip().lower()

        # allow only these three
        allowed = {"klt", "camshift", "yolo"}
        if new_mode not in allowed:
            return {"ok": False,
                    "tracker": AN_STATE.tracker_mode,
                    "segmentation": AN_STATE.segmentation,
                    "message": f"Unsupported tracker '{new_mode}'. Use one of {sorted(allowed)}."}

        if new_mode == "yolo":
            # verify YOLO availability to avoid silent breakage
            try:
                from tracking import _HAS_YOLO  # type: ignore
                if not _HAS_YOLO:
                    msg = "YOLO not available (install `ultralytics`). Keeping current tracker."
                    return {"ok": True, "tracker": AN_STATE.tracker_mode,
                            "segmentation": AN_STATE.segmentation, "message": msg}
            except Exception:
                msg = "YOLO not available (tracking import check failed). Keeping current tracker."
                return {"ok": True, "tracker": AN_STATE.tracker_mode,
                        "segmentation": AN_STATE.segmentation, "message": msg}

        AN_STATE.tracker_mode = new_mode
        # force a clean re-init on next frame
        ANALYZER.tracker_ready = False
        ANALYZER.prev_roi_gray = None

    if "segmentation" in data:
        AN_STATE.segmentation = bool(data["segmentation"])
        if not AN_STATE.segmentation:
            ANALYZER.bg = None

    return {"ok": True, "tracker": AN_STATE.tracker_mode,
            "segmentation": AN_STATE.segmentation, "message": msg}

@app.post("/roi/clear")
async def clear_roi():
    AN_STATE.roi = None
    AN_STATE.bbox = None
    ANALYZER.tracker_ready = False
    ANALYZER.prev_roi_gray = None
    return {"ok": True}

# -------- telestration endpoints --------

@app.post("/draw/add")
async def draw_add(req: Request):
    try:
        j = await req.json()
    except Exception:
        return JSONResponse({"ok": False, "error": "invalid json"}, status_code=400)

    t = j.get("type")
    pts = j.get("points") or []
    color = j.get("color", "#22d3ee")
    width = int(j.get("width", 2))
    text = j.get("text")

    if t not in ("pen", "line", "arrow", "text"):
        return JSONResponse({"ok": False, "error": "bad type"}, status_code=400)
    if not isinstance(pts, list) or not all(isinstance(p, (list, tuple)) and len(p) == 2 for p in pts):
        return JSONResponse({"ok": False, "error": "bad points"}, status_code=400)

    item = {"type": t, "points": pts, "color": color, "width": width}
    if t == "text" and text:
        item["text"] = str(text)
    DRAWINGS.append(item)
    return {"ok": True, "n": len(DRAWINGS)}

@app.post("/draw/clear")
async def draw_clear():
    DRAWINGS.clear()
    return {"ok": True}

@app.get("/status")
async def status():
    running = ffmpeg_proc is not None and ffmpeg_proc.poll() is None
    return {
        "running": running,
        "an_running": AN_STATE.running,   # analyzer is alive (UI keys off this)
        "source": current_src,
        "playlist": "/hls/stream/index.m3u8" if running else None,
        "roi": AN_STATE.roi,
        "bbox": AN_STATE.bbox,
        "segments": AN_STATE.segments,
        "roi_motion": round(AN_STATE.motion_score, 3),
        "target_proc_fps": round(AN_STATE.target_proc_fps, 1),
        "actual_proc_fps": round(AN_STATE.actual_proc_fps, 1),
        "tracker": AN_STATE.tracker_mode,
        "segmentation": AN_STATE.segmentation,
        "drawn_paths": DRAWINGS,  # <-- exposed for the overlay to render
        "affine": AN_STATE.affine.tolist(),  # NEW

    }
