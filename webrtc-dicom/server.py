# server.py
import asyncio
import json
import os
import time
from typing import Dict
from aiortc.contrib.media import MediaRelay 
from starlette.responses import StreamingResponse
from fastapi import Body



import uvicorn
import fractions
import numpy as np
import cv2 as cv
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from aiortc import RTCPeerConnection, RTCSessionDescription, MediaStreamTrack
from av import VideoFrame
from av.codec import Codec

from dicom_utils import load_series
from processing import (
    apply_filter,
    region_growing,
    watershed_segmentation,
    active_contours,
    overlay_mask,
)

app = FastAPI()
app.mount("/static", StaticFiles(directory="static"), name="static")

# ---------- Global state ----------
series = None
frame_index = 0
cached_frames: Dict[str, np.ndarray] = {} 
settings = {
    "window_center": 40,
    "window_width": 400,
    "filter": {"name": None, "params": {}},
    "segmentation": {"name": None, "params": {}},
}
state_lock = asyncio.Lock()

pcs: set[RTCPeerConnection] = set()

# ---------- Helpers ----------
def _compute_settings_hash() -> str:
    import hashlib
    settings_str = json.dumps(settings, sort_keys=True)
    return hashlib.md5(settings_str.encode()).hexdigest()

def _window_optimized(img: np.ndarray, wc: float, ww: float) -> np.ndarray:
    if ww is None or wc is None:
        img_min = img.min()
        img_range = img.max() - img_min
        if img_range > 0:
            imgf = (img - img_min) / img_range
            return (imgf * 255.0).astype(np.uint8)
        else:
            return np.zeros_like(img, dtype=np.uint8)
    lo = wc - ww / 2.0
    hi = wc + ww / 2.0
    img_f = np.clip(img, lo, hi)
    img_f = (img_f - lo) / max(ww, 1e-6)
    return (img_f * 255.0).astype(np.uint8)

def _get_or_create_frame(idx: int) -> np.ndarray:
    global cached_frames

    if series is None:
        blank = np.zeros((480, 640, 3), np.uint8)
        cv.putText(blank, "No DICOM loaded", (50, 240),
                   cv.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        return blank

    cache_key = f"{idx}_{_compute_settings_hash()}"
    if cache_key in cached_frames:
        return cached_frames[cache_key]

    try:
        raw = series.get_slice(idx)
        wc = settings.get("window_center") or getattr(series, "window_center", 40)
        ww = settings.get("window_width") or getattr(series, "window_width", 400)

        gray8 = _window_optimized(raw, wc, ww)

        f = settings["filter"]
        if f and f.get("name"):
            try:
                gray8 = apply_filter(gray8, f["name"], f.get("params", {}))
            except Exception as e:
                print(f"Filter error: {e}")

        mask = None
        seg = settings["segmentation"]
        if seg and seg.get("name"):
            name = seg["name"]
            params = seg.get("params", {})
            try:
                if name == "region_growing":
                    seed = params.get("seed") or (gray8.shape[1] // 2, gray8.shape[0] // 2)
                    tol = int(params.get("tolerance", 10))
                    mask = region_growing(gray8, seed_xy=seed, tolerance=tol)
                elif name == "watershed":
                    mask = watershed_segmentation(gray8, **params)
                elif name == "snakes":
                    mask = active_contours(gray8, **params)
            except Exception as e:
                print(f"Segmentation error: {e}")
                mask = None

        if mask is not None:
            bgr = overlay_mask(gray8, mask)  # BGR
        else:
            bgr = cv.cvtColor(gray8, cv.COLOR_GRAY2BGR)

        # Resize very large frames to help encoder/network
        if max(bgr.shape[:2]) > 1024:
            scale = 1024 / max(bgr.shape[:2])
            bgr = cv.resize(bgr, (int(bgr.shape[1] * scale), int(bgr.shape[0] * scale)))

        # Cache with simple eviction
        if len(cached_frames) > 20:
            oldest_key = next(iter(cached_frames))
            del cached_frames[oldest_key]
        cached_frames[cache_key] = bgr
        return bgr

    except Exception as e:
        print(f"Error creating frame {idx}: {e}")
        error_frame = np.zeros((480, 640, 3), np.uint8)
        cv.putText(error_frame, f"Error: {str(e)}", (50, 240),
                   cv.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        return error_frame

# ---------- WebRTC video track ----------
FRAMES_SENT = 0  # debug counter

class DicomTrack(MediaStreamTrack):
    kind = "video"

    def __init__(self):
        super().__init__()
        self.counter = 0

    async def recv(self):
        global frame_index
        await asyncio.sleep(0.04)  # ~25 FPS

        async with state_lock:
            if series is None or series.num_slices == 0:
                img = np.zeros((480, 640, 3), dtype=np.uint8)
                img[:] = [0, 0, 0]
                cv.putText(img, "NO DICOM LOADED", (100, 240),
                           cv.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            else:
                try:
                    img = _get_or_create_frame(frame_index)
                except Exception as e:
                    print(f"Frame error: {e}")
                    img = np.zeros((480, 640, 3), dtype=np.uint8)
                    cv.putText(img, "FRAME ERROR", (100, 240),
                               cv.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        frame = VideoFrame.from_ndarray(img, format="bgr24")
        self.counter += 1
        frame.pts = self.counter
        frame.time_base = fractions.Fraction(1, 90000)

        if self.counter <= 5:
            print(f"✅ Video track sending frame {self.counter}", flush=True)
        elif self.counter % 30 == 0:
            print(f"📹 Still streaming... frame {self.counter}", flush=True)

        return frame

# ---------- Routes ----------
@app.get("/")
async def index():
    return FileResponse(os.path.join("static", "index.html"))

@app.post("/load-series")
async def load_series_route(req: Request):
    global series, frame_index, cached_frames, settings
    data = await req.json()
    dicom_path = data.get("path")

    if not dicom_path:
        return JSONResponse({"ok": False, "error": "Missing 'path'"}, status_code=400)

    try:
        print(f"Loading DICOM series from: {dicom_path}")
        new_series = load_series(dicom_path)
        print(f"Loaded series with {new_series.num_slices} slices")
    except Exception as e:
        print(f"Failed to load series: {e}")
        return JSONResponse({"ok": False, "error": f"Failed to load series: {e}"}, status_code=400)

    async with state_lock:
        series = new_series
        frame_index = 0
        cached_frames.clear()
        if getattr(series, "window_center", None) is not None:
            settings["window_center"] = series.window_center
        if getattr(series, "window_width", None) is not None:
            settings["window_width"] = series.window_width

    return {"ok": True, "num_slices": series.num_slices, "stats": getattr(series, "stats", {})}

@app.post("/offer")
async def offer(req: Request):
    from aiortc import RTCPeerConnection, RTCSessionDescription
    from aiortc.rtcrtpsender import RTCRtpSender

    params = await req.json()
    offer = RTCSessionDescription(sdp=params["sdp"], type=params["type"])

    ua = (req.headers.get("user-agent") or "").lower()
    prefer_h264 = any(k in ua for k in ("iphone", "ipad", "android")) or ("safari" in ua and "chrome" not in ua)

    sdp_lower = offer.sdp.lower()
    if ("h264" in sdp_lower) and ("vp8" not in sdp_lower):
        prefer_h264 = True

    pc = RTCPeerConnection()
    pcs.add(pc)

    @pc.on("connectionstatechange")
    async def _on_state():
        print("PC state:", pc.connectionState, flush=True)
        if pc.connectionState in ("failed", "closed", "disconnected"):
            try:
                pcs.discard(pc)
                await pc.close()
            except Exception:
                pass

    @pc.on("datachannel")
    def on_datachannel(channel):
        print("Data channel opened")

        @channel.on("message")
        def on_message(message):
            global frame_index, settings, cached_frames
            try:
                obj = json.loads(message)
            except Exception:
                return

            mtype = obj.get("type")
            if mtype == "seek":
                if series is None:
                    return
                try:
                    idx = int(obj.get("index", 0))
                except Exception:
                    return

                async def _set_idx():
                    global frame_index
                    async with state_lock:
                        if series and series.num_slices > 0:
                            frame_index = max(0, min(idx, series.num_slices - 1))
                            print(f"Seek to frame {frame_index}", flush=True)
                asyncio.create_task(_set_idx())

            elif mtype == "settings":
                async def _apply():
                    async with state_lock:
                        print("Applying new settings", flush=True)
                        if "window_center" in obj:
                            settings["window_center"] = float(obj["window_center"])
                        if "window_width" in obj:
                            settings["window_width"] = float(obj["window_width"])
                        if "filter" in obj:
                            settings["filter"] = obj["filter"]
                        if "segmentation" in obj:
                            settings["segmentation"] = obj["segmentation"]
                        cached_frames.clear()
                asyncio.create_task(_apply())

    # 1) Set remote description first
    await pc.setRemoteDescription(offer)

    # 2) Add our video track
    pc.addTrack(DicomTrack())
    print("Added DICOM video track", flush=True)

    # 3) Choose codecs
    try:
        all_codecs = RTCRtpSender.getCapabilities("video").codecs
        h264 = [c for c in all_codecs if c.mimeType.lower() == "video/h264"]
        vp8  = [c for c in all_codecs if c.mimeType.lower() == "video/vp8"]

        preferred = []
        if prefer_h264 and h264:
            preferred.extend(h264 + vp8)  # H.264 first
            print("Codec preference: H264", flush=True)
        elif vp8:
            preferred.extend(vp8 + h264)  # VP8 first
            print("Codec preference: VP8", flush=True)
        else:
            preferred = all_codecs[:]

        for t in pc.getTransceivers():
            if t.kind == "video" and hasattr(t, "setCodecPreferences"):
                try:
                    t.setCodecPreferences(preferred)
                except Exception as e:
                    print("setCodecPreferences error:", e, flush=True)

        print("Server video codecs:", [c.mimeType for c in all_codecs], flush=True)
    except Exception as e:
        print("Codec capability query failed:", e, flush=True)

    # 4) Create / set answer
    answer = await pc.createAnswer()
    await pc.setLocalDescription(answer)

    print("WebRTC connection established successfully", flush=True)
    return {"sdp": pc.localDescription.sdp, "type": pc.localDescription.type}

@app.post("/control/seek")
async def control_seek(payload: dict = Body(...)):
    """
    HTTP fallback for seeking when data channel is not available (e.g., MJPEG clients).
    Expects JSON: { "index": <int> }
    """
    global frame_index
    idx = int(payload.get("index", 0))
    async with state_lock:
        if series is None or (getattr(series, "num_slices", 0) <= 0):
            return JSONResponse({"ok": False, "error": "no series loaded"}, status_code=400)
        idx = max(0, min(idx, series.num_slices - 1))
        frame_index = idx
    return {"ok": True, "current_frame": frame_index, "num_slices": series.num_slices}



@app.get("/mjpeg")
async def mjpeg():
    """
    Simple MJPEG fallback stream. Works in any browser (incl. Android) via <img>.
    Sends ~15 FPS multipart JPEGs of the current processed frame.
    """
    boundary = "frameboundary"

    async def frame_generator():
        global frame_index
        while True:
            # throttle ~15 fps
            await asyncio.sleep(1 / 15.0)
            try:
                async with state_lock:
                    bgr = _get_or_create_frame(frame_index if series else 0)
                ok, jpg = cv.imencode(".jpg", bgr, [cv.IMWRITE_JPEG_QUALITY, 80])
                if not ok:
                    continue
                chunk = (
                    b"--" + boundary.encode() + b"\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    b"Content-Length: " + str(len(jpg)).encode() + b"\r\n\r\n" +
                    jpg.tobytes() + b"\r\n"
                )
                yield chunk
            except asyncio.CancelledError:
                break
            except Exception as e:
                # keep the stream alive even if one frame fails
                print("MJPEG error:", e, flush=True)

    return StreamingResponse(
        frame_generator(),
        media_type=f"multipart/x-mixed-replace; boundary={boundary}",
    )

@app.post("/control/settings")
async def control_settings(payload: dict = Body(...)):
    """
    HTTP fallback to apply windowing/filter/segmentation when no data channel.
    Payload keys (all optional):
      - window_center: float
      - window_width: float
      - filter: { "name": str|None, "params": {...} }
      - segmentation: { "name": str|None, "params": {...} }
    """
    global settings, cached_frames
    async with state_lock:
        try:
            if "window_center" in payload and payload["window_center"] is not None:
                settings["window_center"] = float(payload["window_center"])
            if "window_width" in payload and payload["window_width"] is not None:
                settings["window_width"] = float(payload["window_width"])
            if "filter" in payload:
                settings["filter"] = payload["filter"] or {"name": None, "params": {}}
            if "segmentation" in payload:
                settings["segmentation"] = payload["segmentation"] or {"name": None, "params": {}}
         
            cached_frames.clear()
        except Exception as e:
            return JSONResponse({"ok": False, "error": str(e)}, status_code=400)

        return {
            "ok": True,
            "settings": settings,
            "cache_size": len(cached_frames),
            "num_slices": getattr(series, "num_slices", 0)
        }
        

@app.post("/control/seek")
async def control_seek(req: Request):
    """
    HTTP fallback to change slice index (useful when the phone's datachannel
    isn't open or WebRTC can't connect). Expects JSON: { "index": int }
    """
    global frame_index
    if series is None or getattr(series, "num_slices", 0) == 0:
        return JSONResponse({"ok": False, "error": "no series loaded"}, status_code=400)

    try:
        data = await req.json()
        idx = int(data.get("index", 0))
    except Exception:
        return JSONResponse({"ok": False, "error": "bad payload"}, status_code=400)

    async with state_lock:
        max_idx = max(0, series.num_slices - 1)
        frame_index = max(0, min(idx, max_idx))
        cached_frames.clear()

    return {"ok": True, "current_frame": frame_index, "num_slices": series.num_slices}


@app.post("/control/settings")
async def control_settings(req: Request):
    """
    HTTP fallback to change windowing / filters / segmentation when the DC isn't available.
    Expects JSON like:
      {
        "window_center": 40, "window_width": 400,
        "filter": {"name":"gaussian","params":{"a":3,"b":1}},
        "segmentation": {"name":"region_growing","params":{"tolerance":10,"seed":[x,y]}}
      }
    """
    global settings, cached_frames
    if series is None or getattr(series, "num_slices", 0) == 0:
        return JSONResponse({"ok": False, "error": "no series loaded"}, status_code=400)

    try:
        payload = await req.json()
    except Exception:
        return JSONResponse({"ok": False, "error": "bad payload"}, status_code=400)

    async with state_lock:
        wc = payload.get("window_center")
        ww = payload.get("window_width")
        if wc is not None:
            try:
                settings["window_center"] = float(wc)
            except Exception:
                pass
        if ww is not None:
            try:
                settings["window_width"] = float(ww)
            except Exception:
                pass

        if "filter" in payload and isinstance(payload["filter"], dict):
            settings["filter"] = payload["filter"]

        if "segmentation" in payload and isinstance(payload["segmentation"], dict):
            settings["segmentation"] = payload["segmentation"]

        cached_frames.clear()

    return {"ok": True, "settings": settings}



@app.get("/codecs")
async def codecs():
    def has(name, mode):
        try:
            Codec(name, mode)  
            return True
        except Exception:
            return False
    return {
        "encoders": {
            "libvpx": has("libvpx", "w"),
            "libvpx-vp9": has("libvpx-vp9", "w"),
            "libx264": has("libx264", "w"),
            "libx265": has("libx265", "w"),
            "mpeg4": has("mpeg4", "w"),
        }
    }

@app.get("/debug")
async def debug():
    return {"frames_sent": FRAMES_SENT, "series_loaded": series is not None}

@app.get("/debug-frame")
async def debug_frame():
    global series, frame_index
    async with state_lock:
        if series is None:
            return JSONResponse({"error": "No series loaded"}, status_code=400)
        try:
            frame_data = _get_or_create_frame(frame_index)
            h, w = frame_data.shape[:2]
            return {
                "success": True,
                "frame_index": frame_index,
                "dimensions": f"{w}x{h}",
                "series_slices": series.num_slices,
                "frame_type": str(frame_data.dtype),
                "frame_shape": frame_data.shape
            }
        except Exception as e:
            return JSONResponse({"error": str(e)}, status_code=500)

@app.get("/snapshot.jpg")
async def snapshot():
    global series, frame_index
    async with state_lock:
        if series is None or series.num_slices == 0:
            return JSONResponse({"ok": False, "error": "no series"}, status_code=400)
        idx = max(0, min(frame_index, series.num_slices - 1))
        bgr = _get_or_create_frame(idx)
    ok, buf = cv.imencode(".jpg", bgr, [cv.IMWRITE_JPEG_QUALITY, 85])
    return Response(content=buf.tobytes(), media_type="image/jpeg")

@app.get("/status")
async def get_status():
    async with state_lock:
        st = {
            "series_loaded": series is not None,
            "num_slices": series.num_slices if series else 0,
            "current_frame": frame_index,
            "cache_size": len(cached_frames),
            "settings": settings,
        }
    return st

if __name__ == "__main__":
    print("Starting DICOM WebRTC server on http://0.0.0.0:8000")
    uvicorn.run(
        "server:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        workers=1,
        log_level="info",
    )
