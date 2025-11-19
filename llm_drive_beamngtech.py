#!/usr/bin/env python3
import os
import csv
import time
import json
import base64
import inspect
import hashlib
import logging
from logging.handlers import RotatingFileHandler
import cv2
import numpy as np
import re
from collections import deque
import torch
import torch.nn as nn
import torch.optim as optim
from openai import OpenAI
from beamngpy import BeamNGpy, Vehicle, Scenario
from beamngpy.sensors import Camera
try:
    from beamngpy.sensors import Electrics, Damage
    HAVE_EXTRA_SENSORS = True
except Exception:
    HAVE_EXTRA_SENSORS = False
try:
    from PIL import Image
    HAVE_PIL_IMAGE = True
except ImportError:
    HAVE_PIL_IMAGE = False
    Image = None


OPENROUTER_API_KEY = "API_KEY"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
YOUR_SITE_URL = "http://localhost/"
YOUR_SITE_NAME = "BeamNG LLM Drive"

BEAMNG_HOST = "127.0.0.1"
BEAMNG_PORT = 25252
BEAMNG_HOME = "C:\\BeamNG.tech"

MODEL_NAME = "qwen/qwen3-vl-8b-instruct"

CAM_RES = (640, 1080)
_cam_current_res = CAM_RES
TARGET_STEP_TIME = 1.0 / 5.0

REQUEST_TIMEOUT = 2.5
CALL_BUDGET_SEC = 2.0
CALL_EVERY_N_STEPS = 13
LLM_SLOW_THRESHOLD = 2
LLM_COOLDOWN_SEC = 8.0
MAX_NO_RESPONSE_SEC = 12.0

LLM_FRAME_SIZE = (1024, 768)

FORWARD_LIMIT_KPH = 90.0
REVERSE_LIMIT_KPH = 30.0
REVERSE_EMERGENCY_KPH = 35.0
REVERSE_RECOVERY_KPH = 40.0

LOG_LIMIT = 2000
CSV_LOG_PATH = "drive_log.csv"
CAM_WARMUP_TIMEOUT = 8.0
CAM_WARMUP_TRIES = 2

LOG_DIR = "logs"
RUNTIME_LOG_PATH = os.path.join(LOG_DIR, "runtime.log")
AI_AUDIT_JSONL = os.path.join(LOG_DIR, "ai_exchange.jsonl")

SNAPSHOT_DIR = "llm_frames"
SAVE_LLM_FRAMES = True
MAX_SAVED_FRAMES = 2000

PARK_TARGET = None
PARK_RADIUS = 6.0
PARK_STATIONARY_SEC = 2.0
STATIONARY_SPEED_MS = 0.25

DAMAGE_DELTA_CRASH = 0.02
DAMAGE_ABS_CRASH = 0.15
STUCK_SPEED_MS = 0.3
STUCK_THROTTLE_MIN = 0.35
STUCK_SEC = 15.0

RECOVERY_BRAKE_SEC = 0.7
RECOVERY_CLEAR_SEC = 2.0

def ensure_log_dir():
    os.makedirs(LOG_DIR, exist_ok=True)

def setup_logging():
    ensure_log_dir()
    logger = logging.getLogger("llm_drive")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)s: %(message)s"))

    fh = RotatingFileHandler(RUNTIME_LOG_PATH, maxBytes=5_000_000, backupCount=3, encoding="utf-8")
    fh.setLevel(logging.INFO)
    fh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s"))

    logger.addHandler(ch)
    logger.addHandler(fh)
    return logger

def write_ai_audit(record: dict):
    ensure_log_dir()
    with open(AI_AUDIT_JSONL, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


log = setup_logging()

client = OpenAI(
    base_url=OPENROUTER_BASE_URL,
    api_key=OPENROUTER_API_KEY,
    default_headers={
        "HTTP-Referer": YOUR_SITE_URL,
        "X-Title": YOUR_SITE_NAME,
    }
)

client_fast = client.with_options(
    timeout=REQUEST_TIMEOUT
)


log.info(f"Connecting to BeamNG.tech at {BEAMNG_HOME}...")
beamng = BeamNGpy(BEAMNG_HOST, BEAMNG_PORT, home=BEAMNG_HOME)
beamng.open(launch=True)

vehicle = Vehicle("ego", model="etk800", licence="AI", color="Red")
vehicle2 = Vehicle('other_car', model='vivace', licence='PARKED', color='Blue')

if HAVE_EXTRA_SENSORS:
    vehicle.attach_sensor("electrics", Electrics())
    vehicle.attach_sensor("damage", Damage())

other_car = Vehicle("other_car", model="vivace", licence="CPU", color="Blue")

# -----------------------------------------------------------------------------
# Single Chase Camera Setup
# -----------------------------------------------------------------------------

def attach_topdown_camera(bng: BeamNGpy, vehicle: Vehicle, resolution=(512, 512)) -> Camera:
    """
    Attaches a single, static top-down camera.
    """
    global _cam_current_res
    _cam_current_res = resolution
    cam = Camera(
        name="cam_topdown",
        bng=bng,
        vehicle=vehicle,
        pos=(0.0, 0.0, 20.0),
        dir=(0.0, 0.0, -1.0),
        up=(0.0, 1.0, 0.0),
        resolution=resolution,
        field_of_view_y=75,
        is_render_colours=True,
        is_render_depth=False,
        is_render_annotations=False,
        is_render_instance=False,
        is_visualised=False,
        is_dir_world_space=False
    )
    log.info(f"Top-down camera attached at resolution {resolution}.")
    return cam

def attach_chase_camera(bng: BeamNGpy, vehicle: Vehicle, resolution=(640, 1080)) -> Camera:
    """
    Attaches a static chase camera behind and above the vehicle.
    """
    global _cam_current_res
    _cam_current_res = resolution
    cam = Camera(
        name="cam_chase_fixed",
        bng=bng,
        vehicle=vehicle,
        pos=(0.0, 10.0, 4.0),
        dir=(0.0, -12.0, -3.0),
        up=(0.0, 0.0, 1.0),
        resolution=resolution,
        field_of_view_y=75,
        is_render_colours=True,
        is_render_depth=False,
        is_render_annotations=False,
        is_render_instance=False,
        is_visualised=False,
        is_dir_world_space=False
    )
    log.info(f"Chase camera attached at resolution {resolution}.")
    return cam

def draw_heading_marker(top_img_bgr):
    """
    Draws a white triangle on the image to indicate 'forward'.
    """
    h, w = top_img_bgr.shape[:2]
    cx, cy = w // 2, h // 2
    size = max(8, min(w, h) // 24)
    pts = np.array([[cx, cy - size],
                    [cx - size, cy + size],
                    [cx + size, cy + size]], dtype=np.int32)
    cv2.fillConvexPoly(top_img_bgr, pts, (255, 255, 255))
    cv2.polylines(top_img_bgr, [pts], isClosed=True, color=(0, 0, 0), thickness=1)
    return top_img_bgr

def warmup_camera(cam: Camera, timeout: float = 8.0) -> bool:
    """
    Waits until the chase camera starts producing frames.
    """
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            blob = cam.poll()
            if isinstance(blob, dict) and "colour" in blob:
                log.info("Chase camera feed ready.")
                return True
        except Exception:
            time.sleep(0.2)
    log.warning("Camera warmup timed out.")
    return False

def extract_colour_frame_from_blob(blob):
    if not isinstance(blob, dict):
        raise ValueError("Camera blob not a dict")
    for k in ("colour", "colours", "color", "image", "rgb", "frame"):
        if k in blob:
            return blob[k], blob
    raise KeyError("No colour frame in camera blob.")

def normalize_to_bgr(image):
    global _cam_current_res
    if image is None:
        raise ValueError("No image given.")
    
    # Handle PIL Image
    if HAVE_PIL_IMAGE and isinstance(image, Image.Image):
        try:
            image = np.array(image.convert("RGB"))
        except Exception as e:
            raise ValueError(f"Failed to convert PIL.Image: {e}")

    # Handle ndarray
    if isinstance(image, np.ndarray):
        if image.ndim == 3:
            h, w, c = image.shape
            if c == 3:
                return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            if c == 4:
                return cv2.cvtColor(image, cv2.COLOR_RGBA2BGR)
        elif image.ndim == 2:
            return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    
    # Handle raw buffer (basic attempt)
    if isinstance(image, (bytes, bytearray)):
        try:
            arr = np.frombuffer(image, dtype=np.uint8)
            # Try to decode as JPEG
            decoded = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if decoded is not None:
                return decoded
            
            # Try to reshape as raw buffer
            if _cam_current_res:
                h, w = _cam_current_res[1], _cam_current_res[0]
                if arr.size == w * h * 4:
                    return cv2.cvtColor(arr.reshape(h, w, 4), cv2.COLOR_RGBA2BGR)
                if arr.size == w * h * 3:
                    return cv2.cvtColor(arr.reshape(h, w, 3), cv2.COLOR_RGB2BGR)
        except Exception as e:
            raise ValueError(f"Could not normalize raw buffer: {e}")

    raise ValueError(f"Unrecognized image format: {type(image)}")

def get_camera_frame(cam: Camera):
    """
    Polls the chase camera and returns a BGR numpy array.
    """
    blob = cam.poll()
    raw, meta = extract_colour_frame_from_blob(blob)
    frame = normalize_to_bgr(raw)
    return frame

def ensure_dir(path: str):
    try:
        os.makedirs(path, exist_ok=True)
    except Exception as e:
        log.warning(f"ensure_dir failed for {path}: {e}")


_frame_seq = 0
def save_llm_frame(jpeg_bytes: bytes, telemetry: dict) -> str:
    global _frame_seq
    if not SAVE_LLM_FRAMES:
        return ""
    try:
        ensure_dir(SNAPSHOT_DIR)
        ts_ms = int(time.time() * 1000)
        speed = float(telemetry.get("speed", 0.0))
        fname = f"{ts_ms:013d}_{_frame_seq:06d}_{speed:.3f}ms.jpg"
        fpath = os.path.join(SNAPSHOT_DIR, fname)
        with open(fpath, "wb") as f:
            f.write(jpeg_bytes)
        _frame_seq += 1

        if _frame_seq % 100 == 0:
            try:
                files = sorted([fn for fn in os.listdir(SNAPSHOT_DIR) if fn.lower().endswith(".jpg")])
                excess = len(files) - MAX_SAVED_FRAMES
                if excess > 0:
                    for fn in files[:excess]:
                        try:
                            os.remove(os.path.join(SNAPSHOT_DIR, fn))
                        except Exception:
                            pass
            except Exception as e:
                log.warning(f"Frame prune issue: {e}")

        return fpath
    except Exception as e:
        log.warning(f"Failed to save LLM frame: {e}")
        return ""


scenario = Scenario('utah', 'llm_drive')

# AI car
start_pos_ego = (923.983, 749.631, 236.251)
start_rot_ego = (0, 0, 0.707, 0.707)
scenario.add_vehicle(vehicle, pos=start_pos_ego, rot_quat=start_rot_ego)

# Parked Car
start_pos_other = (907.938, 773.502, 236.256)
start_rot_other_euler = (0, 0, -81.460, 1)
scenario.add_vehicle(vehicle2, pos=start_pos_other, rot_quat=start_rot_other_euler)

scenario.make(beamng)

try:
    beamng.load_scenario(scenario)
    beamng.start_scenario()
except AttributeError:
    beamng.scenario.load(scenario)
    beamng.scenario.start()

log.info("Scenario started — vehicle ready.")

log.info(f"Attaching cameras at {CAM_RES} resolution...")
topdown_cam = attach_topdown_camera(beamng, vehicle, resolution=CAM_RES)
chase_cam = attach_chase_camera(beamng, vehicle, resolution=CAM_RES)

log.info("Warming up top-down camera...")
if not warmup_camera(topdown_cam, timeout=CAM_WARMUP_TIMEOUT):
    log.error("Top-down camera warmup timed out. Exiting.")
    beamng.close()
    raise SystemExit("Camera warmup failed")

log.info("Warming up chase camera...")
if not warmup_camera(chase_cam, timeout=CAM_WARMUP_TIMEOUT):
    log.error("Chase camera warmup timed out. Exiting.")
    beamng.close()
    raise SystemExit("Camera warmup failed")
log.info("All camera feeds ready.")

log.info("Performing steering check (full left, full right)...")
steer_check_time = 0.75
try:
    vehicle.control(steering=-1.0, throttle=0.0, brake=0.0)
    time.sleep(steer_check_time)
    vehicle.control(steering=1.0, throttle=0.0, brake=0.0)
    time.sleep(steer_check_time)
    vehicle.control(steering=0.0, throttle=0.0, brake=0.0)
    time.sleep(0.5)
    log.info("Steering check complete.")
except Exception as e:
    log.warning(f"Could not perform steering check: {e}")



log.info("Waiting for first top-down camera frame...")
if not warmup_camera(topdown_cam, timeout=CAM_WARMUP_TIMEOUT):
    log.error("Top-down camera warmup timed out. Exiting.")
    beamng.close()
    raise SystemExit("Camera warmup failed")

def image_stats(frame_bgr: np.ndarray):
    if frame_bgr is None or not isinstance(frame_bgr, np.ndarray) or frame_bgr.size == 0:
        return {"valid": False}
    h, w = frame_bgr.shape[:2]
    return {"valid": True, "shape": [int(h), int(w), 3], "mean": float(frame_bgr.mean()), "std": float(frame_bgr.std())}

def jpeg_and_hash(frame_bgr: np.ndarray):
    ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    if not ok or buf is None or buf.size == 0:
        return None, None, None
    b = bytes(buf)
    sha1 = hashlib.sha1(b).hexdigest()
    return b, sha1, len(b)

def _downscale_for_llm(bgr, target_wh):
    th, tw = target_wh[1], target_wh[0]
    return cv2.resize(bgr, (tw, th), interpolation=cv2.INTER_AREA)

def extract_json_from_response(text: str) -> dict:
    """
    Finds and parses the first valid JSON object from a string.
    Handles markdown code blocks (
json ... 
) and simple text.
    """
    if not text:
        return {}
    match = re.search(r'```(?:json)?\s*({.*})\s*```', text, re.DOTALL | re.IGNORECASE)
    if match:
        json_str = match.group(1)
    else:
        # If no code block, try to find the first '{' and last '}'
        start_idx = text.find('{')
        end_idx = text.rfind('}')
        if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
            json_str = text[start_idx : end_idx + 1]
        else:
            json_str = text # Fallback: assume the whole string is JSON

    try:
        return json.loads(json_str)
    except json.JSONDecodeError as e:
        log.warning(f"Failed to decode extracted JSON: {e}")
        log.warning(f"Extracted string was: {json_str[:200]}...")
        return {} # Return empty dict on failure

def llm_infer(frame_bgr, telemetry, is_reverse: bool = False, recovery_hint: str = None, context_memory: list = None):
    small = _downscale_for_llm(frame_bgr, LLM_FRAME_SIZE)
    ok, buf = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), 78])
    if not ok:
        log.warning("JPEG encode failed; skipping LLM.")
        return ({"steering": 0.0, "throttle": 0.0, "brake": 0.0, "thought": "[fallback]"}, 0.0, True)

    jpeg_bytes = bytes(buf)
    saved_path = save_llm_frame(jpeg_bytes, telemetry)
    img_b64 = base64.b64encode(jpeg_bytes).decode("utf-8")

    gear_state = "REVERSE" if is_reverse else "DRIVE"

    parking_goal_txt = ""
    if PARK_TARGET is not None:
        parking_goal_txt = (
            f"PARKING GOAL: Stop inside a {PARK_RADIUS:.1f} m radius around the target; come to a full stop."
        )
    else:
        parking_goal_txt = "PARKING GOAL: No parking target. Explore safely."

    recovery_txt = ""
    if recovery_hint:
        recovery_txt = (
            f"IMMEDIATE HINT: {recovery_hint}"
        )
    
    # This formats the list of past failures into a string for the prompt
    context_txt = "You have a clean record so far. Keep it up."
    if context_memory:
        context_txt = "Review your recent performance and learn from your mistakes:\n" + "\n".join(context_memory)
    

    prompt = (
        "You are a super-intelligent, skillful, and **adaptive** AI driving assistant for BeamNG.tech. "
        "Your **primary goal** is **SKILLFUL EXPLORATION** and **LEARNING**. "
        "You must adapt your driving style based on your own failures. \n\n"
        
        "--- CAMERA & ORIENTATION ---\n"
        "You are using **TWO** cameras side-by-side in one image. "
        "**LEFT HALF:** A top-down (bird's-eye) view. Your red car is at the exact center. 'UP' in this half is 'FORWARD'. "
        "**RIGHT HALF:** A 3rd-person chase camera, looking forward from behind your car. "
        
        "--- *** CRITICAL: CONTROL SCHEME *** ---\n"
        "You are operating in a **CONTINUOUS** mode. This is a live environment. "
        "1. I send you an image and telemetry.\n"
        "2. You return a **single JSON command**.\n"
        "3. Your command (`steering`, `throttle`, `brake`) will be **HELD** until you send a new command (which will be in ~2.6 seconds).\n"
        "**THEREFORE: Your commands must be for continuous driving.** Plan for your actions to persist.\n\n"
        
        "--- CONTROL MAPPING ---\n"
        f"CURRENT STATE: {gear_state}\n"
        "**IF IN DRIVE:**\n"
        "  - `\"throttle\": 0.0...1.0` = **Accelerate Forward** (continuously)\n"
        "  - `\"brake\": 0.0...1.0`    = **Brake / Stop** (continuously)\n"
        "  - `\"steering\": -1.0...1.0`  = Left (-1) / Right (+1) (ANALOG)\n"
        "**IF IN REVERSE:**\n"
        "  - `\"throttle\": 0.0...1.0` = **Brake / Stop** (Use this to stop reversing)\n"
        "  - `\"brake\": 0.0...1.0`    = **Accelerate Reverse** (Use this to move backward continuously)\n"
        "  - `\"steering\": -1.0...1.0`  = Left/Right (Note: steering is reversed)\n\n"
        
        "--- RULES OF THOUGHT & STRATEGY ---\n"
        "1.  **THINK FIRST:** In your `thought` field, describe your assessment and your plan for the next few seconds.\n"
        "2.  **LEARN FROM MISTAKES:** Review your 'DYNAMIC MEMORY' below. If you see a pattern of failures (e.g., crashing at high speed), you **MUST** change your strategy. For example, if you keep crashing, drive slower and be less aggressive with steering.\n"
        "3.  **ANALOG STEERING:** You have full control. Use smooth, partial steering (e.g., `0.25`) for gentle turns.\n"
        "4.  **STAY ON THE ROAD:** It is highly recommended to stay on the paved road surface. \n"
        "5.  **DRIVE FREELY:** You have full freedom. Your goal is to explore. Be smart, but you are not required to be 'extremely cautious'.\n"
        "6.  **USE REVERSE WISELY:** Only use REVERSE (`brake` > 0 in REVERSE state) if you are stuck or need to maneuver.\n"
        f"7.  **PARKING:** {parking_goal_txt}\n"
        f"8.  **HINT:** {recovery_txt}\n\n"
        
        "--- ### DYNAMIC MEMORY (Your Recent Failures) ### ---\n"
        "This is a log of your most recent critical failures. You **MUST** use this to adapt your driving style.\n"
        f"{context_txt}\n\n"
        
        "--- CURRENT DATA ---\n"
        f"CURRENT TELEMETRY: {telemetry}\n\n"
        
        "--- OUTPUT FORMAT (JSON ONLY) ---\n"
        "Return ONLY a single, valid JSON object. No other text, explanations, or pre-amble. Your entire response must be the JSON.\n"
        '{"thought": "Your step-by-step analysis AND how you are adapting to past failures (if any).", "steering": 0.0, "throttle": 0.0, "brake": 0.0}'
    )


    audit = {
        "phase": "request",
        "model": MODEL_NAME,
        "telemetry": dict(telemetry),
        "image": {"bytes": len(jpeg_bytes)},
        "saved_image_path": saved_path,
        "prompt_meta": {"length": len(prompt)},
        "ts": time.time(),
    }
    write_ai_audit(audit)
    log.info(f"AI DRIVING ▶ Sending frame to {MODEL_NAME} | v={telemetry.get('speed', 0.0):.3f} | img {len(jpeg_bytes)}B")

    t_call0 = time.time()
    raw_content = None
    ai_response = {"steering": 0.0, "throttle": 0.0, "brake": 0.0, "thought": "[fallback]"}
    error_text = None

    try:
        response = client_fast.chat.completions.create(
            model=MODEL_NAME,
            temperature=0,
            messages=[
                {"role": "system",
                 "content": "Only return a valid JSON object including a 'thought' field — no extra text."},
                {"role": "user",
                 "content": [
                     {"type": "text", "text": prompt},
                     {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}" }},
                 ]},
            ],
        )
        raw_content = (response.choices[0].message.content or "").strip()
        ai_response = extract_json_from_response(raw_content)

        if not ai_response:
            raise ValueError("Failed to extract valid JSON from model response")

        ai_response["thought"] = str(ai_response.get("thought", "[AI provided no thought]"))
    except Exception as e:
        error_text = f"{type(e).__name__}: {e}"
        log.error(f"AI call failed: {error_text}")
        if raw_content:
            log.error(f"Failed to parse raw JSON: {raw_content[:180]}...")

    ai_response["steering"] = float(max(-1.0, min(1.0, ai_response.get("steering", 0.0))))
    ai_response["throttle"] = float(max(0.0, min(1.0, ai_response.get("throttle", 0.0))))
    ai_response["brake"]   = float(max(0.0, min(1.0, ai_response.get("brake",   0.0))))

    t_call = time.time() - t_call0
    audit_resp = {"phase": "response", "model": MODEL_NAME, "raw": raw_content, "parsed": ai_response,
                  "error": error_text, "latency_s": t_call, "ts": time.time()}
    write_ai_audit(audit_resp)

    if error_text:
        log.info(f"AI DRIVING ◀ Fallback controls | steer={ai_response['steering']:+.3f} thr={ai_response['throttle']:.3f} brk={ai_response['brake']:.3f}")
    else:
        log.info(f"AI DRIVING ◀ [AI: {ai_response['thought']}] | steer={ai_response['steering']:+.3f} thr={ai_response['throttle']:.3f} brk={ai_response['brake']:.3f}")

    return ai_response, t_call, bool(error_text)

def distance3(a, b):
    return float(((a[0]-b[0])**2 + (a[1]-b[1])**2 + (a[2]-b[2])**2) ** 0.5)

def compute_reward(telemetry, sensors, prev, context):
    speed = telemetry.get("speed", 0.0)
    steering = telemetry.get("steering", 0.0)
    throttle = telemetry.get("throttle", 0.0)

    prev_steer = prev.get("steering", 0.0) if prev else 0.0

    reward = -0.01

    speed_ms = float(speed)
    reward += 0.05 * min(speed_ms, 10.0) # Small reward for moving
    if speed_ms > 25.0:
        reward += -0.12 * (speed_ms - 25.0)

    dsteer = abs(steering - prev_steer)
    reward += -0.01 * dsteer # Reduced steering penalty

    dmg = 0.0
    dmg_delta = 0.0
    crash = False
    if isinstance(sensors, dict) and "damage" in sensors and isinstance(sensors["damage"], dict):
        ddata = sensors["damage"]
        dmg = float(ddata.get("deformGroupDamage", ddata.get("damage", 0.0)) or 0.0)
        prev_dmg = context.get("prev_dmg", 0.0) if context else 0.0
        dmg_delta = max(0.0, dmg - prev_dmg)
        reward += -25.0 * dmg_delta
        reward += -5.0 * max(0.0, dmg - 0.01)
        if dmg_delta >= DAMAGE_DELTA_CRASH or dmg >= DAMAGE_ABS_CRASH:
            crash = True
            reward += -50.0

    parked = False
    if PARK_TARGET is not None:
        pos = context.get("pos")
        if pos is not None:
            dist = distance3(pos, PARK_TARGET)
            inside = dist <= PARK_RADIUS
            stationary = speed_ms <= STATIONARY_SPEED_MS and context.get("stationary_time", 0.0) >= PARK_STATIONARY_SEC
            if inside and stationary:
                reward += +8.0
                parked = True
            elif inside and speed_ms <= 1.0:
                reward += +0.5

    stuck = False
    if (speed_ms < STUCK_SPEED_MS and throttle > STUCK_THROTTLE_MIN
            and context.get("since_move_sec", 0.0) >= STUCK_SEC):
        reward += -5.0
        stuck = True

    return reward, {"crash": crash, "stuck": stuck, "dmg": dmg, "dmg_delta": dmg_delta, "parked": parked}

def log_experience(memory, state, action, reward, next_state, flags):
    if len(memory) < LOG_LIMIT:
        memory.append({"state": state, "action": action, "reward": reward, "next_state": next_state, "flags": flags})

def init_csv_logger(path):
    is_new = not os.path.exists(path)
    f = open(path, "a", newline="", encoding="utf-8")
    writer = csv.writer(f)
    if is_new:
        writer.writerow(["t", "speed", "steering", "throttle", "brake", "reward", "crash", "stuck", "parked"])
    return f, writer


log_file, log_writer = init_csv_logger(CSV_LOG_PATH)

last_safe = {"pos": start_pos_ego, "rot_quat": start_rot_ego, "timestamp": time.time()}

def snapshot_safe_checkpoint(v_state, dmg):
    global last_safe
    pos = v_state.get("pos")
    rotq = v_state.get("rot") or v_state.get("rot_quat") or None
    speed_vec = v_state.get("vel", (0.0, 0.0, 0.0))
    speed_ms = float((speed_vec[0]**2 + speed_vec[1]**2 + speed_vec[2]**2)**0.5)
    if pos and rotq and (dmg < 0.02) and (speed_ms < 6.0):
        last_safe = {"pos": pos, "rot_quat": rotq, "timestamp": time.time()}

def recover_from_crash(reason="damage"):
    log.error(f"*** RECOVERY DETECTED ({reason}) — initiating recovery ***")
    ok = False
    try:
        vehicle.teleport(pos=last_safe["pos"], rot_quat=last_safe["rot_quat"])
        ok = True
        log.info("Teleport to last safe checkpoint succeeded.")
    except Exception as e:
        log.warning(f"Teleport to last safe failed: {e}")
    if not ok:
        try:
            vehicle.teleport(pos=start_pos, rot_quat=start_rot_quat)
            ok = True
            log.info("Teleport to original spawn succeeded.")
        except Exception as e:
            log.warning(f"Teleport to original spawn failed: {e}")
    if not ok:
        try:
            beamng.restart_scenario()
            ok = True
            log.info("Scenario restarted.")
        except Exception as e:
            log.error(f"Scenario restart failed: {e}")

    try:
        t1 = time.time() + RECOVERY_BRAKE_SEC
        while time.time() < t1:
            vehicle.control(steering=0.0, throttle=0.0, brake=1.0)
            time.sleep(0.05)
        t2 = time.time() + RECOVERY_CLEAR_SEC
        while time.time() < t2:
            vehicle.control(steering=0.0, throttle=0.15, brake=0.0)
            time.sleep(0.05)
        vehicle.control(steering=0.0, throttle=0.0, brake=0.0)
    except Exception as e:
        log.warning(f"Recovery routine encountered an issue: {e}")

    return ok

def safe_stop_controls(is_reverse):
    """
    Returns the controls for a "panic stop".
    This is now a simple brake, not the old throttle+brake combo.
    """
    return {"steering": 0.0, "throttle": 0.0, "brake": 1.0}

def apply_speed_limiters(controls, speed_ms, is_reverse):
    return controls


log.info("AI driving started (Ctrl+C to stop).")
log.info(f"Using model: {MODEL_NAME}")
log.info(f"Targeting {1.0 / TARGET_STEP_TIME:.1f} FPS (loop time: {TARGET_STEP_TIME}s)")
log.info(f"LLM calls every {CALL_EVERY_N_STEPS} steps (~{CALL_EVERY_N_STEPS * TARGET_STEP_TIME:.1f}s).")
log.info(f"AI is in CONTINUOUS control mode (commands are held).")
log.info(f"AI is using DYNAMIC PROMPTING to 'learn' from failures.")

memory = []
prev_state = None
t0 = time.time()
loop_start_time = time.time()

prev_dmg = 0.0
since_move_t0 = time.time()
stationary_t0 = time.time()
last_ai_ok_ts = 0.0
consec_slow_calls = 0
cooldown_until = 0.0
last_controls = {"steering": 0.0, "throttle": 0.0, "brake": 0.0}
last_recovery_hint = None

# This holds the "rules" the LLM generates for itself
# We limit it to the 10 most recent failures.
dynamic_context_memory = deque(maxlen=10)
last_ai_thought = "[No thought yet]" # Stores the LLM's last thought
step_idx = 0
try:
    while True:
        v_sensors = vehicle.poll_sensors() or {}

        is_reverse = False
        if HAVE_EXTRA_SENSORS and "electrics" in v_sensors and isinstance(v_sensors["electrics"], dict):
            electrics_data = v_sensors.get("electrics", {})
            speed = float(electrics_data.get("wheelspeed", 0.0))
            is_reverse = bool(electrics_data.get("reverse", False))
        else:
            vel = vehicle.state.get("vel", (0.0, 0.0, 0.0))
            speed = float((vel[0] ** 2 + vel[1] ** 2 + vel[2] ** 2) ** 0.5)

        try:
            frame_top = get_camera_frame(topdown_cam)
            frame_chase = get_camera_frame(chase_cam)
        except Exception as e:
            log.warning(f"No frame this tick (camera read issue): {e}")
            time.sleep(0.05)
            continue
        frame_top = cv2.rotate(frame_top, cv2.ROTATE_180)
        frame = np.hstack((frame_top, frame_chase))
        stats = image_stats(frame)
        if not stats.get("valid", False):
            log.warning("Frame invalid; skipping tick.")
            time.sleep(0.05)
            continue

        telemetry = {
            "speed": speed,
            "steering": vehicle.state.get("steering", 0.0),
            "throttle": vehicle.state.get("throttle", 0.0),
        }

        now = time.time()
        if speed > STUCK_SPEED_MS:
            since_move_t0 = now
        if speed <= STATIONARY_SPEED_MS:
            stationary_elapsed = now - stationary_t0
        else:
            stationary_t0 = now
            stationary_elapsed = 0.0

        do_llm = (now >= cooldown_until) and \
                 (step_idx % CALL_EVERY_N_STEPS == 0)

        if do_llm:
            ai_response, latency, had_error = llm_infer(
                frame, 
                telemetry, 
                is_reverse, 
                recovery_hint=last_recovery_hint,
                context_memory=list(dynamic_context_memory)
            )
            last_recovery_hint = None

            if latency > CALL_BUDGET_SEC or had_error:
                consec_slow_calls += 1
                log.warning(f"LLM call over budget ({latency:.2f}s) or error={had_error}. Slow streak={consec_slow_calls}.")
                if consec_slow_calls >= LLM_SLOW_THRESHOLD:
                    cooldown_until = now + LLM_COOLDOWN_SEC
                    log.warning(f"Entering LLM cooldown until {cooldown_until:.1f} (epoch).")
            else:
                consec_slow_calls = 0
                last_ai_thought = ai_response.get("thought", "[Thought not provided]")

            last_controls = {
                "steering": ai_response.get("steering", 0.0),
                "throttle": ai_response.get("throttle", 0.0),
                "brake": ai_response.get("brake", 0.0),
            }
            last_ai_ok_ts = now
        
        elapsed_time = now - t0

        if (now - last_ai_ok_ts) > MAX_NO_RESPONSE_SEC:
            log.warning("LLM watchdog: no successful response recently — switching to safe stop.")
            last_controls = safe_stop_controls(is_reverse)
        controls = dict(last_controls)

        if elapsed_time < 5.0 and speed < 0.05 and not is_reverse and controls.get("brake", 0.0) > 0.0:
            log.warning("Startup protection: neutralizing brake at zero speed.")
            controls["throttle"] = 0.0
            controls["brake"] = 0.0

        controls = apply_speed_limiters(controls, speed, is_reverse)

        vehicle.control(**controls)

        pos_now = vehicle.state.get("pos")
        context = {"prev_dmg": prev_dmg, "pos": pos_now,
                   "since_move_sec": now - since_move_t0, "stationary_time": stationary_elapsed}

        reward, flags = compute_reward(
            {**telemetry, **controls}, v_sensors, prev_state["telemetry"] if prev_state else None, context
        )

        if flags["crash"] or flags["stuck"]:
            reason = "damage" if flags["crash"] else "stuck"
            speed_kph = telemetry.get("speed", 0) * 3.6
            
            log.warning(f"Event: {reason} at {speed_kph:.1f} kph. Generating context rule.")
            
            rule_text = f"RULE: I just got '{reason}' at {speed_kph:.0f} kph. My last thought was: '{last_ai_thought}'. I MUST adapt my strategy to avoid this."
            dynamic_context_memory.append(rule_text)
            log.info(f"Added to memory: {rule_text}")
           
            vehicle.control(**safe_stop_controls(is_reverse))
            last_controls = safe_stop_controls(is_reverse)
            
            last_recovery_hint = f"You just {reason}! You must get unstuck (likely using REVERSE)."

            since_move_t0 = time.time()
            stationary_t0 = time.time()

        snapshot_safe_checkpoint(vehicle.state, flags.get("dmg", 0.0))

        next_state = {"image_stats": stats, "telemetry": telemetry}
        if prev_state:
            log_experience(memory, prev_state, controls, reward, next_state, flags)
        prev_state = next_state

        t = time.time() - t0
        log_writer.writerow([f"{t:.2f}", f"{speed:.4f}", controls["steering"], controls["throttle"], controls["brake"],
                             f"{reward:.4f}", int(flags["crash"]), int(flags["stuck"]), int(flags["parked"])])
        log_file.flush()

        prev_dmg = flags.get("dmg", prev_dmg)

        loop_elapsed = time.time() - loop_start_time
        sleep_time = TARGET_STEP_TIME - loop_elapsed
        if sleep_time > 0:
            time.sleep(sleep_time)
        elif loop_elapsed > TARGET_STEP_TIME:
            log.warning(f"Loop slow! target {TARGET_STEP_TIME:.3f}s, actual {loop_elapsed:.3f}s")

        loop_start_time = time.time()
        log.info(f"[{t:6.2f}s] v={speed:6.3f} m/s | R={reward:+.3f} | dmgΔ={flags['dmg_delta']:.3f} | mem={len(dynamic_context_memory)}")

        if len(memory) >= LOG_LIMIT:
            log.info("######### CSV log limit reached, stopping loop.")
            break

        step_idx += 1
except KeyboardInterrupt:
    log.info("Manual stop received — exiting control loop.")
except Exception as e:
    log.error(f"FATAL ERROR in main loop: {e}", exc_info=True)
    log.error("The simulation connection was likely lost or the game crashed.")
finally:
    log.info("Exiting main loop and closing resources.")
    try:
        log_file.close()
    except Exception:
        pass
    try:
        beamng.close()
    except Exception:
        pass

log.info("BeamNG session closed. Goodbye!")