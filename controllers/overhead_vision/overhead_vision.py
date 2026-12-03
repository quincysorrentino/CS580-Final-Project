"""Overhead camera controller: detect parts (bottle, clock, ball) with YOLO and broadcast them.

Pipeline (every INFER_EVERY_N_STEPS sim steps):
  1. Grab the camera image (BGRA bytes) -> numpy BGR array.
  2. Run a COCO-pretrained YOLO11n model, keeping only the classes in TARGET_CLASSES.
  3. Convert each box center from pixels to world (x, y) with the pinhole model.
  4. Send a heartbeat {"frame": sim_time} for the processed frame, then one
     JSON message per detection over the Emitter (channel 1):
       {"t": sim_time, "class": "bottle", "conf": 0.87, "x": -0.80, "y": 0.10}

Experiment 1: when part_spawner runs with controllerArgs "exp1" it writes the
current condition into this robot's customData as JSON
({"name", "img_noise", "pos_noise", "seed", "start", "frames_dir"}). Then:
  - img_noise: Gaussian noise (std dev, fraction of full scale) is added to
    every pixel before YOLO sees the image,
  - pos_noise: Gaussian noise (std dev, meters) is added to each detection's
    x and y before it is sent,
  - one raw + one annotated frame is saved per condition, SNAP_AFTER_S into it,
  - per-detection console printing is turned off.

Object survey: when part_spawner runs with controllerArgs "survey", customData
is {"survey": true, "snap": <name or "">, "frames_dir": ...}. Every detection of
ANY COCO class is then sent as {"t", "label", "conf", "x", "y"} (no "class"
key, so the arm ignores it), and one annotated frame is saved each time "snap"
changes to a new name.

Note: the camera's Recognition node is NOT used here. Detection is YOLO only.
"""

import json
import math
import os
import sys
import time

import cv2
import numpy as np
import torch
import ultralytics
from ultralytics import YOLO

from controller import Robot

# ----------------------------------------------------------------------------
# Settings (change these, not the code below)
# ----------------------------------------------------------------------------
INFER_EVERY_N_STEPS = 4      # YOLO is slow relative to the 16 ms sim step
CONF_THRESHOLD = 0.25        # minimum YOLO confidence to keep a detection
PRINT_ALL_CLASSES = True     # debug: also print non-fruit detections (not sent)
SAVE_FIRST_N_FRAMES = 3      # save this many frames (raw + annotated) to ./frames
SNAP_AFTER_S = 8.0           # exp1: the condition's first part is under the camera by then

# COCO class ids in the pretrained model -> the names we send to the arm
TARGET_CLASSES = {32: "ball", 39: "bottle", 74: "clock"}   # 32 = COCO "sports ball"

# Camera pose in the world. Must match DEF OVERHEAD_CAMERA in conveyor_ur5e.wbt.
# (A plain Robot cannot read its own pose, so it is written down here.)
CAMERA_X, CAMERA_Y, CAMERA_Z = -1.0, 0.0, 1.6

# Height of each object's CENTER above the belt, used for the pixel->world
# scale. The box drawn by YOLO includes the object's visible sides, so its
# center lines up best with the object's mid-height, not its top.
BELT_TOP_Z = 0.60
CENTER_HEIGHT_ABOVE_BELT = {
    "bottle": 0.044,   # lying on its side, radius ~4.4 cm
    "ball": 0.055,        # 11 cm soccer ball
    "clock": 0.010,       # lying face up, 2 cm thick
}

CONTROLLER_DIR = os.path.dirname(os.path.abspath(__file__))
WEIGHTS = os.path.join(CONTROLLER_DIR, "yolo11n.pt")   # downloaded on first run
FRAMES_DIR = os.path.join(CONTROLLER_DIR, "frames")


def camera_to_bgr(camera):
    """Webots gives BGRA bytes, row-major. Reshape to (H, W, 4) and drop alpha."""
    h, w = camera.getHeight(), camera.getWidth()
    bgra = np.frombuffer(camera.getImage(), dtype=np.uint8).reshape((h, w, 4))
    return np.ascontiguousarray(bgra[:, :, :3])


def pixel_to_world(u, v, img_w, img_h, fov, object_center_z):
    """Pinhole model for a camera looking straight down.

    u = pixel column (0 at left), v = pixel row (0 at top).
    object_center_z = world height of the object's center (sets the scale).

    Scale: at distance d below the camera, the image spans 2*d*tan(fov/2)
    meters horizontally, so one pixel = that / image width. (fov is the
    horizontal field of view; pixels are square, so the same scale works
    vertically.)

    Axes: the Webots camera looks along its local +X, with local +Z = image up
    and local +Y = image left. The camera is rotated 90 deg about world Y
    (rotation 0 1 0 1.5708), which turns local +X to world -Z (looking down),
    local +Z to world +X, and local +Y stays world +Y. So:
        image up    (v decreasing) -> world +X  (the belt's travel direction)
        image left  (u decreasing) -> world +Y
    """
    d = CAMERA_Z - object_center_z
    meters_per_pixel = 2.0 * d * math.tan(fov / 2.0) / img_w
    x = CAMERA_X + (img_h / 2.0 - v) * meters_per_pixel
    y = CAMERA_Y + (img_w / 2.0 - u) * meters_per_pixel
    return x, y


def add_image_noise(frame, sigma, rng):
    """Gaussian pixel noise, sigma as a fraction of the 0..255 range."""
    if sigma <= 0:
        return frame
    noisy = frame.astype(np.float32) + rng.normal(0.0, sigma * 255.0, frame.shape).astype(np.float32)
    return np.clip(noisy, 0, 255).astype(np.uint8)


def read_condition(robot, current, raw_prev):
    """Parse customData (set by part_spawner in exp1 mode). Returns (cond, raw)."""
    raw = robot.getCustomData()
    if raw == raw_prev:
        return current, raw
    cond = json.loads(raw) if raw else None
    if cond and cond.get("survey"):
        cond["snapped"] = not cond.get("snap")
        return cond, raw
    if cond:
        cond["rng"] = np.random.default_rng(cond["seed"])
        cond["snapped"] = False
        print(f"[vision] condition '{cond['name']}': img_noise={cond['img_noise']} "
              f"pos_noise={cond['pos_noise']}", flush=True)
    return cond, raw


def main():
    print(f"[vision] python {sys.version.split()[0]} ({sys.executable})", flush=True)
    print(f"[vision] ultralytics {ultralytics.__version__}, torch {torch.__version__}", flush=True)

    robot = Robot()
    timestep = int(robot.getBasicTimeStep())

    camera = robot.getDevice("camera")
    camera.enable(timestep)
    emitter = robot.getDevice("emitter")

    img_w, img_h, fov = camera.getWidth(), camera.getHeight(), camera.getFov()
    print(f"[vision] camera {img_w}x{img_h}, fov {fov:.3f} rad", flush=True)

    # Load the model once. Use the Apple GPU (mps) if available.
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = YOLO(WEIGHTS)
    model.predict(np.zeros((img_h, img_w, 3), np.uint8), device=device, verbose=False)  # warm-up
    print(f"[vision] loaded {os.path.basename(WEIGHTS)} on {device}", flush=True)

    if SAVE_FIRST_N_FRAMES > 0:
        os.makedirs(FRAMES_DIR, exist_ok=True)
    frames_saved = 0
    step = 0
    cond, cond_raw = None, None

    while robot.step(timestep) != -1:
        step += 1
        if step % INFER_EVERY_N_STEPS != 0:
            continue

        t_sim = robot.getTime()
        cond, cond_raw = read_condition(robot, cond, cond_raw)
        frame = camera_to_bgr(camera)
        if cond and not cond.get("survey"):
            frame = add_image_noise(frame, cond["img_noise"], cond["rng"])

        t0 = time.perf_counter()
        result = model.predict(frame, conf=CONF_THRESHOLD, device=device, verbose=False)[0]
        infer_ms = (time.perf_counter() - t0) * 1000
        emitter.send(json.dumps({"frame": round(t_sim, 3)}))

        if cond and cond.get("survey"):
            for box in result.boxes:
                u, v = box.xywh[0][:2].tolist()
                x, y = pixel_to_world(u, v, img_w, img_h, fov, BELT_TOP_Z + 0.03)
                emitter.send(json.dumps({"t": round(t_sim, 3), "label": model.names[int(box.cls)],
                                         "conf": round(float(box.conf), 3),
                                         "x": round(x, 4), "y": round(y, 4)}))
            if not cond["snapped"]:
                cv2.imwrite(os.path.join(cond["frames_dir"], cond["snap"] + ".png"), result.plot())
                cond["snapped"] = True
            continue

        for box in result.boxes:
            cls_id = int(box.cls)
            conf = float(box.conf)
            u, v = box.xywh[0][:2].tolist()   # box center in pixels

            if cls_id not in TARGET_CLASSES:
                if PRINT_ALL_CLASSES and not cond:
                    print(f"[vision] t={t_sim:.2f} ignored '{model.names[cls_id]}' "
                          f"conf={conf:.2f} at pixel ({u:.0f},{v:.0f})", flush=True)
                continue

            name = TARGET_CLASSES[cls_id]
            z_center = BELT_TOP_Z + CENTER_HEIGHT_ABOVE_BELT[name]
            x, y = pixel_to_world(u, v, img_w, img_h, fov, z_center)
            if cond and cond["pos_noise"] > 0:
                dx, dy = cond["rng"].normal(0.0, cond["pos_noise"], 2)
                x, y = x + float(dx), y + float(dy)
            msg = {"t": round(t_sim, 3), "class": name,
                   "conf": round(conf, 3), "x": round(x, 4), "y": round(y, 4)}
            emitter.send(json.dumps(msg))
            if not cond:
                print(f"[vision] {json.dumps(msg)}  pixel=({u:.0f},{v:.0f})  "
                      f"infer={infer_ms:.0f}ms", flush=True)

        if cond and not cond["snapped"] and t_sim >= cond["start"] + SNAP_AFTER_S:
            base = os.path.join(cond["frames_dir"], cond["name"])
            cv2.imwrite(base + "_raw.png", frame)
            cv2.imwrite(base + "_yolo.png", result.plot())
            cond["snapped"] = True
        elif not cond and frames_saved < SAVE_FIRST_N_FRAMES:
            cv2.imwrite(os.path.join(FRAMES_DIR, f"frame_{frames_saved}_raw.png"), frame)
            cv2.imwrite(os.path.join(FRAMES_DIR, f"frame_{frames_saved}_yolo.png"), result.plot())
            frames_saved += 1


main()
