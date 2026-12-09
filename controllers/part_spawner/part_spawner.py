"""Supervisor: spawn random parts at the start of the conveyor.

The three parts in the world (PART_BOTTLE, PART_CLOCK, PART_BALL) are used as
templates: on Play they are copied and removed. After that, a random part
(duplicates allowed) is spawned every few seconds at a random sideways
position, and parts are deleted once they near the end of the belt.

controllerArgs of DEF PART_SPAWNER picks the mode:
  (none)  -> just spawn parts forever (normal demo)
  "exp1"  -> run Experiment 1 (perception under visual uncertainty). Extra
             args limit it to those conditions, e.g. ["exp1", "baseline"].
             For each condition in experiments/exp1_conditions.json it:
               - sets the lighting (luminosity of DEF SKY / SKY_LIGHT),
               - tells overhead_vision the noise levels via the camera robot's
                 customData field,
               - spawns the same seeded sequence of parts,
               - scores every detection against ground truth (it hears the
                 same channel-1 messages as the arm) and records where each
                 part ends up (right bin, wrong bin, missed, dropped).
             Results go to experiments/results/exp1_<timestamp>/ and the
             simulation pauses when every condition is done.
  "exp2"  -> run Experiment 2 (greedy vs deadline-aware picking), with 
             conditions from experiments/exp2_conditions.json: every
             (gap_mean, strategy) pair, irregular spawn gaps, and the arm
             restarted with that strategy via DEF UR5E's controllerArgs. The
             arm logs each pick to picks.csv in the run directory.
  "survey" -> slide candidate objects (SURVEY_CANDIDATES) under the camera
             and record what YOLO calls them; results in
             experiments/results/survey_<timestamp>/.
"""

import csv
import json
import math
import os
import random
import statistics
import sys
import time

from controller import Supervisor

SPAWN_X = -1.8          # belt runs x = -2..2 and moves toward +X
END_X = 1.5             # delete parts here (bottle sticks out 0.3 m past its origin)
Y_RANGE = (-0.1, 0.1)   # random sideways offset on the 0.5 m wide belt
GAP_S = (3.0, 6.0)      # random time between spawns, seconds
CLEAR = 0.3             # wait if a part is still this close to the spawn point (m)

# --- Experiment 1 scoring ---------------------------------------------------
BELT_SPEED = 0.1        # m/s, must match the ConveyorBelt speed
BELT_MIN_Z = 0.55       # a part above this is on the belt (belt top is 0.60)
VIEW_X = (-1.25, -0.75) # part center in this x range = whole part in camera view
MATCH_GATE = 0.15       # m; a detection farther than this from every part is a false positive
BIN_XY = {"bottle": (-0.5, -1.05), "clock": (0.0, -1.05), "ball": (0.5, -1.05)}
BIN_HALF = 0.25         # bins are 0.4 m square; a little slack for parts on the rim
LOW_Z = 0.35            # a part below this has left the belt (bins are 0.25 m tall)
STUCK_S = 60.0          # give up on a part this long after it spawned
SETTLE_S = 3.0          # wait after the last part resolves before the next condition

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RESULTS_DIR = os.path.join(ROOT, "experiments", "results")
CLASS_OF = {"PART_BOTTLE": "bottle", "PART_CLOCK": "clock", "PART_BALL": "ball"}

sup = Supervisor()
dt = int(sup.getBasicTimeStep())
children = sup.getRoot().getField("children")

# Copy each template part (as VRML text + its height), then remove it.
templates = []
for def_name in CLASS_OF:
    node = sup.getFromDef(def_name)
    vrml = node.exportString().removeprefix(f"DEF {def_name} ")
    z = node.getField("translation").getSFVec3f()[2]
    templates.append((def_name, vrml, z))
    node.remove()


def spawn(rng):
    """Import a random template at the start of the belt. Returns (node, class, y) or None."""
    def_name, vrml, z = rng.choice(templates)
    y = rng.uniform(*Y_RANGE)
    count = children.getCount()
    children.importMFNodeFromString(-1, vrml)
    if children.getCount() == count:          # import failed (error printed by Webots)
        return None
    node = children.getMFNode(-1)
    node.getField("translation").setSFVec3f([SPAWN_X, y, z])
    return node, CLASS_OF[def_name], y


def spawn_point_clear(nodes):
    return not any(abs(n.getPosition()[0] - SPAWN_X) < CLEAR for n in nodes)


# ----------------------------------------------------------------------------
# Normal mode
# ----------------------------------------------------------------------------
def run_normal():
    parts = []
    next_spawn = 0.0
    while sup.step(dt) != -1:
        t = sup.getTime()
        for p in parts[:]:
            if p.getPosition()[0] > END_X:
                p.remove()
                parts.remove(p)
        if t < next_spawn or not spawn_point_clear(parts):
            continue
        spawned = spawn(random)
        if spawned is None:
            next_spawn = t + 1.0
            continue
        parts.append(spawned[0])
        print(f"[spawner] t={t:.2f} spawned {spawned[1]} y={spawned[2]:+.3f}", flush=True)
        next_spawn = t + random.uniform(*GAP_S)


# ----------------------------------------------------------------------------
# Experiment 1
# ----------------------------------------------------------------------------
def pct(values, q):
    if not values:
        return float("nan")
    s = sorted(values)
    return s[min(len(s) - 1, int(round(q * (len(s) - 1))))]


def mean(values):
    return statistics.fmean(values) if values else float("nan")


class Experiment:
    DET_FIELDS = ["condition", "t", "pred_class", "conf", "det_x", "det_y", "part_id",
                  "true_class", "true_x", "true_y", "err_m", "in_view"]
    PART_FIELDS = ["condition", "part_id", "true_class", "spawn_y", "frames_in_view",
                   "frames_detected", "frames_correct_class", "outcome", "bin", "t_resolved"]

    def __init__(self, only=(), kind="exp1"):
        self.kind = kind
        with open(os.path.join(ROOT, "experiments", f"{kind}_conditions.json")) as f:
            cfg = json.load(f)
        if kind == "exp2":
            cfg["conditions"] = exp2_conditions(cfg)
        self.conditions = cfg["conditions"]
        if only:                                   # e.g. controllerArgs ["exp1", "baseline"]
            self.conditions = [c for c in self.conditions if c["name"] in only]
            missing = set(only) - {c["name"] for c in self.conditions}
            if missing:
                sys.exit(f"[{kind}] unknown condition(s): {', '.join(sorted(missing))}")
        self.n_parts = cfg["parts_per_condition"]
        self.seed = cfg["seed"]

        self.run_dir = os.path.join(RESULTS_DIR, time.strftime(f"{kind}_%Y%m%d-%H%M%S"))
        os.makedirs(os.path.join(self.run_dir, "frames"), exist_ok=True)
        with open(os.path.join(self.run_dir, "conditions.json"), "w") as f:
            json.dump(cfg, f, indent=2)
        self.det_file = self._csv("detections.csv", self.DET_FIELDS)
        self.part_file = self._csv("parts.csv", self.PART_FIELDS)
        self.summaries = []

        self.receiver = sup.getDevice("receiver")
        self.receiver.enable(dt)
        self.vision = sup.getFromDef("OVERHEAD_CAMERA")
        self.lights = [sup.getFromDef(d) for d in ("SKY", "SKY_LIGHT")]
        if None in self.lights:
            print(f"[{kind}] WARNING: DEF SKY / SKY_LIGHT not found; lighting won't change", flush=True)
        self.next_id = 0
        self.arm = sup.getFromDef("UR5E")
        self.arm_args = self.arm.getField("controllerArgs")
        self.arm_args_orig = [self.arm_args.getMFString(i) for i in range(self.arm_args.getCount())]
        self.restart_arm = False

    def _csv(self, name, fields):
        f = open(os.path.join(self.run_dir, name), "w", newline="")
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        return f, w

    # --- one condition ------------------------------------------------------
    def start(self, i):
        c = self.conditions[i]
        self.cond = c
        self.rng = random.Random(self.seed)       # same part sequence every condition
        self.active, self.done = [], []
        self.spawned = 0
        self.next_spawn = sup.getTime()
        self.settle_since = None
        self.frames = 0
        self.dets = []
        for node in self.lights:
            if node:
                node.getField("luminosity").setSFFloat(float(c["light"]))
        self.vision.getField("customData").setSFString(json.dumps({
            "name": c["name"], "img_noise": c["img_noise"], "pos_noise": c["pos_noise"],
            "seed": self.seed + i, "start": sup.getTime(),
            "frames_dir": os.path.join(self.run_dir, "frames"),
        }))
        self.t_first_spawn = self.t_last_spawn = None
        if "strategy" in c:
            self.set_arm_args([c["strategy"], c["name"], os.path.join(self.run_dir, "picks.csv")])
            self.restart_arm = True
            print(f"[{self.kind}] ({i + 1}/{len(self.conditions)}) condition '{c['name']}': "
                  f"strategy={c['strategy']} gap_mean={c['gap_mean']}s", flush=True)
        else:
            print(f"[{self.kind}] ({i + 1}/{len(self.conditions)}) condition '{c['name']}': "
                  f"img_noise={c['img_noise']} pos_noise={c['pos_noise']} light={c['light']}", flush=True)

    def set_arm_args(self, args):
        while self.arm_args.getCount():
            self.arm_args.removeMF(0)
        for a in args:
            self.arm_args.insertMFString(-1, a)

    def spawn_gap(self):
        c = self.cond
        if "gap_mean" not in c:
            return self.rng.uniform(*GAP_S)
        return c["min_gap"] + self.rng.expovariate(1.0 / (c["gap_mean"] - c["min_gap"]))

    def on_belt(self, p):
        x, y, z = p["node"].getPosition()
        return (x, y) if z > BELT_MIN_Z else None

    def handle(self, msg, now):
        if "frame" in msg:
            # One camera frame was processed: every part fully in view counts
            # as an opportunity to be detected.
            self.frames += 1
            for p in self.active:
                xy = self.on_belt(p)
                if xy and VIEW_X[0] <= xy[0] - BELT_SPEED * (now - msg["frame"]) <= VIEW_X[1]:
                    p["frames_in_view"] += 1
            return

        t = msg["t"]
        best, best_d, best_xy = None, MATCH_GATE, None
        for p in self.active:
            xy = self.on_belt(p)
            if not xy:
                continue
            true_xy = (xy[0] - BELT_SPEED * (now - t), xy[1])   # where it was when the frame was taken
            d = math.dist(true_xy, (msg["x"], msg["y"]))
            if d <= best_d:
                best, best_d, best_xy = p, d, true_xy
        row = {"condition": self.cond["name"], "t": t, "pred_class": msg["class"],
               "conf": msg["conf"], "det_x": msg["x"], "det_y": msg["y"]}
        if best is None:
            row.update(part_id="", true_class="", true_x="", true_y="", err_m="", in_view=0)
        else:
            in_view = VIEW_X[0] <= best_xy[0] <= VIEW_X[1]
            row.update(part_id=best["id"], true_class=best["cls"], true_x=round(best_xy[0], 4),
                       true_y=round(best_xy[1], 4), err_m=round(best_d, 4), in_view=int(in_view))
            if in_view and best["last_hit"] != t:        # at most one hit per frame per part
                best["last_hit"] = t
                best["frames_detected"] += 1
                best["frames_correct_class"] += msg["class"] == best["cls"]
        self.dets.append(row)

    def resolve(self, p, outcome, bin_cls, now):
        p["node"].remove()
        self.active.remove(p)
        p.update(outcome=outcome, bin=bin_cls or "", t_resolved=round(now, 2))
        self.done.append(p)
        print(f"[{self.kind}] t={now:.2f} part #{p['id']} {p['cls']}: {outcome}"
              f"{' (' + bin_cls + ' bin)' if bin_cls else ''}", flush=True)

    def check_outcomes(self, now):
        for p in self.active[:]:
            x, y, z = p["node"].getPosition()
            if x > END_X and z > BELT_MIN_Z:
                self.resolve(p, "missed", None, now)
            elif z < LOW_Z:
                bin_cls = next((c for c, (bx, by) in BIN_XY.items()
                                if abs(x - bx) < BIN_HALF and abs(y - by) < BIN_HALF), None)
                if bin_cls is None:
                    self.resolve(p, "dropped", None, now)
                else:
                    self.resolve(p, "sorted" if bin_cls == p["cls"] else "wrong_bin", bin_cls, now)
            elif now - p["t_spawn"] > STUCK_S:
                self.resolve(p, "stuck", None, now)

    def maybe_spawn(self, now):
        if (self.spawned >= self.n_parts or now < self.next_spawn
                or not spawn_point_clear([p["node"] for p in self.active])):
            return
        spawned = spawn(self.rng)
        if spawned is None:
            self.next_spawn = now + 1.0
            return
        node, cls, y = spawned
        self.active.append({"id": self.next_id, "node": node, "cls": cls, "y": y, "t_spawn": now,
                            "frames_in_view": 0, "frames_detected": 0,
                            "frames_correct_class": 0, "last_hit": None})
        self.next_id += 1
        self.spawned += 1
        self.t_first_spawn = self.t_first_spawn if self.t_first_spawn is not None else now
        self.t_last_spawn = now
        self.next_spawn = now + self.spawn_gap()

    def finished(self, now):
        if self.spawned < self.n_parts or self.active:
            self.settle_since = None
            return False
        self.settle_since = self.settle_since or now
        return now - self.settle_since >= SETTLE_S

    def finish(self):
        name = self.cond["name"]
        _, dw = self.det_file
        dw.writerows(self.dets)
        _, pw = self.part_file
        for p in self.done:
            pw.writerow({"condition": name, "part_id": p["id"], "true_class": p["cls"],
                         "spawn_y": round(p["y"], 4), "frames_in_view": p["frames_in_view"],
                         "frames_detected": p["frames_detected"],
                         "frames_correct_class": p["frames_correct_class"],
                         "outcome": p["outcome"], "bin": p["bin"], "t_resolved": p["t_resolved"]})
        for f, _ in (self.det_file, self.part_file):
            f.flush()

        matched = [d for d in self.dets if d["in_view"]]
        errs = [d["err_m"] for d in matched]
        opp = sum(p["frames_in_view"] for p in self.done)
        hit = sum(p["frames_detected"] for p in self.done)
        right = sum(p["frames_correct_class"] for p in self.done)
        outcomes = [p["outcome"] for p in self.done]
        n = len(self.done)
        s = {
            "condition": name, "group": self.cond.get("group", ""),
            "img_noise": self.cond["img_noise"], "pos_noise": self.cond["pos_noise"],
            "light": self.cond["light"], "parts": n, "frames": self.frames,
            "frame_detection_rate": hit / opp if opp else float("nan"),
            "part_detection_rate": sum(p["frames_detected"] > 0 for p in self.done) / n if n else float("nan"),
            "class_accuracy": right / hit if hit else float("nan"),
            "err_mean_cm": mean(errs) * 100, "err_median_cm": pct(errs, 0.5) * 100,
            "err_p90_cm": pct(errs, 0.9) * 100,
            "false_pos_per_frame": sum(d["part_id"] == "" for d in self.dets) / self.frames if self.frames else float("nan"),
            "mean_conf": mean([d["conf"] for d in matched]),
            "sorted": outcomes.count("sorted"), "wrong_bin": outcomes.count("wrong_bin"),
            "missed": outcomes.count("missed"), "dropped": outcomes.count("dropped"),
            "stuck": outcomes.count("stuck"),
            "sort_accuracy": outcomes.count("sorted") / n if n else float("nan"),
        }
        if "strategy" in self.cond:
            span = self.t_last_spawn - self.t_first_spawn
            arrival = (n - 1) / span * 60 if n > 1 and span > 0 else float("nan")
            s.update(strategy=self.cond["strategy"], gap_mean=self.cond["gap_mean"],
                     arrival_per_min=arrival, throughput_per_min=s["sort_accuracy"] * arrival,
                     miss_rate=s["missed"] / n if n else float("nan"))
            print(f"[{self.kind}] DONE '{name}': arrivals {arrival:.1f}/min -> sorted {s['sorted']}/{n} "
                  f"({s['throughput_per_min']:.1f}/min), missed {s['missed']}, wrong bin {s['wrong_bin']}, "
                  f"dropped {s['dropped']}, stuck {s['stuck']}", flush=True)
        self.summaries.append(s)
        self.write_summary()
        print(f"[{self.kind}] DONE '{name}': detect {s['frame_detection_rate']:.0%} of frames, "
              f"{s['part_detection_rate']:.0%} of parts | class acc {s['class_accuracy']:.0%} | "
              f"err median {s['err_median_cm']:.1f} cm | FP/frame {s['false_pos_per_frame']:.2f} | "
              f"sorted {s['sorted']}/{n} (wrong bin {s['wrong_bin']}, missed {s['missed']}, "
              f"dropped {s['dropped']}, stuck {s['stuck']})", flush=True)

    def write_summary(self):
        path = os.path.join(self.run_dir, "summary.csv")
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(self.summaries[0]))
            w.writeheader()
            for s in self.summaries:
                w.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in s.items()})

    def run(self):
        print(f"[{self.kind}] {len(self.conditions)} conditions x {self.n_parts} parts, results -> {self.run_dir}",
              flush=True)
        i = 0
        self.start(i)
        while sup.step(dt) != -1:
            now = sup.getTime()
            if self.restart_arm:
                self.arm.restartController()
                self.restart_arm = False
            while self.receiver.getQueueLength() > 0:
                msg = json.loads(self.receiver.getString())
                self.receiver.nextPacket()
                self.handle(msg, now)
            self.check_outcomes(now)
            self.maybe_spawn(now)
            if self.finished(now):
                self.finish()
                i += 1
                if i == len(self.conditions):
                    break
                self.start(i)
        for f, _ in (self.det_file, self.part_file):
            f.close()
        print(f"[{self.kind}] all conditions done -> {self.run_dir}", flush=True)
        for node in self.lights:
            if node:
                node.getField("luminosity").setSFFloat(1.0)
        self.vision.getField("customData").setSFString("")
        if self.kind == "exp2":
            self.set_arm_args(self.arm_args_orig)
        sup.simulationSetMode(Supervisor.SIMULATION_MODE_PAUSE)


def exp2_conditions(cfg):
    for g in cfg["gap_means"]:
        if g <= cfg["min_gap"]:
            sys.exit(f"[exp2] gap_mean {g} must be larger than min_gap {cfg['min_gap']}")
    return [{"name": f"{s}_gap{g:g}", "group": s, "strategy": s, "gap_mean": g, "min_gap": cfg["min_gap"],
             "img_noise": 0.0, "pos_noise": 0.0, "light": 1.0}
            for g in cfg["gap_means"] for s in cfg["strategies"]]


# ----------------------------------------------------------------------------
# Object survey: which objects does the pretrained YOLO recognize top-down?
# ----------------------------------------------------------------------------
# (name, VRML to import, height of the node origin above the belt, label we hope for).
# The PROTOs must be declared IMPORTABLE EXTERNPROTO in the world file. Objects
# are moved kinematically (no physics needed), so collision shapes don't matter yet.
SURVEY_CANDIDATES = [
    ("soccer_ball", "SoccerBall { radius 0.08 }", 0.08, "sports ball"),
    ("soccer_ball_11cm", "SoccerBall { radius 0.055 }", 0.055, "sports ball"),
    ("keyboard", "Keyboard { }", 0.0, "keyboard"),
    ("cat_standing", "Cat { scale 0.4 }", 0.0, "cat"),
    ("dog_standing", "Dog { scale 0.4 }", 0.0, "dog"),
    ("rubber_duck", "RubberDuck { scale 1.5 }", 0.03, "bird"),
    ("glass", "Glass { }", 0.0, "cup"),
    ("flower_pot", "FlowerPot { }", 0.0, "potted plant"),
]
SURVEY_YAWS = (0.0, 1.0, 2.1)      # rad; each object passes under the camera at each yaw
SURVEY_SPEED = 0.2                 # m/s, faster than the belt to keep the survey short
SURVEY_X = (-1.5, -0.5)            # start / end of each pass


def run_survey():
    run_dir = os.path.join(RESULTS_DIR, time.strftime("survey_%Y%m%d-%H%M%S"))
    os.makedirs(run_dir, exist_ok=True)
    receiver = sup.getDevice("receiver")
    receiver.enable(dt)
    vision = sup.getFromDef("OVERHEAD_CAMERA").getField("customData")

    def set_vision(snap=""):
        vision.setSFString(json.dumps({"survey": True, "snap": snap, "frames_dir": run_dir}))

    # Current parts first (as a reference), then the candidates.
    yolo_name = {"bottle": "bottle", "clock": "clock", "ball": "sports ball"}
    cands = [(f"current_{CLASS_OF[d]}", v, z - 0.6, yolo_name[CLASS_OF[d]]) for d, v, z in templates]
    cands += SURVEY_CANDIDATES

    rows = []
    set_vision()
    print(f"[survey] {len(cands)} objects x {len(SURVEY_YAWS)} yaws -> {run_dir}", flush=True)
    for name, vrml, z_off, hoped in cands:
        tally, confs, frames = {}, {}, 0
        # One node per object, reused for every yaw. Field changes are queued
        # until the next step, and Webots crashes (SIGSEGV in
        # WbVector3FieldSetRequest) if a node is removed in the same step as a
        # pending field change, so always step once before removing.
        n0 = children.getCount()
        children.importMFNodeFromString(-1, vrml)
        if children.getCount() == n0:
            print(f"[survey] could not import {name} ({vrml}); is its PROTO declared?", flush=True)
            continue
        node = children.getMFNode(-1)
        rot = node.getField("rotation")
        tr = node.getField("translation")
        for k, yaw in enumerate(SURVEY_YAWS):
            if rot:
                rot.setSFRotation([0, 0, 1, yaw])
            x = SURVEY_X[0]
            tr.setSFVec3f([x, 0.0, 0.6 + z_off])
            snapped = False
            while x < SURVEY_X[1]:
                if sup.step(dt) == -1:
                    return
                x += SURVEY_SPEED * dt / 1000.0
                tr.setSFVec3f([x, 0.0, 0.6 + z_off])
                node.resetPhysics()
                if not snapped and x >= -1.0:
                    set_vision(f"{name}_yaw{k}")
                    snapped = True
                # Vision infers every few steps; each processed frame arrives as a
                # heartbeat followed by its detections. Keep the most confident
                # label within 20 cm of the object, per frame it was fully in view.
                got_frame, labels = False, []
                while receiver.getQueueLength() > 0:
                    msg = json.loads(receiver.getString())
                    receiver.nextPacket()
                    if "frame" in msg:
                        got_frame = True
                    elif "label" in msg and math.dist((msg["x"], msg["y"]), (x, 0.0)) < 0.2:
                        labels.append(msg)
                if got_frame and VIEW_X[0] <= x <= VIEW_X[1]:
                    frames += 1
                    if labels:
                        best = max(labels, key=lambda m: m["conf"])
                        tally[best["label"]] = tally.get(best["label"], 0) + 1
                        confs.setdefault(best["label"], []).append(best["conf"])
        sup.step(dt)          # flush pending field changes before removing (see above)
        node.remove()
        sup.step(dt)
        hits = tally.get(hoped, 0)
        ranked = sorted(tally.items(), key=lambda kv: -kv[1])
        row = {"object": name, "hoped_label": hoped, "frames": frames,
               "hoped_rate": round(hits / frames, 3) if frames else 0.0,
               "hoped_mean_conf": round(mean(confs.get(hoped, [])), 3) if confs.get(hoped) else "",
               "nothing_rate": round(1 - sum(tally.values()) / frames, 3) if frames else 1.0,
               "labels": "; ".join(f"{l} {c / frames:.0%} (conf {mean(confs[l]):.2f})" for l, c in ranked) if frames else ""}
        rows.append(row)
        print(f"[survey] {name:16s} '{hoped}' in {row['hoped_rate']:.0%} of {frames} frames | "
              f"nothing {row['nothing_rate']:.0%} | {row['labels']}", flush=True)

    with open(os.path.join(run_dir, "survey.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    vision.setSFString("")
    print(f"[survey] done -> {run_dir}", flush=True)
    sup.simulationSetMode(Supervisor.SIMULATION_MODE_PAUSE)


mode = sys.argv[1] if len(sys.argv) > 1 else ""
if mode in ("exp1", "exp2"):
    Experiment(sys.argv[2:], kind=mode).run()
elif mode == "survey":
    run_survey()
elif mode:
    sys.exit(f"[spawner] unknown controllerArgs '{mode}', use none, 'exp1', 'exp2' or 'survey'")
else:
    run_normal()
