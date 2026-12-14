"""Inspect a described tabletop target using RGB observations from the local UR5e bench."""
import argparse
import json
from pathlib import Path
import sys
from datetime import datetime, timezone

import cv2
import numpy as np
from PIL import Image

from activeppi.experiments.cup.cup_measurement import cup_contour, grounded_mask, size_from_masks
from activeppi.files import write_json
from activeppi.models.gb10 import GB10
from activeppi.models.grounding import encode_rgb, locate
from activeppi.paths import ROOT, DEFAULT_WORKCELL


def blue_cup(image):
    """Return a color silhouette candidate from RGB, rejecting clipped or tiny blobs."""
    contour = cup_contour(image)
    if contour is None:
        return None
    x, y, w, h = cv2.boundingRect(contour)
    return {"bbox_xywh": [x, y, w, h], "area_px": round(cv2.contourArea(contour)),
            "center_uv": [x + (w - 1) / 2, y + (h - 1) / 2]}


def aim_from_rgb(candidate, K, pose, table_z):
    x, y, w, h = candidate["bbox_xywh"]
    ray = pose[:3, :3] @ np.linalg.solve(K, [x + w/2, y + h - 1, 1.])
    if ray[2] >= -1e-3:
        raise ValueError("No forward intersection with calibrated table")
    t = (table_z - pose[2, 3]) / ray[2]
    if t <= 0:
        raise ValueError("Table plane behind the camera")
    base = pose[:3, 3] + t * ray
    return base + [0., 0., .04]  # framing offset above the observed cup base


def observe_target(images, frame, client, target_text):
    observations, masks = {}, {}
    for name, image in images.items():
        file = frame / f"{name}.png"
        Image.fromarray(image).save(file)
        if client is None:
            candidate = blue_cup(image)
            observations[name] = candidate
            if candidate:
                mask = np.zeros(image.shape[:2], np.uint8)
                masks[name] = cv2.drawContours(mask, [cup_contour(image)], -1, 1, cv2.FILLED)
        else:
            candidate = locate(client, file.read_bytes(), target_text)
            observations[name] = candidate
            if candidate["status"] == "visible":
                mask = grounded_mask(image, candidate["bbox_xywh"])
                if mask is not None:
                    masks[name] = mask
        if name in masks:
            Image.fromarray(masks[name] * 255).save(frame / f"{name}_mask.png")
    return observations, masks


def scan(bench, prior_xy, out, *, client=None, target_text="blue cup"):
    offsets = {"view_left": -.080, "view_right": .080}
    attempted, accepted = [], {}
    current_action = None
    wrist_views = []
    measurement = None
    write_json(out / "calibration.json", {"cameras": bench.camera_config, "table_top_z_m": bench.table_z})
    for i in range(len(offsets) + 1):
        images, poses, sensors = bench.sample()
        frame = out / f"frame_{i:02d}"
        frame.mkdir()
        observations, masks = observe_target(images, frame, client, target_text)
        def mask_view(name):
            return masks[name], poses[name], bench.camera_config[name]["intrinsics_K"]
        if current_action and "camera2" in masks:
            wrist_views.append(mask_view("camera2"))
            accepted[current_action] = {"frame": frame.name, "cam_xyz_m": poses["camera2"][:3, 3].tolist()}
        aim = np.r_[prior_xy, bench.table_z + .04]
        source = "initial_layout"
        fixed_cameras = [name for name in ("camera3", "camera1") if name in masks]
        if fixed_cameras:
            name = fixed_cameras[0]
            aim = aim_from_rgb(observations[name], bench.camera_config[name]["intrinsics_K"], poses[name], bench.table_z)
            source = name + "_rgb_and_calibrated_table"
        baseline = 0.
        if len(accepted) == 2:
            baseline = float(np.linalg.norm(np.subtract(accepted["view_left"]["cam_xyz_m"],
                                                        accepted["view_right"]["cam_xyz_m"])))
        options = {a: "Acquire a new wrist RGB view from the " + a.split("_")[1] for a in offsets if a not in attempted}
        if baseline >= .10:
            options["finish"] = "Finish the two-view capture; both wrist masks and the baseline are confirmed."
        decision_source = "local_rule"
        inference = None
        if client is None:
            action = min(options, key=lambda a: abs(aim[0] + offsets.get(a, 0.) - poses["camera2"][0, 3])) if options else "stop_unresolved"
            decision = {"action": action, "evidence_needed": "Two distinct wrist views of the isolated blue cup."}
        else:
            options["stop_unresolved"] = "End without claiming success if remaining actions cannot resolve the target."
            scene = {"target": target_text, "task": "Acquire two distinct wrist views of this target.",
                     "initial_xy_prior_m": list(prior_xy), "current_rgb_grounding": observations,
                     "cameras_with_masks": list(masks), "attempted": attempted, "confirmed_views": list(accepted),
                     "measured_baseline_m": baseline}
            if len(options) == 1:
                decision_source = "budget_exhausted"
                decision = {"action": "stop_unresolved", "evidence_needed": "View budget exhausted."}
            else:
                response = client.choose_action(encode_rgb(images["camera2"]), scene, options)
                decision = response["decision"]
                inference = {k: v for k, v in response.items() if k != "decision"}
                decision_source = "model"
            action = decision["action"]
        record = {"sensors": sensors, "base_from_camera": {k: v.tolist() for k, v in poses.items()},
                  "rgb_candidates": observations, "aim_m": aim.tolist(), "aim_source": source,
                  "decision": decision, "decision_source": decision_source,
                  "available_actions": list(options), "inference": inference}
        write_json(frame / "observation.json", record)
        if action == "finish":
            status = "complete"
            if fixed_cameras:
                try:
                    measurement = size_from_masks(wrist_views + [mask_view(k) for k in fixed_cameras],
                                                  aim[:2], bench.table_z)
                    measurement["frames"] = [v["frame"] + "/camera2.png" for v in accepted.values()]
                    measurement["frames"] += [f"{frame.name}/{k}.png" for k in fixed_cameras]
                except ValueError as exc:
                    measurement = {"status": "unavailable", "reason": str(exc)}
            else:
                measurement = {"status": "unavailable", "reason": "No complete fixed-camera silhouette"}
            break
        if action == "stop_unresolved":
            status = "insufficient_evidence"
            break
        attempted.append(action)
        try:
            record["execution"] = bench.move_camera(aim, offsets[action])
            write_json(frame / "observation.json", record)
        except (RuntimeError, ValueError) as error:
            record["execution_error"] = str(error)
            write_json(frame / "observation.json", record)
            status = "motion_failed"
            break
        current_action = action
    result = {"status": status, "target": target_text, "accepted_views": accepted, "frames": i + 1,
              "controller": client.model if client else "blue_smoke", "visual_measurement": measurement}
    write_json(out / "result.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--workcell", type=Path, default=DEFAULT_WORKCELL)
    parser.add_argument("--scene", type=Path, default=ROOT / "config/local_scene.json")
    parser.add_argument("--output", type=Path, default=None, help="new directory for this run")
    parser.add_argument("--mode", choices=["qwen", "blue-smoke"], default="qwen")
    parser.add_argument("--target", help="visual target description, e.g. 'the drinking cup'")
    args = parser.parse_args()
    if args.mode == "blue-smoke" and args.target:
        parser.error("--target is supported in qwen mode")
    prior = json.loads(args.scene.read_text())
    if prior["frame"] != "UR base" or prior["units"] != "m":
        parser.error("The initial placement must be expressed in metres in the UR base frame")
    if len(prior["objects"]) != 1:
        parser.error("Current motion primitive is validated for one isolated tabletop object; use offline images for clutter.")
    obj = prior["objects"][0]
    if args.mode == "blue-smoke" and obj["asset"] != "cup":
        parser.error("blue-smoke requires the isolated blue cup fixture")
    target = (args.target or obj["name"]).strip() if args.mode == "qwen" else "blue cup"
    if not target:
        parser.error("Target description cannot be empty")
    client = GB10(ROOT / "config/gb10.toml") if args.mode == "qwen" else None
    if client and client.model not in client.status()["models"]:
        raise RuntimeError("Configured GB10 model is not ready")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out = (args.output or ROOT / "runs" / stamp).resolve()
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "initial_layout.json", prior)
    sys.path.insert(0, str(args.workcell.resolve()))
    from isaacsim import SimulationApp
    app = SimulationApp({"headless": True, "active_gpu": args.gpu, "physics_gpu": args.gpu,
                         "multi_gpu": False, "renderer": "RaytracedLighting",
                         "extra_args": ["--/app/asyncRendering=false"]})
    code = 1
    try:
        from ur5e_workcell import compose_scene
        from activeppi.robot.local_workcell import CupBench
        # Public starting assets/layout; physics operates on its own scene instance.
        compose_scene(out / "initial_scene.usda", prior["objects"])
        bench = CupBench(prior["objects"])
        try:
            result = scan(bench, obj["position"][:2], out, client=client, target_text=target)
            print(f"{out}: {result['status']}", flush=True)
            code = 0 if result["status"] == "complete" else 2
        finally:
            bench.close()
    except Exception as exc:
        import traceback
        traceback.print_exc()
        write_json(out / "result.json", {"status": "error", "error": str(exc)})
    finally:
        app.close(exit_code=code)
    return code


if __name__ == "__main__":
    sys.exit(main())
