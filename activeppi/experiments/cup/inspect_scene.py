"""Run a natural-language inspection in the local workcell with the GB10 vision agent."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import json
import os
import sys

import numpy as np
from PIL import Image

from activeppi.experiments.cup.cup_measurement import grounded_mask
from activeppi.experiments.cup.local_scan import aim_from_rgb
from activeppi.files import write_json
from activeppi.models.gb10 import GB10
from activeppi.models.grounding import encode_rgb, locate
from activeppi.paths import DEFAULT_WORKCELL, ROOT


def fields(properties):
    return {"type": "object", "properties": properties, "required": list(properties),
            "additionalProperties": False}


TEXT = {"type": "string"}
INVENTORY = fields({"items": {"type": "array", "maxItems": 10, "items": fields({
    "description": TEXT, "possible_interaction": TEXT, "visible_evidence": TEXT,
    "prior_instance": TEXT})}})
DECISION = fields({"action": {"type": "string", "enum": ["photograph", "propose_update", "finish"]},
                   "instance": TEXT, "x_cm": {"type": "integer"}, "y_cm": {"type": "integer"},
                   "height_cm": {"type": "integer"}, "reason": TEXT})


def capture(bench, directory):
    directory.mkdir()
    images, poses, sensors = bench.sample()
    for name, image in images.items():
        Image.fromarray(image).save(directory / f"{name}.png")
    write_json(directory / "sensors.json", {"sensors": sensors, "base_from_camera":
               {k: v.tolist() for k, v in poses.items()}})
    return images, poses


def observation(client, bench, images, poses, frame, camera, description, name):
    image = images[camera]
    detection = locate(client, encode_rgb(image), description)
    write_json(frame / f"{name}-{camera}.json", detection)
    if detection["status"] != "visible":
        return None
    mask = grounded_mask(image, detection["bbox_xywh"])
    if mask is None:
        return None
    Image.fromarray(mask * 255).save(frame / f"{name}-{camera}-mask.png")
    return {"frame": f"{frame.name}/{camera}.png", "mask": mask, "pose": poses[camera],
            "K": np.array(bench.camera_config[camera]["intrinsics_K"]), "detection": detection}


def run(bench, client, task, layout, prior, out, budget, benchmark, session):
    from activeppi.experiments.cup.asset_refinement import apply_scale, fit_size, layered_scene
    frames = out / "frame_00"
    images, poses = capture(bench, frames)
    write_json(out / "calibration.json", {"cameras": bench.camera_config, "table_z_m": bench.table_z})
    instances = {obj["name"]: obj for obj in layout["objects"]}
    prompt = ("User instruction: " + task + "\nInspect this overview RGB. Inventory visible objects a robot could "
              "manipulate or operate. Give a short visually distinctive description, a possible physical interaction "
              "and the visible evidence for each. Associate it with an initial asset name only when justified. "
              "Use an empty prior_instance for unregistered or ambiguous objects. Exclude the robot and fixed "
              "workbench infrastructure unless the user asks about them. Initial manifest (prior only): "
              + json.dumps(layout["objects"], ensure_ascii=False))
    inventory, _, _ = client.structured_vision(encode_rgb(images["camera3"]), prompt, "inventory",
                                               INVENTORY, max_tokens=900)
    write_json(out / "inventory.json", inventory)
    counts = [item["prior_instance"] for item in inventory["items"]]
    matched = {item["prior_instance"]: item["description"] for item in inventory["items"]
               if item["prior_instance"] in instances and counts.count(item["prior_instance"]) == 1}
    history, proposals, views, aims = [], [], {}, {}
    for name, desc in matched.items():
        # Only RGB-derived training evidence is shared between dialogue turns.
        views[name] = [dict(v, frame=os.path.relpath(v["frame"], out))
                       for v in session["training"].get(name, [])]
        v = observation(client, bench, images, poses, frames, "camera3", desc, name)
        if v:
            # Use one current fixed overview, keeping the earlier wrist photos.
            views[name] = [old for old in views[name] if not old["frame"].endswith("/camera3.png")] + [v]
        aims[name] = (aim_from_rgb(v["detection"], v["K"], v["pose"], bench.table_z) if v
                      else np.r_[instances[name]["position"][:2], bench.table_z + .04])
    status = "action_budget_reached"
    for step in range(1, budget + 1):
        # camera1 is reserved for evaluating a frozen candidate after planning.
        panels = np.concatenate([images["camera3"], images["camera2"]], axis=1)
        context = {"request": task, "earlier_turns": session["turns"][-4:], "inventory": inventory["items"], "project_instances": matched,
                   "usable_training_images": {k: [v["frame"] for v in vs] for k, vs in views.items()},
                   "pending_updates": proposals, "history": history, "calls_remaining": budget-step+1}
        prompt = ("You control a tabletop inspection. The image has two panels: fixed overview on the LEFT, "
                  "latest wrist RGB on the RIGHT. Follow the user's natural-language request. Decide what "
                  "evidence to acquire, for which instance, and when to finish. Photograph requests take the "
                  "camera to your chosen physical offset relative to the target in UR base coordinates, "
                  "looking at that target: x_cm from -14 to 14, y_cm from -12 to 12, height_cm from 37 to "
                  "48 above the table. Choose the geometry based on what is missing. Each accepted photo is "
                  "a fresh RGB observation. propose_update hands the observed silhouettes of the named instance "
                  "to a numerical fitter; it requires a new wrist photo and a second view with parallax. It can "
                  "refine radial and vertical size. An independent camera will check proposals after the session. "
                  "Use finish when the instruction is satisfied or remaining goals are infeasible. The number "
                  "and direction of views are up to you. For non-motion actions set numeric fields to zero. "
                  "Record a short evidence-based reason in the language of the user. At finish, answer the user. \n" + json.dumps(context, ensure_ascii=False))
        decision, _, elapsed = client.structured_vision(encode_rgb(panels), prompt, "inspection_action", DECISION)
        row = {"step": step, "input_images": [f"{frames.name}/camera3.png", f"{frames.name}/camera2.png"],
               "decision": decision, "model": client.model, "latency_s": round(elapsed, 2)}
        history.append(row)
        action, name = decision["action"], decision["instance"]
        if action == "finish":
            status = "agent_finished"
            row["outcome"] = "finished"
            write_json(out / "decisions.json", history)
            break
        if name not in matched or name in proposals:
            row["outcome"] = "Choose a uniquely associated, open project instance."
        elif action == "photograph":
            dx, dy, height = [decision[k] / 100 for k in ("x_cm", "y_cm", "height_cm")]
            try:
                row["motion"] = bench.move_camera(aims[name], dx, fore_aft_m=dy, height_m=height)
            except (ValueError, RuntimeError) as exc:
                row["outcome"] = str(exc)
            else:
                frames = out / f"frame_{step:02d}"
                images, poses = capture(bench, frames)
                v = observation(client, bench, images, poses, frames, "camera2", matched[name], name)
                if v is None:
                    row["outcome"] = "Captured RGB; no uniquely visible, complete target silhouette."
                elif any(np.linalg.norm(v["pose"][:3, 3] - old["pose"][:3, 3]) < .025 for old in views[name]):
                    row["outcome"] = "Photo stored; viewpoint duplicates an existing observation."
                else:
                    views[name].append(v)
                    row["outcome"] = "New complete target silhouette acquired: " + v["frame"]
        elif action == "propose_update":
            train = views[name]
            parallax = any(np.linalg.norm(a["pose"][:3, 3] - b["pose"][:3, 3]) >= .05
                           for a in train for b in train)
            if parallax and any(v["frame"].endswith("/camera2.png") for v in train):
                proposals.append(name)
                row["outcome"] = "Size update queued for fitting and independent validation."
            else:
                row["outcome"] = "More RGB evidence needed from a different wrist viewpoint."
        else:
            row["outcome"] = "Unknown action"
        write_json(out / "decisions.json", history)

    # Camera1 has never entered the agent context or fit. Score one candidate per input prior.
    priors = [(prior, "inspection")]
    if benchmark:
        rough = out / "benchmark_rough.usda"
        stage = layered_scene(rough, prior)
        for name in matched:
            apply_scale(stage, name, [.80, .80, 1.20], "benchmark")
        stage.GetRootLayer().Save()
        priors.append((rough, "benchmark"))
    holdouts = {name: observation(client, bench, images, poses, frames, "camera1", matched[name], name)
                for name in proposals}
    reports = {}
    for source, label in priors:
        results = []
        output = out / (label + "_refined.usda")
        stage = None
        for name in proposals:
            if holdouts[name] is None:
                results.append({"asset": name, "accepted": False, "reason": "Incomplete holdout silhouette"})
                continue
            try:
                fit = fit_size(source, name, views[name], holdouts[name])
            except ValueError as exc:
                fit = {"asset": name, "accepted": False, "reason": str(exc)}
            if fit["accepted"]:
                if stage is None:
                    stage = layered_scene(output, source)
                apply_scale(stage, name, fit["scale_multiplier_xyz"], "inspectionFit")
                stage.GetRootLayer().Save()
            results.append(fit)
        reports[label] = {"prior": source.name, "refined_scene": output.name if stage else None,
                          "candidates": results}
    for name, evidence in views.items():
        session["training"][name] = [dict(v, frame=str((out / v["frame"]).resolve())) for v in evidence]
    return {"request": task, "controller": client.model, "status": status, "inventory": inventory["items"],
            "decisions": len(history), "unmatched": [i for i in inventory["items"] if i["prior_instance"] not in matched],
            "reports": reports}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("request", nargs="?", help="natural-language instruction for the scene agent")
    ap.add_argument("--chat", action="store_true", help="keep this live scene and evidence for follow-up instructions")
    ap.add_argument("--scene", type=Path, default=ROOT / "config/local_scene.json")
    ap.add_argument("--asset-prior", type=Path, help="project USD with matching foreground instance paths")
    ap.add_argument("--benchmark", action="store_true", help="also evaluate an explicitly distorted project copy")
    ap.add_argument("--output", type=Path)
    ap.add_argument("--max-actions", type=int, default=8)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--workcell", type=Path, default=DEFAULT_WORKCELL)
    args = ap.parse_args()
    task = args.request or (input("任务 > ").strip() if args.chat else "")
    layout = json.loads(args.scene.read_text())
    if not task.strip() or args.max_actions < 1:
        ap.error("Provide a task and a positive action budget")
    if layout["frame"] != "UR base" or layout["units"] != "m" or len(layout["objects"]) != 1:
        ap.error("This overhead motion adapter is validated for one isolated tabletop instance in metres/UR base.")
    if args.asset_prior and not args.asset_prior.is_file():
        ap.error("Project asset prior does not exist")
    client = GB10(ROOT / "config/gb10.toml")
    if client.model not in client.status()["models"]:
        raise RuntimeError("Qwen4 is unavailable")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out = (args.output or ROOT / "runs" / ("inspection-" + stamp)).resolve()
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "request.json", {"request": task, "model": client.model, "initial_layout": layout})
    sys.path.insert(0, str(args.workcell.resolve()))
    from isaacsim import SimulationApp
    app = SimulationApp({"headless": True, "active_gpu": args.gpu, "physics_gpu": args.gpu,
                         "multi_gpu": False, "renderer": "RaytracedLighting",
                         "extra_args": ["--/app/asyncRendering=false"]})
    code = 1
    try:
        from ur5e_workcell import compose_scene
        from activeppi.robot.local_workcell import CupBench
        from activeppi.experiments.cup.asset_refinement import layered_scene
        prior = out / "initial_scene.usda"
        if args.asset_prior:
            layered_scene(prior, args.asset_prior.resolve())
        else:
            compose_scene(prior, layout["objects"])
        bench = CupBench(layout["objects"])
        try:
            session = {"turns": [], "training": {}}
            turn = out
            while True:
                result = run(bench, client, task, layout, prior, turn, args.max_actions, args.benchmark, session)
                write_json(turn / "result.json", result)
                verdict = result["reports"]["inspection"]
                dialogue = json.loads((turn / "decisions.json").read_text())
                print(dialogue[-1]["decision"]["reason"], flush=True)
                print(f"实测结果 {turn / 'result.json'}", flush=True)
                for candidate in verdict["candidates"]:
                    print(candidate["asset"], "已更新" if candidate["accepted"] else "保留输入版本",
                          candidate.get("held_out_iou", candidate.get("reason")), flush=True)
                code = 0 if result["status"] == "agent_finished" else 2
                if not args.chat:
                    break
                session["turns"].append({"task": task, "inventory": list(result["inventory"]),
                                         "outcome": verdict, "directory": str(turn)})
                try:
                    task = input("下一条指令（回车结束）> ").strip()
                except EOFError:
                    break
                if not task:
                    break
                previous = turn / verdict["refined_scene"] if verdict["refined_scene"] else prior
                turn = out / f"turn_{len(session['turns']) + 1:02d}"
                turn.mkdir()
                prior = turn / "initial_scene.usda"
                layered_scene(prior, previous)
                write_json(turn / "request.json", {"request": task, "model": client.model,
                                                   "previous_project_scene": str(previous)})
        finally:
            bench.close()
    except Exception as exc:
        import traceback
        traceback.print_exc()
        write_json(out / "error.json", {"error": str(exc)})
    finally:
        app.close(exit_code=code)
    return code


if __name__ == "__main__":
    sys.exit(main())
