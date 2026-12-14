"""Run a GB10-directed wrist/grasp/base photography session in the UR5e case 01 fixture."""
import argparse
from contextlib import ExitStack
import json
import math
from pathlib import Path
import sys

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw

from activeppi.files import write_json
from activeppi.models.gb10 import GB10
from activeppi.models.grounding import encode_rgb
from activeppi.paths import ROOT

SIM = ROOT.parent / "sim_check"
BATCH = SIM / "inspection/ur5e_pi05_v2_execute8_fixed_light_matched50_20261210"
REFERENCE = SIM / "inspection/ur5e_pi05_case01_active_capture_20261210"
REQUEST = "那你先在第一个场景里实际跑一遍，用腕部相机从几个角度补拍，再把杯子抓起来转几个角度，用固定相机拍杯底，把拍到的图给我看。然后你这个补拍的过程也渲染成视频给我看。"
CAMERAS = ("camera3", "camera2", "camera1")
CAMERA_LABELS = ("Fixed wall", "Wrist", "Fixed front")


def schema(properties):
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


def setup_case(layout):
    from data_generation.cup_appearance import apply_asset, load_catalog
    from data_generation.paths import ASSETS
    from data_generation.support_collisions import add_support_collisions
    from pxr import Gf, Usd, UsdShade
    from vla_eval.workcell import configure_ccd

    def setup(env):
        configure_ccd(env)
        add_support_collisions(env.stage)
        for name, material in json.loads((ASSETS / "material_fit.json").read_text()).items():
            root = env.stage.GetPrimAtPath("/World/Workcell/Foreground/" + name)
            for prim in Usd.PrimRange(root):
                if prim.IsA(UsdShade.Shader) and prim.GetName() == "diffuseColorTexture":
                    UsdShade.Shader(prim).GetInput("scale").Set(Gf.Vec4f(*material["scale_rgb"], 1.))
        apply_asset(env.stage, next(a for a in load_catalog() if a["id"] == layout["cup_color"]))
        initial = layout["initial_request"]
        env.reset(q_rad=initial["q_rad"], gripper_command=initial["gripper_command"],
                  object_poses=initial["objects"], randomize_objects=False)
        env.step(physics_steps=layout["settle_physics_steps"], return_observation=False)
    return setup


def panel(images, title, size=(384, 288)):
    w, h = size
    canvas = Image.new("RGB", (w * 3, h + 56), "#18202b")
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 7), title, fill="white")
    for i, (key, label) in enumerate(zip(CAMERAS, CAMERA_LABELS)):
        canvas.paste(Image.fromarray(images[key]).resize(size, Image.Resampling.LANCZOS), (i * w, 26))
        draw.text((i * w + 10, h + 33), label, fill="white")
    return np.asarray(canvas)


class Session:
    def __init__(self, bench, layout, out, writer, trace):
        from motion import Kinematics, CAM_FROM_WRIST, GRASP_SOURCE
        self.bench, self.out, self.writer, self.trace = bench, out, writer, trace
        self.kin, self.mount = Kinematics(), CAM_FROM_WRIST
        initial = layout["initial_request"]
        self.initial_base = np.array(initial["objects"]["cup"]["position"])
        self.grip = float(initial["gripper_command"])
        # Only recorded robot commands are used. Never read object states from the demonstration.
        self.commands = []
        for line in GRASP_SOURCE.read_text().splitlines()[76:119]:
            r = json.loads(line)
            self.commands.append((r["tick"], r["reference_start"], r["applied_references"]))
        self.steps = 0
        self.frame_count = 0
        self.anchor = None
        self.held_q = None
        self.return_route = None
        self.photos = []
        self.phase = "Initial overview"
        self.fk0 = self.kin.fk(bench._encoders()) @ self.mount
        self.capture()

    def capture(self):
        self.images, self.poses, self.sensors = self.bench.sample(samples=3 if self.frame_count else 12)
        video = panel(self.images, f"Case 01   |   {self.steps * self.bench._env.dt:5.1f} s   |   {self.phase}")
        self.writer.append_data(video)
        self.trace.write(json.dumps({"frame": self.frame_count, "phase": self.phase, **self.sensors}) + "\n")
        self.frame_count += 1

    def drive(self, q, grip, count=5):
        self.bench._advance(q, count, gripper=grip)
        self.grip = grip
        self.steps += count
        if self.steps % 50 == 0:
            self.capture()

    def hold(self, q, frames):
        for _ in range(frames * 10):
            self.drive(q, self.grip)

    def follow(self, route, speed=.44):
        travel = np.r_[0, np.cumsum(np.max(np.abs(np.diff(route, axis=0)), axis=1))]
        if travel[-1] < 1e-5:
            return
        n = 10 * max(8, math.ceil(15 * travel[-1] / speed))
        for u in np.arange(1, n + 1) / n:
            target = travel[-1] * u * u * (3 - 2 * u)
            self.drive(np.array([np.interp(target, travel, values) for values in route.T]), self.grip)
        self.hold(route[-1], 4)

    def move_to(self, goal, speed=.44):
        route = self.kin.path(self.bench._encoders(), goal)
        self.follow(route, speed)
        return route

    def photo(self, kind, camera, params):
        file = f"photos/{len(self.photos)+1:02d}_{kind}_{camera}.png"
        Image.fromarray(self.images[camera]).save(self.out / file)
        item = {"kind": kind, "camera": camera, "path": file, "requested": params,
                "frame": self.frame_count - 1, "time_s": self.steps * .002,
                "encoder_base_from_camera": self.poses[camera].tolist(), "arm_q_rad": self.sensors["arm_q_rad"]}
        self.photos.append(item)
        write_json(self.out / "photos.json", self.photos)
        return item

    def wrist(self, x, y, z):
        from motion import look_at
        if not (-15 <= x <= 17 and -11 <= y <= -3 and 23 <= z <= 34):
            raise ValueError("Wrist offset outside requested bounds.")
        offset = np.array([x, y, z])
        if any(np.linalg.norm(offset - np.array(p["requested"])) < 6 for p in self.photos if p["kind"] == "wrist"):
            raise ValueError("Choose a wrist offset at least 6 cm from the previous shots.")
        aim = self.initial_base + [0, 0, .052]
        self.phase = "Wrist camera | acquiring view"
        goal = look_at(aim + offset / 100, aim, self.fk0[:3, 0]) @ np.linalg.inv(self.mount)
        self.move_to(goal)
        return self.photo("wrist", "camera2", [x, y, z])

    def grasp(self):
        first = self.commands[0][1]
        self.phase = "Approach | open gripper"
        approach = self.kin.fk(np.array(first[:6]))
        approach[2, 3] += .09
        self.move_to(approach)
        self.move_to(self.kin.fk(np.array(first[:6])), .34)
        for tick, _, refs in self.commands:
            self.phase = "Close gripper" if tick < 93 else "Lift cup by pad contact"
            for ref in refs:
                self.drive(ref[:6], ref[6] * 255)
            if tick == 92:
                # Grasp transform estimate from the public starting placement and actual encoders.
                cup = np.eye(4)
                cup[:3, 3] = self.initial_base
                self.anchor = np.linalg.solve(self.kin.fk(self.bench._encoders()), cup)
        self.held_q = np.array(self.commands[-1][2][-1][:6])
        self.hold(self.held_q, 8)

    def upright(self):
        if self.return_route is not None:
            self.phase = "Reorient | return to lifted pose"
            self.follow(self.return_route[::-1], .42)
            self.return_route = None

    def bottom(self, camera, tilt, yaw):
        from motion import cup_goal
        if camera == "camera1" and -92 <= tilt <= -52 and -18 <= yaw <= 2:
            f = np.clip((-tilt - 58) / 29, 0., 1.)
            position = (1-f)*np.array([.015, .455, -.050]) + f*np.array([-.025, .425, -.012])
        elif camera == "camera3" and 118 <= tilt <= 132 and 4 <= yaw <= 15:
            position = [.12, .670, .214]
        else:
            raise ValueError("Presentation angle outside this fixed camera's reachable envelope.")
        if any(p["kind"] == "bottom" and p["camera"] == camera and abs(p["requested"][0]-tilt) < 12
               for p in self.photos):
            raise ValueError("Choose a different camera or change the tilt by at least 12 degrees.")
        self.upright()
        self.phase = "Rotate held cup | " + ("front" if camera == "camera1" else "wall") + f" view  {tilt} deg"
        goal = cup_goal(position, tilt, yaw) @ np.linalg.inv(self.anchor)
        self.return_route = self.move_to(goal, .43)
        self.hold(self.return_route[-1], 5)
        return self.photo("bottom", camera, [tilt, yaw])


def execute(out, task, session, client):
    integer = {"type":"integer"}
    plan_schema = schema({"action":{"type":"string","enum":["wrist_photo","grasp_lift","bottom_photo","finish"]},
                          "x_cm":integer,"y_cm":integer,"z_cm":integer,
                          "camera":{"type":"string","enum":["camera1","camera2","camera3"]},
                          "tilt_deg":integer,"yaw_deg":integer,"reason":{"type":"string"}})
    judge_schema = schema({"visible":{"type":"boolean"},"evidence":{"type":"string"}})
    history = []
    held = False
    for step in range(1, 14):
        available = ["finish"]
        if session.held_q is None:
            available.append("wrist_photo")
            if sum(p["kind"] == "wrist" and p.get("checked", False) for p in session.photos) >= 2:
                available.append("grasp_lift")
        elif held:
            available.append("bottom_photo")
        plan_schema["properties"]["action"]["enum"] = available
        compact = [{"decision":h["decision"],"outcome":h.get("outcome"),"check":h.get("visual_check")} for h in history]
        prompt = ("用户的原话：" + task + "\n你是本机 UR5e 仿真工位的动作决策者。图从左到右是固定墙相机、腕部相机、固定前相机。"
                  "选择一步，再根据回传照片继续。wrist_photo 围绕初始杯位自选相机偏移（厘米）：x [-15,17]，"
                  "y [-11,-3]，z [23,34]。x 的正负给出相反侧，靠近零且较高可拍杯口。"
                  "grasp_lift 调用场景01已示教的夹紧和提起技能。抓起以后，bottom_photo 转动夹持中的杯子，使用固定相机。"
                  "前相机 camera1 接受 tilt_deg [-92,-52]、yaw_deg [-18,2]，接近 -87 正对杯底，"
                  "接近 -58 可拍斜角。墙相机 camera3 接受 tilt_deg [118,132]、yaw_deg [4,15]。"
                  "这些是执行器的可达范围。根据用户要求选择照片数量、角度和顺序，优先互补且清楚的照片；"
                  "相机名称和未用的参数按 schema 填写，未用数字填0。完成或无法继续时 finish。"
                  "一直在录像，照片在相应动作结束时拍摄。理由请简短。\n"
                  + json.dumps({"available_now":available,"held_visually_confirmed":held,"history":compact},ensure_ascii=False))
        canvas = panel(session.images, "Live camera observations")
        input_file = out / "decisions" / f"{step:02d}_input.jpg"
        Image.fromarray(canvas).save(input_file, quality=93)
        decision, _, latency = client.structured_vision(input_file.read_bytes(),prompt,"next_robot_action",plan_schema)
        row = {"step":step,"decision":decision,"model":client.model,"latency_s":round(latency,2),
               "input":str(input_file.relative_to(out))}
        history.append(row)
        action = decision["action"]
        print("QWEN", step, decision, flush=True)
        try:
            if action == "finish":
                row["outcome"] = "Agent finished."
                break
            if action == "wrist_photo" and session.held_q is None:
                shot = session.wrist(*(decision[k] for k in ("x_cm","y_cm","z_cm")))
                evidence = (out/shot["path"]).read_bytes()
                question = "Is the scene's drinking cup clearly visible in this wrist image? Describe the visible geometry, color and viewpoint. Lighting can vary; judge framing and visibility."
            elif action == "grasp_lift" and session.held_q is None and sum(p["kind"]=="wrist" and p.get("checked",False) for p in session.photos) >= 2:
                session.grasp()
                shot = None
                evidence = encode_rgb(panel(session.images,"After commanded grasp and lift"))
                question = "Do the camera views show the yellow cup being held by the robot and raised clear of the tabletop? Require visible support for that judgement."
            elif action == "bottom_photo" and held:
                shot = session.bottom(decision["camera"],decision["tilt_deg"],decision["yaw_deg"])
                evidence = (out/shot["path"]).read_bytes()
                question = "Is the EXTERIOR bottom/base of the held yellow cup identifiable in this fixed-camera photo? Distinguish a closed base or foot ring from looking into the open rim. Describe what you see."
            else:
                raise ValueError("Action unavailable in current sensor-confirmed task state.")
            verdict, _, _ = client.structured_vision(evidence,question,"photo_check",judge_schema)
            row["visual_check"] = verdict
            if shot:
                shot["checked"] = verdict["visible"]
                shot["visual_check"] = verdict
                row["outcome"] = "Photo saved: " + shot["path"]
                write_json(out/"photos.json", session.photos)
            else:
                held = verdict["visible"]
                row["outcome"] = "Grasp and lift executed."
        except ValueError as exc:
            row["outcome"] = str(exc)
        finally:
            write_json(out/"decisions.json",history)
    session.upright()
    if session.held_q is not None:
        session.phase = "End | hold upright"
        session.hold(session.held_q, 7)
    counts = {kind:sum(p["kind"] == kind and p.get("checked",False) for p in session.photos) for kind in ("wrist","bottom")}
    return {"task":task,"model":client.model,"visually_confirmed_grasp":held,"checked_photos":counts,
            "complete":held and min(counts.values())>=2,"frame_count":session.frame_count,"fps":10,
            "duration_s":session.frame_count/10,"video":"capture.mp4","last_action":history[-1]["decision"]["action"]}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request",default=REQUEST)
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--gpu",type=int,default=0)
    args=parser.parse_args()
    out=args.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    (out/"photos").mkdir()
    (out/"decisions").mkdir()
    layout=json.loads((BATCH/"inputs/case_01.json").read_text())
    write_json(out/"request.json",{"task":args.request,"case":"case_01","initial_request":layout["initial_request"]})
    sys.path[:0]=[str(BATCH/"workcell"),str(REFERENCE)]
    from isaacsim import SimulationApp
    app=SimulationApp({"headless":True,"active_gpu":args.gpu,"physics_gpu":args.gpu,"multi_gpu":False,
                       "renderer":"RaytracedLighting","extra_args":["--/app/asyncRendering=false"]})
    code=1
    try:
        from activeppi.robot.local_workcell import CupBench
        objects=[{"name":name,"asset":name,**pose} for name,pose in layout["initial_request"]["objects"].items()]
        with ExitStack() as stack:
            bench=CupBench(objects,setup=setup_case(layout))
            stack.callback(bench.close)
            writer=stack.enter_context(imageio.get_writer(out/"capture.mp4",fps=10,codec="libx264",quality=8,
                       macro_block_size=1,ffmpeg_params=["-threads","3","-pix_fmt","yuv420p","-movflags","+faststart"]))
            trace=stack.enter_context((out/"sensor_trace.jsonl").open("w",buffering=1))
            session=Session(bench,layout,out,writer,trace)
            result=execute(out,args.request,session,GB10(ROOT/"config/gb10.toml"))
        write_json(out/"result.json",result)
        print(result,flush=True)
        code=0 if result["complete"] else 2
    except Exception as exc:
        import traceback
        traceback.print_exc()
        write_json(out/"error.json",{"error":str(exc)})
    finally:
        app.close(exit_code=code)
    return code


if __name__=="__main__":
    sys.exit(main())
