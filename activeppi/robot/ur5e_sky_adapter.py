"""Sensor and motion adapter for the sim_check UR5e. All lengths are metres."""
import numpy as np

from activeppi.files import load
from activeppi.lighting.lighting_render import invoke_renderer
from activeppi.paths import DEFAULT_WORKCELL
from activeppi.robot.wrist_self_mask import WristSelfMask


class SimCheckUR5e:
    name = 'sim_check-ur5e'
    sensor_fixture = None
    camera = 'camera2'
    roi = (12, 12, 627, 284)
    # Optical-centre search envelope in this workcell's level base frame.
    # Every motion is still subject to the controller's IK and path checks.
    center_bounds = ((-.10, .38, .33), (.10, .62, .57))
    origin_tolerance_m = .015

    def __init__(self):
        cfg = load(DEFAULT_WORKCELL/'ur5e_workcell/configs/cameras.json')
        self.K = np.array(cfg[self.camera]['intrinsics_K'])
        self.projector = WristSelfMask(self.K)

    def capture(self, run, batch, commands):
        if not commands:
            return
        views = {key: {**command, 'from_current': True} for key, command in commands.items()}
        # Keep one controller session for the whole pass so the next view starts
        # from the previous encoder reading, including across the old chunk boundaries.
        invoke_renderer(run, run/'wrist-survey'/batch, views, allow_unreachable=True,
                        sensor_fixture=self.sensor_fixture, timeout_s=max(600,15*len(views)))

    def occlusion(self, folder, sensors, transform):
        return self.projector.mask(sensors['arm_q_rad'], transform)


class KitchenUR5e(SimCheckUR5e):
    name = 'sim_check-ur5e-mobile-aloha'
    sensor_fixture = 'mobile-aloha'
