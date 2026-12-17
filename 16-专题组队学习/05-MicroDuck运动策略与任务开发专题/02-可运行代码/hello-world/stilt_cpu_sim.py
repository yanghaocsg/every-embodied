"""CPU MuJoCo + ONNX Runtime closed-loop simulator for MicroDuck 25 cm stilt walking."""

from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path

import mujoco
import numpy as np
import onnxruntime as ort


CONTROL_DECIMATION = 4
TORQUE_LIMIT_NM = 0.6405236195572268
DEFAULT_STILT_MASS_BASE_KG = 0.012
DEFAULT_STILT_MASS_PER_CM_KG = 0.001


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stilt_profile_dimensions(blend: float) -> dict[str, float]:
    def lerp(start: float, end: float) -> float:
        return start + blend * (end - start)

    return {
        "tip_width_mm": lerp(22.0, 12.0),
        "tip_length_mm": lerp(32.0, 12.0),
        "tip_radius_mm": lerp(3.5, 6.0),
        "root_width_mm": lerp(23.0, 22.0),
        "root_length_mm": lerp(41.0, 22.0),
        "root_radius_mm": lerp(4.5, 11.0),
    }


def _rounded_rectangle_ring(
    width: float, length: float, radius: float, samples_per_corner: int = 8
) -> list[tuple[float, float]]:
    radius = min(radius, width / 2.0, length / 2.0)
    corners = (
        (width / 2.0 - radius, length / 2.0 - radius, 0.0),
        (-width / 2.0 + radius, length / 2.0 - radius, math.pi / 2.0),
        (-width / 2.0 + radius, -length / 2.0 + radius, math.pi),
        (width / 2.0 - radius, -length / 2.0 + radius, 3.0 * math.pi / 2.0),
    )
    ring: list[tuple[float, float]] = []
    for cx, cy, start_angle in corners:
        for sample in range(samples_per_corner):
            angle = start_angle + (math.pi / 2.0) * sample / samples_per_corner
            ring.append((cx + radius * math.cos(angle), cy + radius * math.sin(angle)))
    return ring


def stilt_mesh_data(height_cm: float, blend: float) -> tuple[list[float], list[int]]:
    dims = stilt_profile_dimensions(blend)
    mm = 0.001
    bottom_ring = _rounded_rectangle_ring(
        dims["tip_width_mm"] * mm, dims["tip_length_mm"] * mm, dims["tip_radius_mm"] * mm
    )
    top_ring = _rounded_rectangle_ring(
        dims["root_width_mm"] * mm, dims["root_length_mm"] * mm, dims["root_radius_mm"] * mm
    )
    count = len(bottom_ring)
    height = height_cm * 0.01
    vertices = [(x, y, -height) for x, y in bottom_ring] + [(x, y, 0.0) for x, y in top_ring]
    bottom_center = len(vertices)
    vertices.append((0.0, 0.0, -height))
    top_center = len(vertices)
    vertices.append((0.0, 0.0, 0.0))

    faces = []
    for cur in range(count):
        nxt = (cur + 1) % count
        faces.extend(
            (
                (cur, nxt, count + nxt),
                (cur, count + nxt, count + cur),
                (bottom_center, nxt, cur),
                (top_center, count + cur, count + nxt),
            )
        )
    return [c for v in vertices for c in v], [i for f in faces for i in f]


def compile_stilt_model(robot_dir: Path, height_cm: float = 25.0, blend: float = 0.5) -> mujoco.MjModel:
    mass_kg = DEFAULT_STILT_MASS_BASE_KG + height_cm * DEFAULT_STILT_MASS_PER_CM_KG
    prev_cwd = Path.cwd()
    try:
        os.chdir(robot_dir.resolve())
        spec = mujoco.MjSpec.from_file("scene_walk.xml")
        vertices, faces = stilt_mesh_data(height_cm, blend)
        mesh_name = "stilt_cartridge_mesh"
        spec.add_mesh(name=mesh_name, uservert=vertices, userface=faces)

        for side in ("left", "right"):
            old_collision = spec.geom(f"{side}_foot_collision")
            old_collision.name = f"{side}_original_sole_disabled"
            old_collision.contype = 0
            old_collision.conaffinity = 0

            old_site = spec.site(f"{side}_foot")
            site_pos = old_site.pos.copy()
            site_quat = old_site.quat.copy()
            old_site.name = f"{side}_original_foot_site"

            stilt_body = spec.body(f"ankle_{side}").add_body(
                name=f"stilt_{side}", pos=site_pos, quat=site_quat
            )
            stilt_body.add_geom(
                name=f"{side}_foot_collision",
                type=mujoco.mjtGeom.mjGEOM_MESH,
                meshname=mesh_name,
                mass=mass_kg,
                group=3,
            )
            stilt_body.add_geom(
                name=f"{side}_stilt_visual",
                type=mujoco.mjtGeom.mjGEOM_MESH,
                meshname=mesh_name,
                mass=0.0,
                contype=0,
                conaffinity=0,
                group=2,
                rgba=(0.45, 0.34, 0.85, 1.0),
            )
            stilt_body.add_site(name=f"{side}_foot", pos=(0.0, 0.0, -height_cm * 0.01))

        return spec.compile()
    finally:
        os.chdir(prev_cwd)


class StiltCpuSimulation:
    def __init__(
        self,
        robot_dir: Path,
        policy_path: Path,
        *,
        height_cm: float = 25.0,
        blend: float = 0.5,
        width: int = 640,
        height: int = 480,
    ):
        self.height_cm = height_cm
        self.height_m = height_cm * 0.01
        self.blend = blend
        self.model = compile_stilt_model(robot_dir, height_cm=height_cm, blend=blend)
        self.model.opt.timestep = 0.005
        self.model.actuator_forcerange[:, 0] = -TORQUE_LIMIT_NM
        self.model.actuator_forcerange[:, 1] = TORQUE_LIMIT_NM
        self.model.actuator_forcelimited[:] = 1
        self.data = mujoco.MjData(self.model)

        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(policy_path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        meta = self.session.get_modelmeta().custom_metadata_map
        self.default_pose = np.asarray(
            [float(x) for x in meta["default_joint_pos"].split(",")], dtype=np.float32
        )
        self.action_scale = float(meta["action_scale"])

        joints = self.model.actuator_trnid[:, 0]
        names = [self.model.joint(int(j)).name for j in joints]
        if self.model.nu != 14 or names != meta["joint_names"].split(","):
            raise ValueError("Policy joint order differs from MuJoCo actuator order")

        self.joint_qpos = self.model.jnt_qposadr[joints]
        self.joint_qvel = self.model.jnt_dofadr[joints]
        self.trunk = self.model.body("trunk_base").id
        self.sensor = self.model.sensor("imu_ang_vel").id
        self.base_qpos = int(self.model.jnt_qposadr[self.model.joint("trunk_base_freejoint").id])
        self.base_qvel = int(self.model.jnt_dofadr[self.model.joint("trunk_base_freejoint").id])

        self.control_dt = CONTROL_DECIMATION * self.model.opt.timestep
        self.command = np.zeros(13, dtype=np.float32)
        self.last_action = np.zeros(14, dtype=np.float32)

        self.width, self.height = width, height
        self.renderer = None
        self.camera = mujoco.MjvCamera()
        self.camera.distance = 1.25
        self.camera.azimuth = 125.0
        self.camera.elevation = -16.0
        self.reset()

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        self.command.fill(0)
        self.last_action.fill(0)
        q = self.base_qpos
        self.data.qpos[q : q + 3] = [0.0, 0.0, 0.125 + self.height_m]
        self.data.qpos[q + 3 : q + 7] = [1.0, 0.0, 0.0, 0.0]
        self.data.qpos[self.joint_qpos] = self.default_pose
        self.data.ctrl[:] = self.default_pose
        mujoco.mj_forward(self.model, self.data)

    def set_command(self, vx: float = 0.16, vy: float = 0.0, yaw_rate: float = 0.0):
        self.command[:3] = np.clip([vx, vy, yaw_rate], [-0.3, -0.2, -1.5], [0.3, 0.2, 1.5]).astype(
            np.float32
        )

    def observation(self) -> np.ndarray:
        address = int(self.model.sensor_adr[self.sensor])
        rotation = self.data.xmat[self.trunk].reshape(3, 3)
        return np.concatenate(
            (
                self.data.sensordata[address : address + 3],
                rotation.T @ np.asarray([0.0, 0.0, -1.0]),
                self.data.qpos[self.joint_qpos] - self.default_pose,
                self.data.qvel[self.joint_qvel],
                self.last_action,
                self.command,
            )
        ).astype(np.float32).reshape(1, 61)

    def step(self) -> dict:
        obs = self.observation()
        actions = self.session.run([self.output_name], {self.input_name: obs})[0]
        act = np.clip(actions[0], -1.0, 1.0)
        self.data.ctrl[:] = self.default_pose + self.action_scale * act
        self.last_action[:] = act
        for _ in range(CONTROL_DECIMATION):
            mujoco.mj_step(self.model, self.data)
        return self.state()

    def state(self) -> dict:
        rotation = self.data.xmat[self.trunk].reshape(3, 3)
        velocity_body = rotation.T @ self.data.qvel[self.base_qvel : self.base_qvel + 3]
        pos = self.data.xpos[self.trunk]
        return {
            "time_s": float(self.data.time),
            "x_m": float(pos[0]),
            "y_m": float(pos[1]),
            "height_m": float(pos[2]),
            "yaw_rad": float(math.atan2(rotation[1, 0], rotation[0, 0])),
            "vx_m_s": float(velocity_body[0]),
            "upright_cos": float(rotation[2, 2]),
        }

    def render(self) -> np.ndarray:
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.model, height=self.height, width=self.width)
        pos = self.data.xpos[self.trunk]
        self.camera.lookat[:] = [pos[0], pos[1], pos[2] - self.height_m * 0.45]
        self.renderer.update_scene(self.data, camera=self.camera)
        return self.renderer.render().copy()

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
