"""CPU MuJoCo + ONNX Runtime closed-loop simulator for MicroDuck basketball balance."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import time

import imageio.v2 as imageio
import mujoco
import numpy as np
import onnxruntime as ort


CONTROL_DECIMATION = 4
TORQUE_LIMIT_NM = 0.6405236195572268
BALL_RADIUS = 0.12
BALL_MASS = 0.62
BALL_INERTIA = (2.0 / 3.0) * BALL_MASS * (BALL_RADIUS ** 2)  # 0.005952

SCENE_XML = f"""<mujoco model="microduck_basketball_cpu">
    <include file="robot_allcollisions.xml" />

    <visual>
        <headlight diffuse="0.65 0.65 0.65" ambient="0.35 0.35 0.35" specular="0.1 0.1 0.1" />
        <rgba haze="0.15 0.25 0.35 1" />
        <global azimuth="135" elevation="-18" />
    </visual>

    <asset>
        <texture type="skybox" builtin="gradient" rgb1="0.3 0.5 0.7" rgb2="0 0 0" width="512" height="3072" />
        <texture type="2d" name="groundplane" builtin="checker" mark="edge"
            rgb1="0.22 0.32 0.42" rgb2="0.12 0.20 0.30" markrgb="0.8 0.8 0.8" width="300" height="300" />
        <material name="groundplane" texture="groundplane" texuniform="true" texrepeat="5 5" reflectance="0.2" />
        <texture type="2d" name="basketball_tex" builtin="checker"
            rgb1="0.85 0.36 0.08" rgb2="0.72 0.28 0.05" mark="edge" markrgb="0.12 0.12 0.12" width="256" height="256" />
        <material name="basketball_mat" texture="basketball_tex" texrepeat="2 2" reflectance="0.1" />
    </asset>

    <worldbody>
        <light pos="0 0 3.5" dir="0 0 -1" directional="true" />
        <geom name="floor" size="0 0 0.05" pos="0 0 0" type="plane" material="groundplane"
            friction="1.0 0.005 0.0005" />
        <body name="basketball" pos="0 0 {BALL_RADIUS}">
            <freejoint name="basketball_free" />
            <inertial pos="0 0 0" mass="{BALL_MASS}"
                diaginertia="{BALL_INERTIA:.6f} {BALL_INERTIA:.6f} {BALL_INERTIA:.6f}" />
            <geom name="basketball_geom" type="sphere" size="{BALL_RADIUS}"
                material="basketball_mat" friction="1.0 0.005 0.0005" />
        </body>
    </worldbody>
</mujoco>
"""


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class BasketballCpuSimulation:
    def __init__(self, robot_dir: Path, policy_path: Path, *, width: int = 640, height: int = 480):
        prev_cwd = Path.cwd()
        try:
            os.chdir(robot_dir.resolve())
            self.model = mujoco.MjModel.from_xml_string(SCENE_XML)
        finally:
            os.chdir(prev_cwd)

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
        self.ball = self.model.body("basketball").id
        self.sensor = self.model.sensor("imu_ang_vel").id
        self.base_qpos = int(self.model.jnt_qposadr[self.model.joint("trunk_base_freejoint").id])
        self.base_qvel = int(self.model.jnt_dofadr[self.model.joint("trunk_base_freejoint").id])
        self.ball_qpos = int(self.model.jnt_qposadr[self.model.joint("basketball_free").id])

        self.control_dt = CONTROL_DECIMATION * self.model.opt.timestep
        self.command = np.zeros(13, dtype=np.float32)
        self.last_action = np.zeros(14, dtype=np.float32)
        self.h = np.zeros((1, 1, 256), dtype=np.float32)
        self.c = np.zeros((1, 1, 256), dtype=np.float32)

        self.width, self.height = width, height
        self.renderer = None
        self.camera = mujoco.MjvCamera()
        self.camera.distance = 1.05
        self.camera.azimuth = 125.0
        self.camera.elevation = -16.0
        self.reset()

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        self.command.fill(0)
        self.last_action.fill(0)
        self.h.fill(0)
        self.c.fill(0)

        # Place basketball on floor at origin
        bq = self.ball_qpos
        self.data.qpos[bq : bq + 3] = [0.0, 0.0, BALL_RADIUS]
        self.data.qpos[bq + 3 : bq + 7] = [1.0, 0.0, 0.0, 0.0]

        # Place MicroDuck standing on top of the basketball (2 * r + 0.125)
        q = self.base_qpos
        self.data.qpos[q : q + 3] = [0.0, 0.0, 2.0 * BALL_RADIUS + 0.125]
        self.data.qpos[q + 3 : q + 7] = [1.0, 0.0, 0.0, 0.0]
        self.data.qpos[self.joint_qpos] = self.default_pose
        self.data.ctrl[:] = self.default_pose
        mujoco.mj_forward(self.model, self.data)

    def set_command(self, vx: float = 0.0, vy: float = 0.0, yaw_rate: float = 0.0):
        self.command[:3] = np.clip([vx, vy, yaw_rate], [-0.3, -0.2, -1.5], [0.3, 0.2, 1.5]).astype(
            np.float32
        )

    def observation(self) -> np.ndarray:
        address = int(self.model.sensor_adr[self.sensor])
        rotation = self.data.xmat[self.trunk].reshape(3, 3)
        obs = np.concatenate(
            (
                self.data.sensordata[address : address + 3],
                rotation.T @ np.asarray([0.0, 0.0, -1.0]),
                self.data.qpos[self.joint_qpos] - self.default_pose,
                self.data.qvel[self.joint_qvel],
                self.last_action,
                self.command,
            )
        ).astype(np.float32).reshape(1, 61)
        return obs

    def step(self) -> dict:
        obs = self.observation()
        actions, self.h, self.c = self.session.run(
            ["actions", "h_out", "c_out"],
            {"obs": obs, "h_in": self.h, "c_in": self.c},
        )
        act = np.clip(actions[0], -1.0, 1.0)
        self.data.ctrl[:] = self.default_pose + self.action_scale * act
        self.last_action[:] = act
        for _ in range(CONTROL_DECIMATION):
            mujoco.mj_step(self.model, self.data)
        return self.state()

    def state(self) -> dict:
        rotation = self.data.xmat[self.trunk].reshape(3, 3)
        velocity_body = rotation.T @ self.data.qvel[self.base_qvel : self.base_qvel + 3]
        trunk_pos = self.data.xpos[self.trunk]
        ball_pos = self.data.xpos[self.ball]
        xy_offset = float(math.hypot(trunk_pos[0] - ball_pos[0], trunk_pos[1] - ball_pos[1]))
        return {
            "time_s": float(self.data.time),
            "trunk_x_m": float(trunk_pos[0]),
            "trunk_y_m": float(trunk_pos[1]),
            "trunk_z_m": float(trunk_pos[2]),
            "ball_x_m": float(ball_pos[0]),
            "ball_y_m": float(ball_pos[1]),
            "rel_z_m": float(trunk_pos[2] - ball_pos[2]),
            "xy_offset_m": xy_offset,
            "yaw_rad": float(math.atan2(rotation[1, 0], rotation[0, 0])),
            "vx_m_s": float(velocity_body[0]),
            "upright_cos": float(rotation[2, 2]),
        }

    def render(self) -> np.ndarray:
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.model, height=self.height, width=self.width)
        ball_pos = self.data.xpos[self.ball]
        self.camera.lookat[:] = [ball_pos[0], ball_pos[1], ball_pos[2] + 0.12]
        self.renderer.update_scene(self.data, camera=self.camera)
        return self.renderer.render().copy()

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None


def main():
    topic = Path(__file__).resolve().parents[2]
    robot_dir = topic / "02-可运行代码/microduck-playground-stilts/src/mjlab_microduck/robot/microduck"
    policy_path = Path.home() / ".cache/microduck-learning/basketball_policy.onnx"
    out_dir = topic / "03-Notebook/outputs/basketball_cpu"
    out_dir.mkdir(parents=True, exist_ok=True)
    video_path = out_dir / "basketball_cpu_balance.mp4"
    report_path = out_dir / "basketball_cpu_report.json"

    sim = BasketballCpuSimulation(robot_dir, policy_path)
    writer = imageio.get_writer(
        video_path,
        fps=50,
        codec="libx264",
        macro_block_size=None,
        ffmpeg_params=["-movflags", "+faststart"],
    )

    # 15 seconds total (750 control steps @ 50 Hz):
    # 0-3s: balance in place (vx=0)
    # 3-11s: roll forward on basketball (vx=0.20 m/s)
    # 11-15s: stop and balance (vx=0)
    schedule = [
        ("balance_init", 150, (0.0, 0.0, 0.0)),
        ("roll_forward", 400, (0.20, 0.0, 0.0)),
        ("balance_stop", 200, (0.0, 0.0, 0.0)),
    ]

    t0 = time.monotonic()
    trace = []
    fell_at_step = None
    step_idx = 0
    try:
        for phase, steps, cmd in schedule:
            sim.set_command(*cmd)
            for _ in range(steps):
                st = sim.step()
                st["phase"] = phase
                st["command"] = list(cmd)
                trace.append(st)
                writer.append_data(sim.render())
                step_idx += 1
                if fell_at_step is None and (st["rel_z_m"] < 0.14 or st["upright_cos"] < 0.6 or st["xy_offset_m"] > 0.25):
                    fell_at_step = step_idx
    finally:
        writer.close()
        sim.close()

    elapsed = time.monotonic() - t0
    forward_rows = [r for r in trace if r["phase"] == "roll_forward"]
    report = {
        "backend": "ONNX Runtime CPU (LSTM) -> MuJoCo CPU (free-rolling basketball)",
        "policy_path": str(policy_path),
        "policy_sha256": sha256(policy_path),
        "steps": len(trace),
        "sim_duration_s": round(trace[-1]["time_s"], 3),
        "wall_time_s": round(elapsed, 2),
        "fell": fell_at_step is not None,
        "fell_at_step": fell_at_step,
        "min_rel_z_m": round(min(r["rel_z_m"] for r in trace), 4),
        "min_upright_cos": round(min(r["upright_cos"] for r in trace), 4),
        "max_xy_offset_m": round(max(r["xy_offset_m"] for r in trace), 4),
        "ball_travel_x_m": round(trace[-1]["ball_x_m"] - trace[0]["ball_x_m"], 4),
        "ball_travel_y_m": round(trace[-1]["ball_y_m"] - trace[0]["ball_y_m"], 4),
        "forward_mean_vx_m_s": round(float(np.mean([r["vx_m_s"] for r in forward_rows])), 4),
        "video": str(video_path),
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
