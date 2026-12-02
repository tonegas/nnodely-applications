"""Renders of the models' predictions in the simulator (MuJoCo, offscreen).

    MUJOCO_GL=egl python render_models.py
    MUJOCO_GL=egl python render_models.py --set ood_fast --episode 1 --start 4 --length 6

One panel per model. The solid arm is the simulator (the data); the coloured
ghost is the model's open-loop prediction from the measured state and the
recorded torques, restarted from the data every `window` seconds, as in the
1 s metric. Writes figs/render_<set>_ep<k>.mp4 (real time) and a still,
figs/render_<set>_ep<k>.png, at the end of the first prediction window.
"""

import os

os.environ.setdefault("KERAS_BACKEND", "jax")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("MUJOCO_GL", "egl")

import argparse  # noqa: E402
import subprocess  # noqa: E402

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from plot_comparison import MODELS, ROOT  # noqa: E402
from plot_trajectory import predict_lstm, predict_nnodely, run_dir  # noqa: E402
from z1_model import load_sims, sim_files  # noqa: E402

DT = 0.01
SHOW = ["msnn_load", "msnn_joint", "pbm_ls", "greybox_mlp", "delan", "lstm", "node", "msnn_cartesian", "pbm_g"]
W, H_PX = 640, 400
FPS = 50


def font(size):
    for name in ("DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def hex_rgba(color, alpha):
    c = color.lstrip("#")
    return [int(c[i:i + 2], 16) / 255 for i in (0, 2, 4)] + [alpha]


class Scene:
    def __init__(self):
        self.m = mujoco.MjModel.from_xml_path(str(ROOT / "assets" / "unitree_z1" / "scene.xml"))
        self.m.vis.global_.offwidth = max(self.m.vis.global_.offwidth, W)
        self.m.vis.global_.offheight = max(self.m.vis.global_.offheight, H_PX)
        self.d_true, self.d_pred = mujoco.MjData(self.m), mujoco.MjData(self.m)
        self.r = mujoco.Renderer(self.m, H_PX, W)
        self.cam = mujoco.MjvCamera()
        self.cam.azimuth, self.cam.elevation = 150, -14
        self.opt = mujoco.MjvOption()
        self.opt.flags[mujoco.mjtVisFlag.mjVIS_STATIC] = 1
        # no floor reflection: the ghost should read clearly
        self.m.mat_reflectance[:] = 0

    def frame(self, qs):
        """Point the camera at the box the arm sweeps over the poses qs (and its base), so it stays in view."""
        pts = []
        for q in qs[::5]:
            self.d_true.qpos[:6] = q
            mujoco.mj_kinematics(self.m, self.d_true)
            pts.append(self.d_true.xpos[1:])
        pts = np.concatenate(pts + [np.zeros((1, 3))])
        lo, hi = pts.min(0) - 0.08, pts.max(0) + 0.08
        self.cam.lookat[:] = (lo + hi) / 2
        half = 0.5 * max(hi[2] - lo[2], (hi[:2] - lo[:2]).max() * H_PX / W)
        self.cam.distance = 1.15 * half / np.tan(np.radians(self.m.vis.global_.fovy / 2)) + 0.25

    def render(self, q_true, q_pred, rgba):
        self.d_true.qpos[:6], self.d_pred.qpos[:6] = q_true, q_pred
        mujoco.mj_kinematics(self.m, self.d_true)
        mujoco.mj_kinematics(self.m, self.d_pred)
        self.r.update_scene(self.d_true, self.cam)
        scn = self.r.scene
        n0 = scn.ngeom
        mujoco.mjv_addGeoms(self.m, self.d_pred, self.opt, mujoco.MjvPerturb(), mujoco.mjtCatBit.mjCAT_DYNAMIC, scn)
        for i in range(n0, scn.ngeom):
            scn.geoms[i].rgba[:] = rgba
        return self.r.render()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="test")
    ap.add_argument("--episode", type=int, default=0)
    ap.add_argument("--start", type=float, default=2.0, help="s")
    ap.add_argument("--length", type=float, default=5.0, help="s")
    ap.add_argument("--window", type=float, default=1.0, help="open-loop seconds before each restart")
    args = ap.parse_args()

    full = load_sims(sim_files(args.set))[args.episode]
    k0, n, H = round(args.start / DT), round(args.length / DT), round(args.window / DT)
    sim = {k: v[k0:k0 + n + 1] for k, v in full.items()}

    preds = {}
    for model in SHOW:
        d = run_dir(model)
        if d is None:
            continue
        q = predict_lstm(d, sim, H) if model == "lstm" else predict_nnodely(d, sim, H)
        # q[w, k] is the prediction of sample w*H + k + 1; sample w*H is the restart (the data)
        traj = sim["q"].astype(float).copy()
        for w in range(q.shape[0]):
            traj[w * H + 1:w * H + H + 1] = q[w, :len(traj) - w * H - 1]
        preds[model] = np.nan_to_num(traj, nan=0.0)
        print(model, "done", flush=True)

    scene = Scene()
    scene.frame(sim["q"])  # the data only: a prediction that goes wrong may leave the frame
    big, small = font(22), font(16)
    cols = 3
    rows = int(np.ceil(len(preds) / cols))
    out = ROOT / "figs"
    name = f"render_{args.set}_ep{args.episode}"
    step = round(1 / (FPS * DT))
    frames = range(0, n + 1, step)
    still_k = H - 1
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                           "-s", f"{cols * W}x{rows * H_PX}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
                           "-pix_fmt", "yuv420p", "-crf", "23", "-movflags", "+faststart", str(out / f"{name}.mp4")],
                          stdin=subprocess.PIPE)
    for k in list(frames) + ([still_k] if still_k not in frames else []):
        canvas = Image.new("RGB", (cols * W, rows * H_PX), "white")
        tw = (k % H) * DT  # time since the last restart
        for i, (model, traj) in enumerate(preds.items()):
            label, color = MODELS[model]
            img = Image.fromarray(scene.render(sim["q"][k], traj[k], hex_rgba(color, 0.6)))
            draw = ImageDraw.Draw(img)
            err = np.sqrt(np.mean((traj[k] - sim["q"][k]) ** 2))
            draw.rectangle([0, 0, W, 64], fill=(255, 255, 255))
            draw.rectangle([14, 16, 30, 32], fill=color)
            draw.text((40, 10), label, font=big, fill=(11, 11, 11))
            draw.text((40, 38), f"angle error now {err:.3f} rad", font=small, fill=(82, 81, 78))
            canvas.paste(img, ((i % cols) * W, (i // cols) * H_PX))
        draw = ImageDraw.Draw(canvas)
        clock = f"t = {args.start + k * DT:4.2f} s    open loop for {tw:4.2f} s"
        draw.text((cols * W - 14, rows * H_PX - 12), clock, font=big, fill=(255, 255, 255), anchor="rs")
        if k == still_k:
            canvas.save(out / f"{name}.png")
        if k in frames:
            ff.stdin.write(np.asarray(canvas).tobytes())
    ff.stdin.close()
    ff.wait()
    print(out / f"{name}.mp4", out / f"{name}.png")


if __name__ == "__main__":
    main()
