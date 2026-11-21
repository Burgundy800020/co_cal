"""Episode videos with the critic's Q-value overlaid (env-agnostic; needs an rgb_array-rendering env).

Each frame = env render + a panel below: current Q1(s, π(s)), step, return so far, and a running Q trace
over the episode (fixed y-range = the episode's Q range, x-range = max episode steps).
"""
import os
import tempfile
import xml.etree.ElementTree as ET

import imageio.v2 as iio
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from .checkpoint import StateNorm


def large_floor_xml(xml_path, half_size=1000.0, model=None):
    """Copy of a MuJoCo model whose rendered floor plane is `half_size` m (same checker square size).

    MuJoCo planes are infinite for collision; size only affects rendering, so dynamics are unchanged.
    Pass the original `model` (MjModel) to pin <statistic> extent/center to its values; otherwise the
    huge floor inflates the extent, which scales the camera near-clip plane and clips nearby limbs.
    Returns the new XML path, or None if the model has no plane geom. Assumes no relative asset paths
    in the XML (true for the gymnasium locomotion models).
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()
    if model is not None:
        stat = root.find("statistic")
        if stat is None:
            stat = ET.SubElement(root, "statistic")
        stat.set("extent", str(float(model.stat.extent)))
        stat.set("center", " ".join(str(float(v)) for v in model.stat.center))
    planes = [g for g in root.iter("geom") if g.get("type") == "plane"]
    if not planes:
        return None
    mats = {m.get("name"): m for m in root.iter("material")}
    for g in planes:
        old = [float(v) for v in g.get("size").split()]
        scale = half_size / old[0]
        g.set("size", " ".join(str(v) for v in [half_size, half_size] + old[2:]))
        mat = mats.get(g.get("material"))
        if mat is not None and mat.get("texrepeat") and mat.get("texuniform") != "true":
            mat.set("texrepeat", " ".join(str(float(v) * scale) for v in mat.get("texrepeat").split()))
    fd, path = tempfile.mkstemp(suffix=".xml", prefix="large_floor_")
    os.close(fd)
    tree.write(path)
    return path


@torch.no_grad()
def rollout_with_q(env, agent, norm=None, seed=None):
    """Deterministic episode. Returns frames, Q1/Q2 of the action taken, rewards, termination flag."""
    norm = norm or StateNorm()
    obs, _ = env.reset(seed=seed)
    out = {"frames": [env.render()], "q1": [], "q2": [], "rewards": []}
    done, term = False, False
    while not done:
        o = norm(obs)
        a = agent.act(o)
        ot = torch.as_tensor(o, dtype=torch.float32, device=agent.device).unsqueeze(0)
        at = torch.as_tensor(a, dtype=torch.float32, device=agent.device).unsqueeze(0)
        q1, q2 = agent.critic(ot, at)
        out["q1"].append(q1.item())
        out["q2"].append(q2.item())
        obs, r, term, trunc, _ = env.step(a)
        out["rewards"].append(float(r))
        out["frames"].append(env.render())
        done = term or trunc
    out["frames"] = out["frames"][:-1]  # frame t shows the state Q(s_t, a_t) is evaluated at
    out["terminated"] = bool(term)
    out["return"] = float(np.sum(out["rewards"]))
    out["length"] = len(out["rewards"])
    return out


def _font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


def compose_frames(ep, max_steps=1000, panel_h=176, title=None):
    """Yield frames (H+panel_h, W, 3) with the Q panel drawn under each render."""
    q = np.asarray(ep["q1"])
    cum = np.cumsum(ep["rewards"])
    lo, hi = float(q.min()), float(q.max())
    pad = 0.05 * (hi - lo + 1e-6)
    lo, hi = lo - pad, hi + pad
    big, small = _font(22), _font(13)
    n = len(q)
    for t, frame in enumerate(ep["frames"]):
        h, w = frame.shape[:2]
        img = Image.new("RGB", (w, h + panel_h), "white")
        img.paste(Image.fromarray(frame), (0, 0))
        d = ImageDraw.Draw(img)
        y0 = h + 6
        d.text((10, y0), f"Q1(s,a) = {q[t]:7.1f}", fill="black", font=big)
        d.text((w - 150, y0 + 2), f"step {t}", fill="black", font=small)
        d.text((w - 150, y0 + 18), f"return {cum[t]:7.0f}", fill="black", font=small)
        if title:
            d.text((10, 8), title, fill="black", font=small)
        # running Q trace
        x0, x1, py0, py1 = 46, w - 12, y0 + 40, h + panel_h - 20
        d.rectangle([x0, py0, x1, py1], outline="#999999")
        for frac in (1 / 3, 2 / 3):
            yy = py0 + frac * (py1 - py0)
            d.line([x0, yy, x1, yy], fill="#e6e6e6")
        for val, yy in ((hi, py0), ((hi + lo) / 2, (py0 + py1) / 2), (lo, py1)):
            d.text((4, yy - 7), f"{val:.0f}", fill="#444444", font=small)
        for k, xx, anchor in ((0, x0, "ma"), (max_steps // 2, (x0 + x1) / 2, "ma"), (max_steps, x1, "ra")):
            d.text((xx, py1 + 3), str(k), fill="#444444", font=small, anchor=anchor)
        sx = lambda i: x0 + (x1 - x0) * i / max_steps  # noqa: E731
        sy = lambda v: py1 - (py1 - py0) * (v - lo) / (hi - lo)  # noqa: E731
        if t > 0:
            d.line([(sx(i), sy(q[i])) for i in range(t + 1)], fill="#2a6fdb", width=2)
        cx, cy = sx(t), sy(q[t])
        d.ellipse([cx - 4, cy - 4, cx + 4, cy + 4], fill="#d62728")
        if ep["terminated"] and t == n - 1:
            d.text((w // 2, 30), "TERMINATED", fill="#d62728", font=big, anchor="ma")
        yield np.asarray(img)


def write_video(path, frames, fps, hold_last=1.0):
    """Write frames to mp4; repeat the last frame for `hold_last` seconds."""
    with iio.get_writer(path, fps=fps, codec="libx264", quality=7, macro_block_size=1) as wr:
        last = None
        for f in frames:
            wr.append_data(f)
            last = f
        for _ in range(int(hold_last * fps)):
            wr.append_data(last)
