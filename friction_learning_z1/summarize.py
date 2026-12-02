"""Collect runs/*/seed*/metrics.json into tables (mean ± std over seeds).

    python summarize.py              # every run folder
    python summarize.py msnn_joint pbm_ls --set ood_fast

Errors are averaged over the six joints. Rollout errors are the q RMSE at the
end of the horizon (rad). "div" counts windows whose rollout diverged.
"""

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
ORDER = ["oracle", "rigid", "pbm_ls", "pbm_g", "msnn_joint", "msnn_load", "msnn_cartesian", "greybox_mlp", "delan", "lstm", "node"]


def load(tag):
    runs = []
    for f in sorted((ROOT / "runs" / tag).glob("seed*/metrics.json")):
        m = json.loads(f.read_text())
        h = json.loads((f.parent / "history.json").read_text()) if (f.parent / "history.json").exists() else {}
        runs.append((m, h))
    return runs


def fmt(values, digits=4):
    v = np.array(values, float)
    if not np.isfinite(v).any():
        return "diverged"
    if len(v) == 1:
        return f"{v[0]:.{digits}f}"
    return f"{np.nanmean(v):.{digits}f} ± {np.nanstd(v):.{digits}f}"


def table(tags, set_name, horizons=("10", "100", "500")):
    head = ["model", "seeds", "params", "train (min)", "epochs 1/2", "one-step dq",
            *[f"q @ {int(h) / 100:g} s" for h in horizons], "friction (Nm)", "div"]
    rows = []
    for tag in tags:
        runs = load(tag)
        if not runs:
            continue
        ms = [m for m, _ in runs]
        if set_name not in ms[0]:
            continue
        ep = []
        for _, h in runs:
            e1 = h.get("stage1", {}).get("epochs", "-")
            e2 = h.get("stage2", h.get("lstm", {})).get("epochs", "-")
            ep.append(f"{e1}/{e2}")
        one = [np.mean(m[set_name]["one_step_dq_rmse"]) for m in ms]
        roll = [[np.mean(m[set_name]["rollout"][h]["q_rmse_final"]) if h in m[set_name]["rollout"] else np.nan
                 for m in ms] for h in horizons]
        fric = [np.mean(m[set_name]["friction_rmse_moving"]) for m in ms if "friction_rmse_moving" in m[set_name]]
        div = sum(r["diverged"] > 0 for m in ms for r in m[set_name]["rollout"].values())
        rows.append([tag, str(len(ms)), str(ms[0].get("parameters", "-")), fmt([m["train_seconds"] / 60 for m in ms], 1),
                     ep[0] if len(set(ep)) == 1 else ",".join(ep), fmt(one), *[fmt(r) for r in roll],
                     fmt(fric, 3) if fric else "-", str(div)])
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("tags", nargs="*")
    ap.add_argument("--set", default="test")
    args = ap.parse_args()
    found = [p.name for p in (ROOT / "runs").iterdir() if p.is_dir()]
    tags = args.tags or [t for t in ORDER if t in found] + sorted(t for t in found if t not in ORDER)
    print(f"### {args.set}\n")
    print(table(tags, args.set))
