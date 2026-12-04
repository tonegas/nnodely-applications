"""Evaluate the trained MSNNs in trained_models/ on the test data: RMSE of yaw rate and yaw angle and
Total = RMSE_rate + 0.1 RMSE_angle for each seed, then mean +- std [best] over the seeds.

    python evaluate.py                  # seeds 0-9
    python evaluate.py --seeds 0 3 7
"""
import argparse

import pandas as pd

from train import MODELS, build_model, evaluate, load_weights, test_loader

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
args = ap.parse_args()

model = build_model()
dl = test_loader(model)
rows = []
for seed in args.seeds:
    m = evaluate(load_weights(model, f"{MODELS}/MSNN_{seed}"), dl)
    rows.append(m)
    print(f"seed {seed}: yaw rate {m['rmse_yaw_rate']:.3f} deg/s, yaw angle {m['rmse_yaw_angle']:.3f} deg, "
          f"Total {m['total']:.3f}")

res = pd.DataFrame(rows)
print(f"\n{len(rows)} seeds, mean +- std [best]:")
for k, label in (("rmse_yaw_rate", "Yaw rate RMSE (deg/s)"), ("rmse_yaw_angle", "Yaw angle RMSE (deg) "),
                 ("total", "Total RMSE           ")):
    print(f"  {label}  {res[k].mean():.2f} +- {res[k].std():.2f} [{res[k].min():.2f}]")
