"""Sweep joint PD gains against gait performance.

The gains in ``configs/robot/a1.yaml`` came from this script, and they are not a
minor tuning detail. A position-controlled leg sags under load by roughly
``tau_required / kp``, and if that sag approaches the swing clearance the foot
never leaves the ground: it drags through what should be its swing, and the
robot is driven *backwards*.

That is exactly what happened here at the initially-chosen ``kp=40``:

    kp=40,  kd=1  ->  body at 0.251 m, vx = -0.43 m/s against a +0.5 command
    kp=200, kd=2  ->  body at 0.291 m, vx = +0.44 m/s, 13% error

The failure is silent — nothing errors, the gait clock runs perfectly, the
inverse kinematics reports zero reach error — so it is worth re-running this
sweep whenever body height, swing height, or robot mass changes.

``kd`` must scale with ``kp``: ``kp=300`` with ``kd=1`` is under-damped and
tips the robot (15.9 deg mean pitch, Cost of Transport 26 against 1.7).

Usage:
    python scripts/tune_pd.py                      # default sweep on trot
    python scripts/tune_pd.py --gait walk --vx 0.3
    python scripts/tune_pd.py --kp 100 150 200 --kd 1 2 3
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from play_gait import run_gait  # noqa: E402

from quadruped.gait.gait_library import GAIT_NAMES  # noqa: E402
from quadruped.robot.a1_config import RobotConfig  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gait", default="trot", choices=list(GAIT_NAMES))
    ap.add_argument("--kp", type=float, nargs="+",
                    default=[40, 80, 120, 200, 300])
    ap.add_argument("--kd", type=float, nargs="+", default=[1.0, 2.0, 4.0])
    ap.add_argument("--vx", type=float, default=0.5)
    ap.add_argument("--seconds", type=float, default=6.0)
    args = ap.parse_args()

    cfg = RobotConfig.load()
    target_height = cfg.contact_depth

    print(f"gait={args.gait}  vx={args.vx} m/s  {args.seconds}s per cell")
    print(f"current config: kp={cfg.control.kp}, kd={cfg.control.kd}")
    print(f"commanded stance height: {target_height:.4f} m\n")

    hdr = (f"{'kp':>6} {'kd':>5} | {'vx':>7} {'err%':>7} {'height':>7} {'sag(mm)':>8} "
           f"{'roll°':>7} {'pitch°':>7} {'CoT':>8}  ok")
    print(hdr)
    print("-" * len(hdr))

    best = None
    for kp in args.kp:
        for kd in args.kd:
            r = run_gait(args.gait, cfg, seconds=args.seconds, vx=args.vx,
                         kp=kp, kd=kd)
            sag_mm = (target_height - r["mean_height"]) * 1000.0
            ok = "ok" if r["survived"] else "FELL"
            mark = ""
            # Rank on tracking error, but only among runs that stayed upright.
            if r["survived"] and (best is None or r["vx_error_pct"] < best[0]):
                best = (r["vx_error_pct"], kp, kd)
                mark = "  <--"
            print(f"{kp:6.0f} {kd:5.1f} | {r['mean_vx']:7.3f} {r['vx_error_pct']:7.1f} "
                  f"{r['mean_height']:7.3f} {sag_mm:8.1f} "
                  f"{r['mean_abs_roll_deg']:7.2f} {r['mean_abs_pitch_deg']:7.2f} "
                  f"{r['cost_of_transport']:8.2f}  {ok}{mark}")

    if best is not None:
        err, kp, kd = best
        print(f"\nbest tracking: kp={kp:.0f}, kd={kd:.1f}  ({err:.1f}% velocity error)")
        print("Check the sag column too — a low error with large sag means the "
              "gait is working despite poor tracking, not because of it.")
    else:
        print("\nEvery combination fell. Widen the sweep or check the gait itself.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
