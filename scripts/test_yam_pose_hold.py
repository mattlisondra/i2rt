#!/usr/bin/env python3
"""Safely verify that one YAM arm can hold its measured startup pose.

This diagnostic opens exactly one CAN channel, captures the current seven-DOF
pose after gripper calibration, and repeatedly refreshes that same pose as the
PD target.  It does not open cameras, contact a policy server, or request any
motion away from the measured startup pose.
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np

from i2rt.robots.get_robot import get_yam_robot
from i2rt.robots.utils import ArmType, GripperType


JOINT_NAMES = ("J1", "J2", "J3", "J4", "J5", "J6")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--channel", required=True, choices=("can_left", "can_right"))
    parser.add_argument("--duration", type=float, default=15.0)
    parser.add_argument("--rate", type=float, default=20.0)
    parser.add_argument("--max-drift", type=float, default=0.05, help="Radians")
    args = parser.parse_args()

    if args.duration <= 0:
        parser.error("--duration must be positive")
    if args.rate <= 0 or args.rate > 50:
        parser.error("--rate must be in (0, 50]")
    if args.max_drift <= 0:
        parser.error("--max-drift must be positive")

    print(f"POSE-HOLD TEST: {args.channel} only; no cameras or policy server.")
    print("The gripper will calibrate. Keep the arm supported and the e-stop reachable.")
    input("Press Enter when the arm is supported and stationary (Ctrl+C aborts)...")

    robot = None
    passed = False
    try:
        robot = get_yam_robot(
            channel=args.channel,
            arm_type=ArmType.YAM,
            gripper_type=GripperType.LINEAR_4310,
            zero_gravity_mode=False,
        )

        startup = np.asarray(robot.get_joint_pos(), dtype=float).copy()
        if startup.shape != (7,) or not np.isfinite(startup).all():
            raise RuntimeError(f"invalid startup pose: {startup}")

        # Explicitly refresh the measured pose as the active PD target.
        robot.command_joint_pos(startup)
        print("Startup pose (rad):", np.array2string(startup, precision=5))
        print(f"Monitoring for {args.duration:.1f}s; drift limit={args.max_drift:.3f} rad")

        period = 1.0 / args.rate
        deadline = time.monotonic() + args.duration
        next_report = time.monotonic()
        peak = np.zeros(6, dtype=float)

        while time.monotonic() < deadline:
            started = time.monotonic()
            current = np.asarray(robot.get_joint_pos(), dtype=float)
            drift = np.abs(current[:6] - startup[:6])
            peak = np.maximum(peak, drift)

            if not np.isfinite(current).all():
                raise RuntimeError(f"non-finite joint state: {current}")
            if float(drift.max()) > args.max_drift:
                joint = int(np.argmax(drift))
                raise RuntimeError(
                    f"POSE HOLD FAILED: {JOINT_NAMES[joint]} drifted "
                    f"{drift[joint]:.4f} rad (limit {args.max_drift:.4f})"
                )

            # Reassert exactly the startup target; this is not a new pose.
            robot.command_joint_pos(startup)

            now = time.monotonic()
            if now >= next_report:
                print(
                    f"t={args.duration - max(0.0, deadline - now):5.1f}s "
                    f"max drift={float(drift.max()):.5f} rad"
                )
                next_report = now + 1.0

            time.sleep(max(0.0, period - (time.monotonic() - started)))

        print("Peak joint drift (rad):", np.array2string(peak, precision=5))
        print(f"POSE-HOLD TEST PASSED: {args.channel}")
        passed = True
        return 0
    except KeyboardInterrupt:
        print("\nPose-hold test aborted by operator.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"\n{exc}", file=sys.stderr)
        return 2
    finally:
        if robot is not None:
            robot.close()
            print("Driver closed; active torque released. Continue supporting the arm.")
        if not passed:
            print("TEST DID NOT PASS — do not run bimanual or policy software.")


if __name__ == "__main__":
    raise SystemExit(main())
