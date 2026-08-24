#!/usr/bin/env python3
"""Display live left/right YAM joint positions without commanding motion."""

from __future__ import annotations

import argparse
import time

import numpy as np

from i2rt.robots.get_robot import get_yam_robot
from i2rt.robots.utils import ArmType, GripperType


JOINT_NAMES = ("J1 base", "J2 shoulder", "J3 elbow", "J4 wrist", "J5 wrist", "J6 wrist-roll")


def read_pose(robot) -> tuple[np.ndarray, float]:
    obs = robot.get_observations()
    joints = np.asarray(obs["joint_pos"], dtype=float)
    gripper = np.asarray(obs.get("gripper_pos", [np.nan]), dtype=float)
    return joints, float(gripper[0])


def render(left_q: np.ndarray, right_q: np.ndarray, left_gripper: float, right_gripper: float) -> str:
    left_deg = np.rad2deg(left_q)
    right_deg = np.rad2deg(right_q)
    difference_deg = right_deg - left_deg

    lines = [
        "LIVE YAM JOINT POSITIONS — Ctrl+C to stop",
        "No position commands are being sent; units are degrees.",
        "",
        " joint          LEFT       RIGHT     RIGHT-LEFT",
    ]
    for name, left, right, difference in zip(
        JOINT_NAMES, left_deg, right_deg, difference_deg, strict=True
    ):
        marker = "  <--" if abs(difference) >= 5.0 else ""
        lines.append(f" {name:<13} {left:+9.3f}  {right:+9.3f}  {difference:+11.3f}{marker}")

    lines.extend(
        [
            "",
            f" gripper      {left_gripper:+9.5f}  {right_gripper:+9.5f}  "
            f"{right_gripper - left_gripper:+11.5f}",
            "              (normalized: approximately 0=closed, 1=open)",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Continuously display both YAM arms' joint positions without commanding motion."
    )
    parser.add_argument("--left-channel", default="can_left")
    parser.add_argument("--right-channel", default="can_right")
    parser.add_argument(
        "--rate",
        type=float,
        default=5.0,
        help="Terminal refresh rate in Hz (default: 5)",
    )
    parser.add_argument(
        "--radians",
        action="store_true",
        help="Also print a compact radians line beneath the live table.",
    )
    args = parser.parse_args()

    if args.rate <= 0 or args.rate > 30:
        parser.error("--rate must be greater than 0 and no more than 30 Hz")

    print("LIVE READ-ONLY MONITOR: no joint-position commands will be sent.")
    print("Both grippers may perform their normal startup calibration.")
    print("Support the arms when stopping because closing the drivers releases active torque.")

    left = None
    right = None
    try:
        left = get_yam_robot(
            channel=args.left_channel,
            arm_type=ArmType.YAM,
            gripper_type=GripperType.LINEAR_4310,
            zero_gravity_mode=True,
        )
        right = get_yam_robot(
            channel=args.right_channel,
            arm_type=ArmType.YAM,
            gripper_type=GripperType.LINEAR_4310,
            zero_gravity_mode=True,
        )

        period = 1.0 / args.rate
        while True:
            started = time.monotonic()
            left_q, left_gripper = read_pose(left)
            right_q, right_gripper = read_pose(right)

            output = render(left_q, right_q, left_gripper, right_gripper)
            if args.radians:
                output += f"\n\n left rad:  {np.array2string(left_q, precision=5)}"
                output += f"\n right rad: {np.array2string(right_q, precision=5)}"

            print("\033[2J\033[H" + output, end="", flush=True)
            time.sleep(max(0.0, period - (time.monotonic() - started)))
    except KeyboardInterrupt:
        print("\nStopping live monitor...")
    finally:
        if right is not None:
            right.close()
        if left is not None:
            left.close()
        print("Drivers closed; active motor torque released.")


if __name__ == "__main__":
    main()
