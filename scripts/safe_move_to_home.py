#!/usr/bin/env python3
"""Read current YAM pose, then slowly move to home (all zeros) after confirmation."""

from __future__ import annotations

import argparse

import numpy as np

from i2rt.robots.get_robot import get_yam_robot
from i2rt.robots.utils import ArmType, GripperType


def main() -> None:
    parser = argparse.ArgumentParser(description="Slowly move a YAM arm to the home (all-zero) pose.")
    parser.add_argument("--channel", default="can0", help="CAN interface name (default: can0)")
    parser.add_argument(
        "--arm",
        default="yam",
        choices=ArmType.available_arms(),
        help="Arm type (default: yam)",
    )
    parser.add_argument(
        "--gripper",
        default="linear_4310",
        choices=GripperType.available_grippers(),
        help="Gripper type (default: linear_4310)",
    )
    parser.add_argument(
        "--time",
        type=float,
        default=10.0,
        help="Seconds for the smooth move to home (default: 10)",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Skip the Enter confirmation prompt",
    )
    args = parser.parse_args()

    robot = get_yam_robot(
        channel=args.channel,
        arm_type=ArmType.from_string_name(args.arm),
        gripper_type=GripperType.from_string_name(args.gripper),
        # Hold the measured startup pose during gripper calibration and the
        # confirmation prompt. In gravity-compensation mode, base/wrist-roll
        # axes can drift under cable forces before the commanded ramp begins.
        zero_gravity_mode=False,
    )

    try:
        q = robot.get_joint_pos()
        print("Current pose (rad):", q)
        print(f"Will smoothly move to home (zeros) over {args.time:.1f} s.")
        print("Clear space around the arm; keep a hand near the PSU switch.")

        if not args.yes:
            input("Press Enter to move, or Ctrl+C to abort...")

        home = np.zeros(len(q))
        robot.move_joints(home, time_interval_s=args.time)

        print("Done. Final pose:", robot.get_joint_pos())
    finally:
        robot.close()


if __name__ == "__main__":
    main()
