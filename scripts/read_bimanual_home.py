#!/usr/bin/env python3
"""Read and compare the current poses of two YAM arms without commanding motion."""

from __future__ import annotations

import argparse
import time

import numpy as np

from i2rt.robots.get_robot import get_yam_robot
from i2rt.robots.utils import ArmType, GripperType


JOINT_NAMES = ("J1 base", "J2 shoulder", "J3 elbow", "J4 wrist", "J5 wrist", "J6 wrist-roll")


def read_mean_arm_pose(robot, samples: int, interval: float) -> tuple[np.ndarray, float]:
    arm_samples = []
    gripper_samples = []
    for index in range(samples):
        obs = robot.get_observations()
        arm_samples.append(np.asarray(obs["joint_pos"], dtype=float))
        gripper = np.asarray(obs.get("gripper_pos", [np.nan]), dtype=float)
        gripper_samples.append(float(gripper[0]))
        if index + 1 < samples:
            time.sleep(interval)
    return np.mean(arm_samples, axis=0), float(np.mean(gripper_samples))


def print_pose(name: str, q_rad: np.ndarray, gripper: float) -> None:
    q_deg = np.rad2deg(q_rad)
    print(f"\n{name} arm:")
    print(" joint          radians      degrees    offset from zero")
    for joint_name, radians, degrees in zip(JOINT_NAMES, q_rad, q_deg, strict=True):
        print(f" {joint_name:<13} {radians:+10.5f}  {degrees:+10.3f} deg  {degrees:+10.3f} deg")
    print(f" gripper        {gripper:+10.5f}  (normalized; approximately 0=closed, 1=open)")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Read and compare left/right YAM joint positions; sends no motion commands."
    )
    parser.add_argument("--left-channel", default="can_left")
    parser.add_argument("--right-channel", default="can_right")
    parser.add_argument("--samples", type=int, default=10)
    parser.add_argument("--interval", type=float, default=0.05)
    parser.add_argument(
        "--no-prompt",
        action="store_true",
        help="Read immediately instead of waiting for physical alignment confirmation.",
    )
    args = parser.parse_args()

    if args.samples < 1:
        parser.error("--samples must be at least 1")
    if args.interval < 0:
        parser.error("--interval cannot be negative")

    print("READ-ONLY HOME COMPARISON: no joint-position commands will be sent.")
    print("Both linear grippers may run their normal startup calibration.")
    print("Support the arms: closing the drivers releases active motor torque.")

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

        if not args.no_prompt:
            print("\nGently place both arms in the SAME intended physical home pose.")
            input("When they are aligned and stationary, press Enter to record (Ctrl+C aborts)...")

        left_q, left_gripper = read_mean_arm_pose(left, args.samples, args.interval)
        right_q, right_gripper = read_mean_arm_pose(right, args.samples, args.interval)

        print_pose("LEFT", left_q, left_gripper)
        print_pose("RIGHT", right_q, right_gripper)

        difference = right_q - left_q
        difference_deg = np.rad2deg(difference)
        print("\nRIGHT minus LEFT (same physical pose should be near zero):")
        for joint_name, radians, degrees in zip(JOINT_NAMES, difference, difference_deg, strict=True):
            marker = "  <-- CHECK" if abs(degrees) >= 5.0 else ""
            print(f" {joint_name:<13} {radians:+10.5f} rad  {degrees:+10.3f} deg{marker}")

        largest = int(np.argmax(np.abs(difference_deg)))
        print(
            f"\nLargest mismatch: {JOINT_NAMES[largest]} = "
            f"{difference_deg[largest]:+.3f} deg (right minus left)."
        )
        print("No motion commands were sent.")
    finally:
        if right is not None:
            right.close()
        if left is not None:
            left.close()
        print("Drivers closed; active motor torque released.")


if __name__ == "__main__":
    main()
