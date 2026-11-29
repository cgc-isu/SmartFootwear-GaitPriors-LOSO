from __future__ import annotations

KEY_COLUMNS = ["time", "participant_id", "task"]
PRESSURE_SITES = ["Hallux", "Toes", "Met1", "Met3", "Met5", "Arch", "Heel_R", "Heel_L"]
PRESSURE_COLUMNS = [f"{side}_{site}" for side in ("Left", "Right") for site in PRESSURE_SITES]
INSOLE_IMU_COLUMNS = [f"{side}_{kind}_{axis}" for side in ("Left", "Right") for kind in ("Acc", "Gyr") for axis in ("x", "y", "z")]
HEAD_IMU_COLUMNS = [
    "sensorFreeAcceleration_Head_x", "sensorFreeAcceleration_Head_y", "sensorFreeAcceleration_Head_z",
    "sensorOrientation_Head_q1", "sensorOrientation_Head_qi", "sensorOrientation_Head_qj", "sensorOrientation_Head_qk",
    "angularVelocity_Head_x", "angularVelocity_Head_y", "angularVelocity_Head_z",
]
JOINTS = ["RightHip", "RightKnee", "RightAnkle", "LeftHip", "LeftKnee", "LeftAnkle"]
JOINT_ANGLE_COLUMNS = [f"jointAngle_j{joint}_{axis}" for joint in JOINTS for axis in ("x", "y", "z")]
SEGMENTS = ["Pelvis", "LeftUpperLeg", "RightUpperLeg", "LeftLowerLeg", "RightLowerLeg", "LeftFoot", "RightFoot"]
SEGMENT_POSITION_COLUMNS = [f"position_{seg}_{axis}" for seg in SEGMENTS for axis in ("x", "y", "z")]
CONTACT_COLUMNS = ["insoles_LeftFoot_on_ground", "insoles_RightFoot_on_ground"]
GAZE_COLUMNS = ["world_index", "confidence", "norm_pos_x", "norm_pos_y"]
AUX_COLUMNS = CONTACT_COLUMNS + ["walk_mode_id", "walk_orientation_id"]
