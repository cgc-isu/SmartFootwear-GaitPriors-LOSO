from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from .alignment import align_modalities
from .features import DERIVED_INSOLE_COLUMNS, add_insole_features
from .schema import (
    CONTACT_COLUMNS,
    HEAD_IMU_COLUMNS,
    INSOLE_IMU_COLUMNS,
    JOINT_ANGLE_COLUMNS,
    PRESSURE_COLUMNS,
    SEGMENT_POSITION_COLUMNS,
)
from .video import crop_gaze, read_frame, to_tensor


COURSE_MAP = {
    "a": "courseA",
    "b": "courseB",
    "c": "courseC",
}

# Semantic locomotion labels shared across all courses.
# walk_mode_id is retained only as course-local metadata and is not used as
# the cross-course classification target.
VALID_WALK_MODES = (
    "walk",
    "stairs_down",
    "stairs_up",
    "slope_down",
    "slope_up",
    "pavement_down",
    "pavement_up",
)

WALK_MODE_TO_CLASS = {
    mode_name: class_index
    for class_index, mode_name in enumerate(VALID_WALK_MODES)
}

CLASS_TO_WALK_MODE = {
    class_index: mode_name
    for mode_name, class_index in WALK_MODE_TO_CLASS.items()
}

VALID_WALK_ORIENTATIONS = (
    "straight",
    "curve_right",
    "curve_left",
    "turn_around_clockwise",
    "turn_around_counter_clockwise",
)

WALK_ORIENTATION_TO_CLASS = {
    orientation_name: class_index
    for class_index, orientation_name in enumerate(
        VALID_WALK_ORIENTATIONS
    )
}

CLASS_TO_WALK_ORIENTATION = {
    class_index: orientation_name
    for orientation_name, class_index in (
        WALK_ORIENTATION_TO_CLASS.items()
    )
}

# Raw walk_mode_id is course-local. These ranges match the observed dataset
# structure and are used only to reject invalid rows such as -1.
VALID_RAW_MODE_IDS = {
    "a": tuple(range(1, 17)),
    "b": tuple(range(1, 9)),
    "c": tuple(range(1, 9)),
}


class NEWMMGDWindowDataset(Dataset):
    def __init__(
        self,
        root,
        courses: Sequence,
        subject_ids: Sequence,
        sampling_hz: int = 60,
        short_window_s: float = 1.0,
        long_window_s: float = 3.0,
        stride_frames: int = 10,
        horizons_ms: Sequence[int] = (150, 400, 900),
        use_video: bool = True,
        video_size=(224, 224),
        roi_size: int = 224,
        gaze_y_origin: str = "top",
        use_insole_imu: bool = True,
        return_metadata: bool = False,
    ):
        super().__init__()

        if sampling_hz <= 0:
            raise ValueError("sampling_hz must be positive.")
        if short_window_s <= 0 or long_window_s <= 0:
            raise ValueError("Window durations must be positive.")
        if short_window_s > long_window_s:
            raise ValueError(
                "short_window_s must not exceed long_window_s."
            )
        if stride_frames <= 0:
            raise ValueError("stride_frames must be positive.")
        if not horizons_ms:
            raise ValueError("horizons_ms must contain at least one horizon.")
        if any(int(ms) <= 0 for ms in horizons_ms):
            raise ValueError("All horizons_ms values must be positive.")

        self.return_metadata = bool(return_metadata)
        self.root = Path(root)
        self.use_video = bool(use_video)
        self.video_size = tuple(video_size)
        self.roi_size = int(roi_size)
        self.gaze_y_origin = gaze_y_origin

        self.short_len = int(round(short_window_s * sampling_hz))
        self.long_len = int(round(long_window_s * sampling_hz))
        self.horizon_frames = [
            int(round(int(ms) * sampling_hz / 1000.0))
            for ms in horizons_ms
        ]

        if self.short_len < 1 or self.long_len < 1:
            raise ValueError(
                "Window durations are too short for the selected sampling_hz."
            )
        if any(frame < 1 for frame in self.horizon_frames):
            raise ValueError(
                "At least one prediction horizon rounds to fewer than one frame."
            )

        self.valid_walk_modes = VALID_WALK_MODES
        self.walk_mode_to_class = WALK_MODE_TO_CLASS
        self.class_to_walk_mode = CLASS_TO_WALK_MODE
        self.num_walk_modes = len(self.valid_walk_modes)

        self.valid_walk_orientations = VALID_WALK_ORIENTATIONS
        self.orientation_to_class = WALK_ORIENTATION_TO_CLASS
        self.class_to_walk_orientation = CLASS_TO_WALK_ORIENTATION
        self.num_walk_orientations = len(
            self.valid_walk_orientations
        )

        self.sensor_cols = (
            PRESSURE_COLUMNS
            + DERIVED_INSOLE_COLUMNS
            + (INSOLE_IMU_COLUMNS if use_insole_imu else [])
        )

        # Side-specific insole streams for bilateral foot encoders. The full
        # stream is still returned as "sensor" for the global encoder.
        self.left_sensor_cols = [
            column
            for column in self.sensor_cols
            if str(column).strip().lower().startswith("left_")
        ]
        self.right_sensor_cols = [
            column
            for column in self.sensor_cols
            if str(column).strip().lower().startswith("right_")
        ]

        if not self.left_sensor_cols or not self.right_sensor_cols:
            raise ValueError(
                "No bilateral insole columns were found. Expected "
                "sensor names beginning with Left_ and Right_."
            )

        self.records: list = []
        self.samples: list[tuple[int, int]] = []
        self.ignored_walk_mode_rows = 0
        self.ignored_walk_orientation_rows = 0

        for course in courses:
            course_key = str(course).strip().lower()
            course_dir_name = COURSE_MAP.get(course_key, str(course))
            valid_raw_ids = VALID_RAW_MODE_IDS.get(
                course_key,
                tuple(range(1, 17)),
            )

            for subject_id in subject_ids:
                subject_dir = (
                    self.root
                    / course_dir_name
                    / f"id{int(subject_id):02d}"
                )
                if not subject_dir.exists():
                    continue

                df = add_insole_features(
                    align_modalities(subject_dir)
                )

                required_cols = [
                    *self.sensor_cols,
                    *JOINT_ANGLE_COLUMNS,
                    *SEGMENT_POSITION_COLUMNS,
                    *CONTACT_COLUMNS,
                    "walk_mode_id",
                    "walk_mode",
                    "walk_orientation",
                    "task",
                    "participant_id",
                    "time",
                ]

                if self.use_video:
                    required_cols.extend(
                        [
                            "video_path",
                            "world_index",
                            "confidence",
                            "norm_pos_x",
                            "norm_pos_y",
                        ]
                    )

                missing_cols = [
                    column
                    for column in required_cols
                    if column not in df.columns
                ]
                if missing_cols:
                    raise KeyError(
                        f"Missing required columns in {subject_dir}: "
                        f"{missing_cols}"
                    )

                # Remove rows that cannot be used by the model before string
                # normalization, so missing labels are not converted to 'nan'.
                df = df.dropna(
                    subset=required_cols
                ).reset_index(drop=True)

                df["walk_mode"] = (
                    df["walk_mode"]
                    .astype(str)
                    .str.strip()
                    .str.lower()
                )
                df["walk_orientation"] = (
                    df["walk_orientation"]
                    .astype(str)
                    .str.strip()
                    .str.lower()
                )

                valid_mode_mask = (
                    df["walk_mode"].isin(self.valid_walk_modes)
                    & df["walk_mode_id"].isin(valid_raw_ids)
                )
                valid_orientation_mask = df[
                    "walk_orientation"
                ].isin(self.valid_walk_orientations)

                invalid_mode_count = int(
                    (~valid_mode_mask).sum()
                )
                # Count orientation-invalid rows only among rows whose mode is
                # otherwise valid, avoiding double counting.
                invalid_orientation_count = int(
                    (
                        valid_mode_mask
                        & ~valid_orientation_mask
                    ).sum()
                )

                self.ignored_walk_mode_rows += invalid_mode_count
                self.ignored_walk_orientation_rows += (
                    invalid_orientation_count
                )

                if invalid_mode_count > 0:
                    print(
                        f"Filtered {invalid_mode_count} invalid walk-mode rows "
                        f"from {subject_dir}"
                    )
                if invalid_orientation_count > 0:
                    print(
                        f"Filtered {invalid_orientation_count} invalid "
                        f"walk-orientation rows from {subject_dir}"
                    )

                valid_mask = (
                    valid_mode_mask
                    & valid_orientation_mask
                )
                df = df.loc[valid_mask].reset_index(drop=True)

                if len(df) == 0:
                    continue

                record_index = len(self.records)
                self.records.append(df)

                max_horizon = max(self.horizon_frames)
                start = self.long_len - 1
                end = len(df) - max_horizon

                # range() excludes end; therefore anchor + max_horizon always
                # remains within the DataFrame.
                for anchor_index in range(
                    start,
                    end,
                    int(stride_frames),
                ):
                    if self._valid_span(
                        df,
                        anchor_index - self.long_len + 1,
                        anchor_index + max_horizon,
                    ):
                        self.samples.append(
                            (record_index, anchor_index)
                        )

        if not self.samples:
            raise RuntimeError(
                "No valid samples. Check root, subject split, required files, "
                "semantic walk_mode/walk_orientation values, and window "
                "configuration."
            )

    @staticmethod
    def _valid_span(df, start_index: int, end_index: int) -> bool:
        if start_index < 0 or end_index >= len(df):
            return False

        span = df.iloc[start_index : end_index + 1]
        if len(span) == 0:
            return False
        if span["task"].nunique(dropna=False) != 1:
            return False
        if span["participant_id"].nunique(dropna=False) != 1:
            return False

        time_values = span["time"].to_numpy(dtype=np.float64)
        time_delta = np.diff(time_values)
        if not np.all(np.isfinite(time_delta)):
            return False

        return bool(
            len(time_delta) == 0
            or np.max(time_delta) <= 25
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict:
        record_index, anchor_index = self.samples[index]
        df = self.records[record_index]

        short_window = df.iloc[
            anchor_index - self.short_len + 1 : anchor_index + 1
        ]
        long_window = df.iloc[
            anchor_index - self.long_len + 1 : anchor_index + 1
        ]
        label_row = df.iloc[anchor_index]

        sensor = torch.from_numpy(
            short_window[self.sensor_cols].to_numpy(
                dtype=np.float32,
                copy=True,
            )
        )
        left_sensor = torch.from_numpy(
            short_window[self.left_sensor_cols].to_numpy(
                dtype=np.float32,
                copy=True,
            )
        )
        right_sensor = torch.from_numpy(
            short_window[self.right_sensor_cols].to_numpy(
                dtype=np.float32,
                copy=True,
            )
        )

        current_angles = torch.from_numpy(
            label_row[JOINT_ANGLE_COLUMNS]
            .to_numpy(dtype=np.float32, copy=True)
            .reshape(6, 3)
        )

        future_angles = torch.stack(
            [
                torch.from_numpy(
                    df.iloc[anchor_index + horizon][
                        JOINT_ANGLE_COLUMNS
                    ]
                    .to_numpy(dtype=np.float32, copy=True)
                    .reshape(6, 3)
                )
                for horizon in self.horizon_frames
            ]
        )

        segment_positions = torch.from_numpy(
            label_row[SEGMENT_POSITION_COLUMNS]
            .to_numpy(dtype=np.float32, copy=True)
            .reshape(7, 3)
        )

        future_positions = torch.stack(
            [
                torch.from_numpy(
                    df.iloc[anchor_index + horizon][
                        SEGMENT_POSITION_COLUMNS
                    ]
                    .to_numpy(dtype=np.float32, copy=True)
                    .reshape(7, 3)
                )
                for horizon in self.horizon_frames
            ]
        )

        contact = torch.from_numpy(
            label_row[CONTACT_COLUMNS].to_numpy(
                dtype=np.float32,
                copy=True,
            )
        )

        raw_mode_id = int(label_row["walk_mode_id"])
        mode_name = str(label_row["walk_mode"]).strip().lower()
        try:
            mode_class = self.walk_mode_to_class[mode_name]
        except KeyError as exc:
            raise ValueError(
                f"Unknown walk_mode={mode_name!r} at "
                f"record={record_index}, anchor={anchor_index}; expected one "
                f"of {list(self.valid_walk_modes)}."
            ) from exc

        orientation_name = str(
            label_row["walk_orientation"]
        ).strip().lower()
        try:
            orientation_class = self.orientation_to_class[
                orientation_name
            ]
        except KeyError as exc:
            raise ValueError(
                f"Unknown walk_orientation={orientation_name!r} at "
                f"record={record_index}, anchor={anchor_index}; expected one "
                f"of {list(self.valid_walk_orientations)}."
            ) from exc

        walk_mode = torch.tensor(
            mode_class,
            dtype=torch.long,
        )
        walk_orientation = torch.tensor(
            orientation_class,
            dtype=torch.long,
        )

        sample = {
            "sensor": sensor,
            "left_sensor": left_sensor,
            "right_sensor": right_sensor,
            "current_angles": current_angles,
            "future_angles": future_angles,
            "segment_positions": segment_positions,
            "future_positions": future_positions,
            "contact": contact,
            "walk_mode": walk_mode,
            "walk_orientation": walk_orientation,
        }

        if self.return_metadata:
            sample.update(
                {
                    "_sample_index": torch.tensor(
                        index,
                        dtype=torch.long,
                    ),
                    "_record_index": torch.tensor(
                        record_index,
                        dtype=torch.long,
                    ),
                    "_anchor_index": torch.tensor(
                        anchor_index,
                        dtype=torch.long,
                    ),
                    "_anchor_time_ms": torch.tensor(
                        float(label_row["time"]),
                        dtype=torch.float64,
                    ),
                    "_participant_id": torch.tensor(
                        int(label_row["participant_id"]),
                        dtype=torch.long,
                    ),
                    "_raw_walk_mode_id": torch.tensor(
                        raw_mode_id,
                        dtype=torch.long,
                    ),
                    "_walk_mode_name": mode_name,
                    "_walk_orientation_name": orientation_name,
                    "_walk_orientation_class": (
                        walk_orientation.clone()
                    ),
                    "_task_text": str(label_row["task"]),
                }
            )

        if self.use_video:
            gaze = torch.from_numpy(
                long_window[
                    ["confidence", "norm_pos_x", "norm_pos_y"]
                ].to_numpy(dtype=np.float32, copy=True)
            )

            global_frames = []
            local_frames = []
            num_video_frames = min(6, len(long_window))
            choose = np.linspace(
                0,
                len(long_window) - 1,
                num=num_video_frames,
                dtype=int,
            )

            for window_index in choose:
                row = long_window.iloc[int(window_index)]
                frame = read_frame(
                    row["video_path"],
                    int(row["world_index"]),
                )
                global_frames.append(
                    to_tensor(frame, self.video_size)
                )
                roi = crop_gaze(
                    frame,
                    float(row["norm_pos_x"]),
                    float(row["norm_pos_y"]),
                    self.roi_size,
                    self.gaze_y_origin,
                )
                local_frames.append(
                    to_tensor(roi, self.video_size)
                )

            sample["gaze"] = gaze
            sample["global_video"] = torch.stack(global_frames)
            sample["local_video"] = torch.stack(local_frames)

        return sample
