"""OpenCap 10 m shuttle-run joint-angle analysis.

Upload two OpenCap session ZIPs in Google Colab (S_M_* = MOTIVIA,
S_S_* = Regular), or set ZIP_FILES when running locally.

Outputs only three PDFs (ankle, knee, hip). Each PDF contains the starting
phase and change-of-direction phase, with condition mean curves +/- 1 SD.
"""

from __future__ import annotations

import io
import re
import zipfile
import tempfile
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt, find_peaks

# =============================================================================
# USER SETTINGS
# =============================================================================

# When running locally, put the two ZIP paths here, for example:
# ZIP_FILES = [r"C:\data\regular.zip", r"C:\data\motivia.zip"]
# In Google Colab, leave this empty and the script will open an upload dialog.
ZIP_FILES: list[str] = []

OUTPUT_DIR = Path("joint_angle_results")
TOP_N_TRIALS = 5

# The sample OpenCap files in the supplied GitHub repository use Y as vertical.
VERTICAL_AXIS = "Y"
ANALYSIS_SIDE = "r"  # right side, because right-foot support is designated at COD

FILTER_ORDER = 4
LOWPASS_CUTOFF_HZ = 6.0

# Kinematic step-event detection settings (may need adjustment after checking data).
START_SPEED_THRESHOLD_M_S = 0.15
START_SUSTAIN_S = 0.10
MIN_STEP_DISTANCE_S = 0.25
STEP_PROMINENCE_M = 0.05
TURN_SUPPORT_TOLERANCE_S = 0.80

# 101 points for every normalized phase.
N_NORMALIZED_POINTS = 101

CONDITIONS = {
    "S_M_": "MOTIVIA Socks",
    "S_S_": "Regular Socks",
}
JOINTS = {
    "ankle": ("ankle_angle", "Ankle joint"),
    "knee": ("knee_angle", "Knee joint"),
    "hip": ("hip_flexion", "Hip joint"),
}
PHASES = ("Starting phase", "Change-of-direction phase")
COLORS = {
    "MOTIVIA Socks": "#D97706",
    "Regular Socks": "#2563EB",
}

# =============================================================================
# ZIP / FILE READING
# =============================================================================


def get_zip_files() -> list[Path]:
    """Get ZIP files from Colab upload, or from ZIP_FILES when running locally."""
    if ZIP_FILES:
        paths = [Path(p) for p in ZIP_FILES]
    else:
        try:
            from google.colab import files  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "ZIP_FILES is empty. Set ZIP_FILES to the two OpenCap ZIP paths, "
                "or run this script in Google Colab to upload them."
            ) from exc
        uploaded = files.upload()
        paths = []
        for name, content in uploaded.items():
            path = Path(name).name
            Path(path).write_bytes(content)
            if path.lower().endswith(".zip"):
                paths.append(Path(path))

    paths = [p for p in paths if p.suffix.lower() == ".zip" and p.exists()]
    if len(paths) < 2:
        raise RuntimeError(
            f"Two OpenCap ZIP files are required; found {len(paths)}. "
            "Upload both the MOTIVIA and Regular Socks sessions together."
        )
    return paths


def safe_extract(zip_path: Path, destination: Path) -> None:
    """Extract ZIP entries without allowing paths to escape the destination."""
    with zipfile.ZipFile(zip_path) as zf:
        root = destination.resolve()
        for info in zf.infolist():
            target = (destination / info.filename).resolve()
            if target != root and root not in target.parents:
                continue
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info) as src, target.open("wb") as dst:
                    dst.write(src.read())


def collect_trial_files(root: Path) -> dict[str, dict[str, Path]]:
    """Pair each trial's .trc and .mot by filename stem."""
    candidates: dict[str, dict[str, list[Path]]] = defaultdict(lambda: {"trc": [], "mot": []})
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        if suffix in (".trc", ".mot"):
            candidates[path.stem][suffix[1:]].append(path)

    paired: dict[str, dict[str, Path]] = {}
    for stem, kinds in candidates.items():
        # Only accept the two naming prefixes supplied for this experiment.
        upper = stem.upper()
        if not (upper.startswith("S_M_") or upper.startswith("S_S_")):
            continue
        # Failed trials are excluded even if their files are present.
        if re.search(r"_fail$", stem, flags=re.IGNORECASE):
            continue
        trcs, mots = kinds["trc"], kinds["mot"]
        if not trcs or not mots:
            print(f"[EXCLUDED] {stem}: matching .trc or .mot file is missing")
            continue
        # Prefer post-augmentation data if a duplicate pair is present.
        trcs = sorted(trcs, key=lambda p: ("preaugmentation" in str(p).lower(), len(str(p))))
        mots = sorted(mots, key=lambda p: ("preaugmentation" in str(p).lower(), len(str(p))))
        if len(trcs) > 1 and ("preaugmentation" not in str(trcs[0]).lower()) and (
            "preaugmentation" not in str(trcs[1]).lower()
        ):
            raise RuntimeError(f"Multiple possible .trc files for {stem}: {trcs}")
        if len(mots) > 1 and ("preaugmentation" not in str(mots[0]).lower()) and (
            "preaugmentation" not in str(mots[1]).lower()
        ):
            raise RuntimeError(f"Multiple possible .mot files for {stem}: {mots}")
        paired[stem] = {"trc": trcs[0], "mot": mots[0]}
    return paired


def read_mot(path: Path) -> tuple[pd.DataFrame, dict[str, str]]:
    """Read an OpenSim .mot file, including its endheader metadata."""
    lines = path.read_text(encoding="utf-8-sig", errors="replace").splitlines()
    end_idx = next((i for i, line in enumerate(lines) if line.strip().lower() == "endheader"), None)
    if end_idx is None:
        raise ValueError(".mot file has no endheader line")

    metadata: dict[str, str] = {}
    for line in lines[:end_idx]:
        if "=" in line:
            key, value = line.split("=", 1)
            metadata[key.strip().lower()] = value.strip()

    data_text = "\n".join(lines[end_idx + 1 :])
    df = pd.read_csv(io.StringIO(data_text), sep=r"\s+", engine="python")
    df.columns = [str(c).strip() for c in df.columns]
    if "time" not in df.columns:
        raise ValueError(".mot file has no time column")

    if "nrows" in metadata and len(df) != int(metadata["nrows"]):
        raise ValueError(".mot row count does not match the header")
    if "ncolumns" in metadata and len(df.columns) != int(metadata["ncolumns"]):
        raise ValueError(".mot column count does not match the header")

    unit = metadata.get("indegrees", "").lower()
    if unit not in ("yes", "no"):
        raise ValueError(".mot file does not specify inDegrees=yes/no")
    angle_cols = [f"{base}_{ANALYSIS_SIDE}" for base, _ in JOINTS.values()]
    missing = [c for c in angle_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Required joint-angle columns are missing: {missing}")
    if unit == "no":
        df[angle_cols] = np.rad2deg(df[angle_cols].astype(float))
    return df, metadata


def read_trc(path: Path) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Read marker coordinates from an OpenCap .trc file."""
    lines = path.read_text(encoding="utf-8-sig", errors="replace").splitlines()
    header_idx = next(
        (i for i, line in enumerate(lines) if line.strip().lower().startswith("frame#")), None
    )
    if header_idx is None or header_idx < 2 or header_idx + 2 >= len(lines):
        raise ValueError("Could not identify the marker/header rows in the .trc file")

    header_cells = [cell.strip() for cell in lines[header_idx].split("\t")]
    marker_names = [name for name in header_cells[2:] if name]
    if not marker_names:
        raise ValueError("No marker names found in the .trc header")

    # Read units from the standard TRC metadata rows.
    metadata_keys = [x.strip() for x in lines[header_idx - 2].split("\t")]
    metadata_values = [x.strip() for x in lines[header_idx - 1].split("\t")]
    trc_meta = dict(zip(metadata_keys, metadata_values))
    units = trc_meta.get("Units", "m").lower()
    scale = {"m": 1.0, "mm": 0.001, "cm": 0.01}.get(units)
    if scale is None:
        raise ValueError(f"Unsupported TRC units: {units}")

    n_columns = 2 + 3 * len(marker_names)
    rows: list[list[float]] = []
    for line in lines[header_idx + 2 :]:
        if not line.strip():
            continue
        cells = line.rstrip("\r\n").split("\t")
        values: list[float] = []
        for cell in cells:
            token = cell.strip()
            if token == "":
                values.append(np.nan)
            else:
                try:
                    values.append(float(token))
                except ValueError:
                    values.append(np.nan)
        if len(values) < 2:
            continue
        values = (values + [np.nan] * n_columns)[:n_columns]
        if np.isfinite(values[0]) and np.isfinite(values[1]):
            rows.append(values)

    if not rows:
        raise ValueError("No numeric marker rows found in the .trc file")
    arr = np.asarray(rows, dtype=float)
    frame = arr[:, 0].astype(int)
    time = arr[:, 1]
    if len(time) < 10 or np.any(np.diff(time) <= 0):
        raise ValueError("TRC time values are too short or not strictly increasing")

    markers: dict[str, np.ndarray] = {}
    for i, name in enumerate(marker_names):
        start = 2 + i * 3
        markers[name] = arr[:, start : start + 3] * scale
    return frame, time, markers

# =============================================================================
# FILTERING AND EVENT DETECTION
# =============================================================================


def sampling_rate(time: np.ndarray, label: str) -> float:
    dt = np.diff(time)
    if len(dt) == 0 or np.any(dt <= 0):
        raise ValueError(f"Invalid time sequence in {label}")
    median_dt = float(np.median(dt))
    if np.max(np.abs(dt - median_dt)) > 0.02 * median_dt:
        raise ValueError(f"{label} timestamps are not evenly spaced enough for filtering")
    return 1.0 / median_dt


def lowpass(values: np.ndarray, fs: float, cutoff: float = LOWPASS_CUTOFF_HZ) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Required signal contains missing or non-finite values")
    if cutoff >= fs / 2:
        raise ValueError(f"Sampling rate {fs:.2f} Hz is too low for a {cutoff:.1f} Hz cutoff")
    sos = butter(FILTER_ORDER, cutoff, btype="low", fs=fs, output="sos")
    return sosfiltfilt(sos, values, axis=0)


def fill_short_gaps(values: np.ndarray, max_gap_frames: int = 5) -> np.ndarray:
    """Interpolate only very short internal marker gaps; longer gaps remain invalid."""
    out = np.asarray(values, dtype=float).copy()
    for col in range(out.shape[1]):
        x = out[:, col]
        bad = ~np.isfinite(x)
        if not bad.any():
            continue
        indices = np.flatnonzero(bad)
        groups = np.split(indices, np.where(np.diff(indices) > 1)[0] + 1)
        for group in groups:
            if (
                len(group) <= max_gap_frames
                and group[0] > 0
                and group[-1] < len(x) - 1
                and np.isfinite(x[group[0] - 1])
                and np.isfinite(x[group[-1] + 1])
            ):
                x[group] = np.interp(
                    group,
                    [group[0] - 1, group[-1] + 1],
                    [x[group[0] - 1], x[group[-1] + 1]],
                )
        out[:, col] = x
    return out


def first_sustained_true(mask: np.ndarray, count: int) -> int | None:
    if count < 1 or len(mask) < count:
        return None
    run = np.convolve(mask.astype(int), np.ones(count, dtype=int), mode="valid")
    hits = np.flatnonzero(run == count)
    return int(hits[0]) if len(hits) else None


def detect_step_events(
    time: np.ndarray,
    projected: np.ndarray,
    markers: dict[str, np.ndarray],
    turn_idx: int,
    initial_direction: float,
    fs: float,
) -> list[dict[str, float | str]]:
    """Estimate alternating foot contacts using heel-minus-hip AP peaks.

    This adapts the heel-to-hip peak method in the reference gait notebook.
    Direction is reversed after the detected turn.
    """
    events: list[dict[str, float | str]] = []
    n = len(time)
    min_distance = max(1, int(round(MIN_STEP_DISTANCE_S * fs)))
    split_ranges = [
        (0, turn_idx + 1, initial_direction),
        (turn_idx, n, -initial_direction),
    ]

    for start, end, direction in split_ranges:
        if end - start < min_distance * 2:
            continue
        for side in ("R", "L"):
            heel_name = f"{side}Heel"
            hip_name = f"{side}Hip"
            if heel_name not in markers or hip_name not in markers:
                raise ValueError(f"TRC is missing {heel_name} or {hip_name}")
            heel_ap = markers[heel_name][start:end] @ AP_VECTOR
            hip_ap = markers[hip_name][start:end] @ AP_VECTOR
            relative = lowpass((heel_ap - hip_ap) * direction, fs, cutoff=6.0)
            peaks, props = find_peaks(
                relative,
                distance=min_distance,
                prominence=STEP_PROMINENCE_M,
            )
            for peak, prominence in zip(peaks, props.get("prominences", [])):
                idx = start + int(peak)
                events.append(
                    {
                        "time": float(time[idx]),
                        "side": side,
                        "prominence": float(prominence),
                    }
                )

    # Remove near-duplicate detections from overlapping pre-/post-turn windows.
    events.sort(key=lambda x: float(x["time"]))
    deduplicated: list[dict[str, float | str]] = []
    for event in events:
        if deduplicated and abs(float(event["time"]) - float(deduplicated[-1]["time"])) < 0.12:
            if float(event["prominence"]) > float(deduplicated[-1]["prominence"]):
                deduplicated[-1] = event
        else:
            deduplicated.append(event)

    # Two consecutive detections from the same foot in a short interval are
    # treated as a duplicate candidate; retain the more prominent one.
    cleaned: list[dict[str, float | str]] = []
    for event in deduplicated:
        if (
            cleaned
            and event["side"] == cleaned[-1]["side"]
            and float(event["time"]) - float(cleaned[-1]["time"]) < 0.55
        ):
            if float(event["prominence"]) > float(cleaned[-1]["prominence"]):
                cleaned[-1] = event
        else:
            cleaned.append(event)
    return cleaned


# Module-level AP vector is set for each trial before step detection.
AP_VECTOR = np.array([1.0, 0.0, 0.0])


def find_phase_events(
    trc_time: np.ndarray,
    markers: dict[str, np.ndarray],
    fs: float,
) -> tuple[float, float, float, float]:
    """Return start time, start-phase end, COD start, COD end."""
    global AP_VECTOR
    if "midHip" not in markers:
        raise ValueError("TRC is missing the midHip marker")

    vertical_idx = {"X": 0, "Y": 1, "Z": 2}[VERTICAL_AXIS.upper()]
    horizontal_idx = [i for i in range(3) if i != vertical_idx]
    pelvis_horizontal = markers["midHip"][:, horizontal_idx]

    # Determine the dominant horizontal travel axis from pelvis marker motion.
    centered = pelvis_horizontal - np.mean(pelvis_horizontal, axis=0)
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    vector_2d = vh[0]
    AP_VECTOR = np.zeros(3)
    AP_VECTOR[horizontal_idx] = vector_2d

    projected = markers["midHip"] @ AP_VECTOR
    projected_speed = np.gradient(projected, trc_time)
    projected_speed = lowpass(projected_speed, fs, cutoff=1.5)
    peak_speed = float(np.nanmax(np.abs(projected_speed)))
    if peak_speed < START_SPEED_THRESHOLD_M_S:
        raise ValueError("Pelvis movement is too small to identify a shuttle run")

    threshold = max(START_SPEED_THRESHOLD_M_S, 0.10 * peak_speed)
    sustain_frames = max(2, int(round(START_SUSTAIN_S * fs)))
    start_idx = first_sustained_true(np.abs(projected_speed) > threshold, sustain_frames)
    if start_idx is None:
        raise ValueError("Could not detect the start of movement")

    lookahead = min(len(trc_time), start_idx + max(3, int(round(0.4 * fs))))
    initial_speed = float(np.nanmedian(projected_speed[start_idx:lookahead]))
    if abs(initial_speed) < 1e-6:
        raise ValueError("Could not determine the initial running direction")
    initial_direction = float(np.sign(initial_speed))

    progress = initial_direction * (projected - projected[start_idx])
    # Turn point: maximum forward pelvis displacement in the initial direction.
    turn_idx = start_idx + int(np.argmax(progress[start_idx:]))
    if turn_idx - start_idx < int(0.35 * fs) or len(trc_time) - turn_idx < int(0.35 * fs):
        raise ValueError("The pelvis trajectory does not show a clear mid-trial turn")
    post_start = min(len(progress) - 1, turn_idx + int(0.20 * fs))
    if post_start >= len(progress) or progress[turn_idx] - np.nanmin(progress[post_start:]) < 0.20:
        raise ValueError("No clear return movement was detected after the turn")

    events = detect_step_events(
        trc_time, projected, markers, turn_idx, initial_direction, fs
    )
    if len(events) < 2:
        raise ValueError("Fewer than two step events were detected")

    start_time = float(trc_time[start_idx])
    after_start = [e for e in events if float(e["time"]) > start_time]
    if len(after_start) < 2:
        raise ValueError("Fewer than two steps were completed in the starting phase")
    start_end = float(after_start[1]["time"])

    turn_time = float(trc_time[turn_idx])
    near_turn = [e for e in events if abs(float(e["time"]) - turn_time) <= TURN_SUPPORT_TOLERANCE_S]
    if not near_turn:
        raise ValueError("No foot-support candidate was detected near the direction change")
    designated_support = min(near_turn, key=lambda e: abs(float(e["time"]) - turn_time))
    if designated_support["side"] != "R":
        raise ValueError("The nearest direction-change support candidate was not the right foot")

    event_index = events.index(designated_support)
    if event_index < 4:
        raise ValueError("Fewer than four steps were detected before the right-foot COD support")
    if event_index + 3 >= len(events):
        raise ValueError("Fewer than three steps were detected after the right-foot COD support")

    cod_start = float(events[event_index - 4]["time"])
    cod_end = float(events[event_index + 3]["time"])
    if not (cod_start < turn_time < cod_end):
        raise ValueError("The detected change-of-direction window does not contain the turn")
    if not (start_time < start_end < cod_start < cod_end):
        raise ValueError("The starting and COD phase boundaries are not in the expected order")
    return start_time, start_end, cod_start, cod_end

# =============================================================================
# TRIAL ANALYSIS AND RANKING
# =============================================================================


def analyze_trial(trial: str, files: dict[str, Path]) -> dict[str, object]:
    frame, trc_time, raw_markers = read_trc(files["trc"])
    trc_fs = sampling_rate(trc_time, f"{trial} TRC")

    required_markers = ["midHip", "RHip", "LHip", "RHeel", "LHeel"]
    for name in required_markers:
        if name not in raw_markers:
            raise ValueError(f"TRC is missing required marker {name}")

    # Check every marker in the TRC, not only the markers used for step detection.
    # A remaining missing marker can indicate tracking loss or a body part outside view.
    markers: dict[str, np.ndarray] = {}
    for name, raw_values in raw_markers.items():
        arr = fill_short_gaps(raw_values)
        if not np.isfinite(arr).all():
            raise ValueError(
                f"Incomplete 3D marker tracking: {name} (possible tracking loss / out-of-view body part)"
            )
        markers[name] = lowpass(arr, trc_fs)

    start_time, start_end, cod_start, cod_end = find_phase_events(
        trc_time, markers, trc_fs
    )

    mot, _ = read_mot(files["mot"])
    mot_time = mot["time"].to_numpy(dtype=float)
    mot_fs = sampling_rate(mot_time, f"{trial} MOT")
    angle_columns = [f"{base}_{ANALYSIS_SIDE}" for base, _ in JOINTS.values()]
    angle_data: dict[str, np.ndarray] = {}
    for column in angle_columns:
        values = mot[column].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"Invalid 3D joint-angle data in {column}")
        angle_data[column] = lowpass(values, mot_fs)

    phase_bounds = [(start_time, start_end), (cod_start, cod_end)]
    curves = np.empty((2, len(JOINTS), N_NORMALIZED_POINTS), dtype=float)
    percent = np.linspace(0.0, 100.0, N_NORMALIZED_POINTS)
    for p_idx, (left, right) in enumerate(phase_bounds):
        if left < mot_time[0] or right > mot_time[-1] or right <= left:
            raise ValueError("A normalized phase is outside the MOT recording time range")
        target_time = np.linspace(left, right, N_NORMALIZED_POINTS)
        for j_idx, (base, _) in enumerate(JOINTS.values()):
            column = f"{base}_{ANALYSIS_SIDE}"
            curves[p_idx, j_idx] = np.interp(target_time, mot_time, angle_data[column])

    return {
        "trial": trial,
        "condition": "MOTIVIA Socks" if trial.upper().startswith("S_M_") else "Regular Socks",
        "curves": curves,
        "percent": percent,
    }


def add_representativeness_scores(items: list[dict[str, object]]) -> None:
    """Score trials by distance from their condition's median curve.

    Lower = more representative/consistent with the condition's other trials.
    This is not a standalone biomechanical stability measure.
    """
    if not items:
        return
    stack = np.stack([np.asarray(item["curves"]) for item in items], axis=0)
    if len(items) == 1:
        items[0]["score"] = 0.0
        return
    center = np.median(stack, axis=0)
    spread = np.std(stack, axis=0, ddof=1)
    spread_scale = np.mean(spread, axis=-1, keepdims=True)
    spread_scale = np.where(spread_scale < 1e-6, 1.0, spread_scale)
    for i, item in enumerate(items):
        z = (stack[i] - center) / spread_scale
        item["score"] = float(np.sqrt(np.mean(z ** 2)))


def select_top_trials(items: list[dict[str, object]]) -> list[dict[str, object]]:
    add_representativeness_scores(items)
    return sorted(items, key=lambda item: float(item["score"]))[:TOP_N_TRIALS]

# =============================================================================
# PLOTTING
# =============================================================================


def create_joint_pdf(joint_key: str, selected: dict[str, list[dict[str, object]]]) -> Path:
    base, title = JOINTS[joint_key]
    joint_index = list(JOINTS.keys()).index(joint_key)
    x = np.linspace(0.0, 100.0, N_NORMALIZED_POINTS)

    fig, axes = plt.subplots(2, 1, figsize=(8.5, 9.0), sharex=True)
    fig.suptitle(f"{title}: MOTIVIA Socks vs Regular Socks", fontsize=14, fontweight="bold")

    for phase_idx, ax in enumerate(axes):
        for condition in ("Regular Socks", "MOTIVIA Socks"):
            trials = selected.get(condition, [])
            if not trials:
                continue
            curves = np.stack(
                [np.asarray(item["curves"])[phase_idx, joint_index, :] for item in trials],
                axis=0,
            )
            mean = np.mean(curves, axis=0)
            sd = np.std(curves, axis=0, ddof=1) if len(curves) >= 2 else np.zeros_like(mean)
            color = COLORS[condition]
            ax.plot(x, mean, color=color, linewidth=2.2, label=f"{condition} (n={len(trials)})")
            if len(curves) >= 2:
                ax.fill_between(x, mean - sd, mean + sd, color=color, alpha=0.20, linewidth=0)

        ax.set_xlim(0, 100)
        ax.set_xticks(np.arange(0, 101, 20))
        ax.set_ylabel("Joint angle (°)")
        ax.grid(True, alpha=0.25)
        ax.set_title(PHASES[phase_idx], loc="left", fontsize=11, fontweight="bold")
        ax.legend(loc="best", frameon=False)

    axes[-1].set_xlabel("Normalized time (%)")
    fig.text(
        0.5,
        0.012,
        "Lines: mean joint angle; shaded area: ±1 SD across the selected trials. "
        "Top trials were selected by within-condition curve representativeness.",
        ha="center",
        fontsize=8,
        color="#555555",
    )
    fig.tight_layout(rect=(0, 0.035, 1, 0.95))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / f"{joint_key}_joint_angle.pdf"
    fig.savefig(output_path, format="pdf", bbox_inches="tight")
    plt.close(fig)
    return output_path

# =============================================================================
# MAIN
# =============================================================================


def main() -> None:
    zip_paths = get_zip_files()
    print("\nUploaded ZIP files:")
    for path in zip_paths:
        print(f" - {path.name}")

    with tempfile.TemporaryDirectory(prefix="opencap_shuttle_") as tmp:
        extracted_root = Path(tmp)
        for i, zip_path in enumerate(zip_paths):
            safe_extract(zip_path, extracted_root / f"session_{i + 1}")

        trial_files = collect_trial_files(extracted_root)
        if not trial_files:
            raise RuntimeError(
                "No valid S_M_*/S_S_* trial pairs were found. Check that the ZIPs contain "
                "matching MarkerData/*.trc and OpenSimData/Kinematics/*.mot files."
            )

        print(f"\nPaired trials found: {len(trial_files)}")
        valid_by_condition: dict[str, list[dict[str, object]]] = {
            "MOTIVIA Socks": [],
            "Regular Socks": [],
        }
        for trial, file_pair in sorted(trial_files.items()):
            try:
                result = analyze_trial(trial, file_pair)
                valid_by_condition[str(result["condition"])].append(result)
                print(f"[VALID] {trial}")
            except Exception as error:
                print(f"[EXCLUDED] {trial}: {error}")

        selected: dict[str, list[dict[str, object]]] = {}
        print("\nSelected trials (lowest curve-deviation score first):")
        for condition, items in valid_by_condition.items():
            if not items:
                print(f" - {condition}: no valid trials")
                selected[condition] = []
                continue
            chosen = select_top_trials(items)
            selected[condition] = chosen
            print(f" - {condition}: {len(chosen)} trial(s)")
            for rank, item in enumerate(chosen, start=1):
                print(f"    {rank}. {item['trial']}  score={float(item['score']):.4f}")

        if not any(selected.values()):
            raise RuntimeError("No valid trials remained after quality checks; no PDFs were created.")
        if any(not selected.get(condition) for condition in ("MOTIVIA Socks", "Regular Socks")):
            raise RuntimeError(
                "At least one valid trial from each condition is required to make a condition comparison. "
                "Check the exclusion messages above and the input ZIP files."
            )

        pdf_paths = [create_joint_pdf(key, selected) for key in JOINTS]
        print("\nPDF files created:")
        for path in pdf_paths:
            print(f" - {path.resolve()}")

        try:
            from google.colab import files  # type: ignore
            for path in pdf_paths:
                files.download(str(path))
        except ImportError:
            pass


if __name__ == "__main__":
    main()
