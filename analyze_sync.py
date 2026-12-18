

import argparse
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save figures to files without opening windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

NUM_KEYPOINTS = 17

# nanmean over frames where nobody is visible returns NaN on purpose; hide the noisy warning
warnings.filterwarnings("ignore", message="Mean of empty slice")

# Each joint angle is measured at the middle keypoint of a (point A, vertex, point B) triple.
# Indices follow the COCO keypoint order used by YOLO Pose:
# 5/6 shoulders, 7/8 elbows, 9/10 wrists, 11/12 hips, 13/14 knees, 15/16 ankles (left/right)
JOINT_TRIPLES = {
    "left_elbow":     (5, 7, 9),
    "right_elbow":    (6, 8, 10),
    "left_shoulder":  (11, 5, 7),
    "right_shoulder": (12, 6, 8),
    "left_hip":       (5, 11, 13),
    "right_hip":      (6, 12, 14),
    "left_knee":      (11, 13, 15),
    "right_knee":     (12, 14, 16),
}

# A deviation of this many degrees (or more) from the target (reference dancer, or group mean in group mode)
# counts as "not synchronized at all" (score 0).
MAX_DEVIATION_FOR_SCORE = 60.0


# data cleaning
def load_keypoints(csv_path, num_dancers):

    keypoint_table = pd.read_csv(csv_path)  # load the CSV as a table
    frames_per_dancer = keypoint_table["dancer_id"].value_counts()  # how many frames each tracked ID appears in
    print("[info] frames per tracked ID:\n" + frames_per_dancer.to_string())

    if num_dancers is None:
        # keep IDs seen in at least half of the frames
        total_frames = keypoint_table["frame"].nunique()
        kept_ids = frames_per_dancer[frames_per_dancer >= 0.5 * total_frames].index
    else:
        kept_ids = frames_per_dancer.index[:num_dancers]  # keep the N most visible IDs

    # Sort the kept dancers left-to-right by average hip x position so that
    # "Dancer 1" is always the leftmost one in the video.
    kept_table = keypoint_table[keypoint_table["dancer_id"].isin(kept_ids)]  # drop rows of other IDs
    mean_hip_x = kept_table.groupby("dancer_id")[["kp11_x", "kp12_x"]].mean().mean(axis=1)  # average horizontal position of each dancer
    ordered_ids = mean_hip_x.sort_values().index.tolist()  # sort left to right
    if len(ordered_ids) < 2:
        raise SystemExit("[error] fewer than 2 dancers were tracked. Check the video or pass --num-dancers.")
    print(f"[info] kept dancer IDs (left to right): {ordered_ids}")
    return kept_table, ordered_ids


def to_array(keypoint_table, dancer_ids):
  
    first_frame, last_frame = keypoint_table["frame"].min(), keypoint_table["frame"].max()
    frame_numbers = np.arange(first_frame, last_frame + 1)  # every frame, with no gaps
    keypoint_array = np.full((len(frame_numbers), len(dancer_ids), NUM_KEYPOINTS, 3), np.nan)  # empty box filled with NaN

    value_columns = [f"kp{k}_{field}" for k in range(NUM_KEYPOINTS) for field in ("x", "y", "conf")]  # the 51 keypoint columns
    for dancer_position, dancer_id in enumerate(dancer_ids):
        dancer_rows = keypoint_table[keypoint_table["dancer_id"] == dancer_id]  # this dancer's rows only
        # one row per frame; missing frames -> NaN
        dancer_rows = dancer_rows.drop_duplicates("frame").set_index("frame").reindex(frame_numbers)
        keypoint_array[:, dancer_position] = dancer_rows[value_columns].to_numpy().reshape(-1, NUM_KEYPOINTS, 3)  # put into the box

    frame_times = keypoint_table.drop_duplicates("frame").set_index("frame")["time_sec"].reindex(frame_numbers)
    frame_times = frame_times.interpolate().to_numpy()  # fill missing times
    return keypoint_array, frame_times


def clean_keypoints(keypoint_array, confidence_threshold, max_gap_frames, smoothing_frames):

    xy_array = keypoint_array[..., :2].copy()  # x, y only (copy keeps the raw data intact)
    confidence = keypoint_array[..., 2]  # confidence only
    low_confidence_mask = confidence < confidence_threshold  # True = unreliable point
    xy_array[low_confidence_mask] = np.nan  # erase unreliable points
    removed_ratio = np.mean(low_confidence_mask | np.isnan(confidence))
    print(f"[clean] {removed_ratio * 100:.1f}% of keypoints missing or below confidence {confidence_threshold}")

    num_frames = xy_array.shape[0]
    flat_signals = pd.DataFrame(xy_array.reshape(num_frames, -1))  # one column per dancer/keypoint/coordinate
    flat_signals = flat_signals.interpolate(limit=max_gap_frames, limit_area="inside")  # fill short gaps
    flat_signals = flat_signals.rolling(smoothing_frames, center=True, min_periods=1).median()  # 3. smooth jitter
    return flat_signals.to_numpy().reshape(xy_array.shape)  # back to (frames, dancers, 17, 2)


# joint angles
def joint_angle_degrees(point_a, vertex, point_b):
    vector_ba = point_a - vertex  # arrow from vertex to A
    vector_bc = point_b - vertex  
    dot_product = np.sum(vector_ba * vector_bc, axis=-1)  
    norms = np.linalg.norm(vector_ba, axis=-1) * np.linalg.norm(vector_bc, axis=-1)  
    with np.errstate(invalid="ignore", divide="ignore"):
        cosine = np.clip(dot_product / norms, -1.0, 1.0)  # clip avoids rounding errors outside [-1, 1]
    return np.degrees(np.arccos(cosine))  


def compute_joint_angles(xy_array):
    angle_list = []
    for index_a, index_vertex, index_b in JOINT_TRIPLES.values():
        angle_list.append(joint_angle_degrees(
            xy_array[:, :, index_a], xy_array[:, :, index_vertex], xy_array[:, :, index_b]))
    return np.stack(angle_list, axis=-1)  # (frames, dancers, 8 joints)


# analysis
def deviation_from_group(joint_angles, reference_position=None):
    if reference_position is None:
        target_angle = np.nanmean(joint_angles, axis=1, keepdims=True)  # group mode: average of all dancers
    else:
        target_angle = joint_angles[:, [reference_position], :]  # trainee mode: the reference dancer
    angle_deviation = np.abs(joint_angles - target_angle)  # absolute angle difference
    if reference_position is not None:
        angle_deviation[:, reference_position, :] = np.nan  # reference is not compared with itself
    # A "group" needs at least 2 dancers. When only one dancer is visible, the
    # deviation would be 0 (= fake perfect sync), so those frames are excluded.
    visible_dancers = np.sum(~np.isnan(joint_angles), axis=1, keepdims=True)  # dancers visible per frame and joint
    angle_deviation[np.broadcast_to(visible_dancers < 2, angle_deviation.shape)] = np.nan
    return angle_deviation


def sync_score_from_deviation(mean_deviation_degrees):
    """Map a mean angle deviation to a 0-100 score (0 deg -> 100, >= 60 deg -> 0)."""
    clipped = np.clip(mean_deviation_degrees, 0, MAX_DEVIATION_FOR_SCORE)  # cap at 60 deg
    return 100.0 * (1.0 - clipped / MAX_DEVIATION_FOR_SCORE)


def sync_by_window(angle_deviation, joint_angles, frame_times, window_seconds):

    window_index = np.floor((frame_times - frame_times[0]) / window_seconds).astype(int)  # section number of each frame
    per_frame_joint_deviation = np.nanmean(angle_deviation, axis=1)  # average over dancers
    frames_per_second = 1.0 / np.median(np.diff(frame_times))  # FPS from the time column
    angular_speed = np.abs(np.diff(joint_angles, axis=0, prepend=np.nan)) * frames_per_second  # deg per second
    per_frame_speed = np.nanmean(angular_speed, axis=(1, 2))  # average over dancers and joints
    window_rows = []
    frames_per_window = window_seconds * frames_per_second
    for window_number in np.unique(window_index):
        in_window = window_index == window_number  # frames in this section
        if in_window.sum() < 0.5 * frames_per_window:
            continue  # skip a final section shorter than half a window (too few frames to judge)
        joint_means = np.nanmean(per_frame_joint_deviation[in_window], axis=0)  # mean deviation per joint
        overall_deviation = np.nanmean(joint_means)  # mean over all joints
        window_rows.append({
            "window": window_number,
            "start_sec": window_number * window_seconds,
            "end_sec": (window_number + 1) * window_seconds,
            "mean_deviation_deg": overall_deviation,
            "sync_score": sync_score_from_deviation(overall_deviation),
            "movement_speed_deg_per_s": np.nanmean(per_frame_speed[in_window]),
            **{f"dev_{joint_name}": joint_means[joint_position]
               for joint_position, joint_name in enumerate(JOINT_TRIPLES)},
        })
    return pd.DataFrame(window_rows)


def lag_correlation_curve(dancer_signal, reference_signal, max_lag_frames):
    def smoothed_velocity(signal):
        return pd.Series(np.diff(signal)).rolling(5, center=True, min_periods=1).mean().to_numpy()

    dancer_velocity = smoothed_velocity(dancer_signal)  # how fast the trainee moves
    reference_velocity = smoothed_velocity(reference_signal)  # how fast the reference moves
    lag_values = np.arange(-max_lag_frames, max_lag_frames + 1)  # shifts to try, e.g. -15..+15 frames
    correlations = np.full(len(lag_values), np.nan)
    for lag_position, lag in enumerate(lag_values):
        if lag >= 0:
            shifted_dancer, shifted_reference = dancer_velocity[lag:], reference_velocity[:len(reference_velocity) - lag]
        else:
            shifted_dancer, shifted_reference = dancer_velocity[:lag], reference_velocity[-lag:]
        valid = ~np.isnan(shifted_dancer) & ~np.isnan(shifted_reference)  # use only frames with both values
        if valid.sum() >= 10:
            correlations[lag_position] = np.corrcoef(shifted_dancer[valid], shifted_reference[valid])[0, 1]
    return lag_values, correlations


def timing_lags(joint_angles, frames_per_second, max_lag_seconds, dancer_labels, reference_position=None):
    num_dancers = joint_angles.shape[1]
    max_lag_frames = int(round(max_lag_seconds * frames_per_second))  # seconds to frames
    lag_rows = []
    for dancer_position in range(num_dancers):
        if dancer_position == reference_position:
            continue  # the reference is not compared with itself
        if reference_position is None:
            other_dancers = [d for d in range(num_dancers) if d != dancer_position]
        else:
            other_dancers = [reference_position]
        joint_curves = []
        for joint_position, joint_name in enumerate(JOINT_TRIPLES):
            reference_signal = np.nanmean(joint_angles[:, other_dancers, joint_position], axis=1)
            lag_values, correlations = lag_correlation_curve(
                joint_angles[:, dancer_position, joint_position], reference_signal, max_lag_frames)
            joint_curves.append(correlations)
            lag_rows.append(_lag_row(dancer_labels[dancer_position], joint_name, lag_values, correlations, frames_per_second))
        # Pooled estimate
        # This is more robust than any single joint because noise in one joint is averaged out.
        pooled_curve = np.nanmean(np.vstack(joint_curves), axis=0)  # average curve of all 8 joints
        lag_rows.append(_lag_row(dancer_labels[dancer_position], "ALL", lag_values, pooled_curve, frames_per_second))
    return pd.DataFrame(lag_rows)


def _lag_row(dancer_label, joint_name, lag_values, correlations, frames_per_second):
    if np.all(np.isnan(correlations)):
        best_lag, best_correlation = 0, np.nan
    else:
        best_position = np.nanargmax(correlations)  # shift with the highest correlation
        best_lag, best_correlation = int(lag_values[best_position]), correlations[best_position]
    return {"dancer": dancer_label, "joint": joint_name, "lag_frames": best_lag,
            "lag_ms": 1000.0 * best_lag / frames_per_second, "correlation": best_correlation}


# visualization
def plot_results(joint_angles, frame_times, angle_deviation, window_table, lag_table, dancer_labels, output_folder):
    """Save one figure per research question (Q1-Q3), as used in the presentation."""
    joint_names = list(JOINT_TRIPLES)

    # Figure 1
    joint_mean_deviation = np.nanmean(angle_deviation, axis=(0, 1))
    is_upper_body = [("elbow" in name) or ("shoulder" in name) for name in joint_names]
    figure, axis = plt.subplots(figsize=(7, 4))
    bars = axis.bar([name.replace("_", "\n") for name in joint_names], joint_mean_deviation,
                    color=["#1f4e9a" if upper else "#b0b0b0" for upper in is_upper_body])
    for bar, value in zip(bars, joint_mean_deviation):
        axis.annotate(f"{value:.0f}°", (bar.get_x() + bar.get_width() / 2, value),
                      xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9)
    axis.set(ylabel="Mean angle deviation (deg)", title="Which joints deviate most? (blue = arms, gray = legs)")
    figure.tight_layout(); figure.savefig(output_folder / "fig1_joint_mean_deviation.png", dpi=200); plt.close(figure)

    # Figure 2
    best_window = window_table["sync_score"].idxmax()
    worst_window = window_table["sync_score"].idxmin()
    bar_colors = ["#b0b0b0"] * len(window_table)
    bar_colors[best_window], bar_colors[worst_window] = "#2a9d8f", "#e76f51"
    figure, axis = plt.subplots(figsize=(12, 4))
    axis.bar(window_table["start_sec"], window_table["sync_score"],
             width=window_table["end_sec"] - window_table["start_sec"], align="edge",
             color=bar_colors, edgecolor="white")
    axis.set(xlabel="Time (s)", ylabel="Sync score (0-100)", ylim=(0, 100),
             title="Synchronization score by section (green = best, red = worst)")
    figure.tight_layout(); figure.savefig(output_folder / "fig2_sync_by_section.png", dpi=200); plt.close(figure)

    # Figure 3 
    pooled_lag = lag_table[lag_table["joint"] == "ALL"].set_index("dancer")["lag_ms"]
    figure, axis = plt.subplots(figsize=(6, 4))
    axis.bar(pooled_lag.index, pooled_lag.values,
             color=["#e76f51" if value > 0 else "#2a9d8f" for value in pooled_lag.values])
    axis.axhline(0, color="black", linewidth=0.8)
    lag_correlations = lag_table[lag_table["joint"] == "ALL"].set_index("dancer")["correlation"]
    largest_lag = max(100.0, float(np.nanmax(np.abs(pooled_lag.values))) * 1.4)
    axis.set_ylim(-largest_lag, largest_lag)  # symmetric axis so "0 ms" is visible as on time
    for bar_position, (dancer_label, lag_ms) in enumerate(pooled_lag.items()):
        axis.annotate(f"{lag_ms:+.0f} ms\n(correlation {lag_correlations[dancer_label]:.2f})",
                      (bar_position, lag_ms), xytext=(0, 8 if lag_ms >= 0 else -30),
                      textcoords="offset points", ha="center", fontsize=10)
    axis.set(ylabel="Lag (ms)", title="Timing (all joints pooled): positive = later")
    figure.tight_layout(); figure.savefig(output_folder / "fig3_dancer_lag.png", dpi=200); plt.close(figure)


def build_feedback_report(angle_deviation, window_table, lag_table, frame_times, window_seconds, dancer_labels):
    joint_names = list(JOINT_TRIPLES)
    window_index = np.floor((frame_times - frame_times[0]) / window_seconds).astype(int)  # section number of each frame
    report_lines = ["AI DANCE COACH - FEEDBACK REPORT", "=" * 40]
    for dancer_position, dancer_label in enumerate(dancer_labels):
        dancer_deviation = angle_deviation[:, dancer_position, :]            # (frames, joints)
        if np.all(np.isnan(dancer_deviation)):
            continue  # the reference dancer is not evaluated
        joint_mean = np.nanmean(dancer_deviation, axis=0)  # mean deviation per joint
        worst_joint = joint_names[int(np.nanargmax(joint_mean))]  # joint to fix first

        # Worst section for this dancer, and the joint that is worst inside that section
        section_scores = {}
        frames_per_window = window_seconds / np.median(np.diff(frame_times))
        for window_number in np.unique(window_index):
            if np.sum(window_index == window_number) < 0.5 * frames_per_window:
                continue  # same rule as sync_by_window: skip a too-short final section
            section_deviation = np.nanmean(dancer_deviation[window_index == window_number])
            if not np.isnan(section_deviation):
                section_scores[window_number] = sync_score_from_deviation(section_deviation)
        worst_window = min(section_scores, key=section_scores.get)  # lowest-scoring section
        worst_window_joint_mean = np.nanmean(dancer_deviation[window_index == worst_window], axis=0)
        worst_window_joint = joint_names[int(np.nanargmax(worst_window_joint_mean))]

        lag_row = lag_table[(lag_table["dancer"] == dancer_label) & (lag_table["joint"] == "ALL")]
        lag_seconds = float(lag_row["lag_ms"].iloc[0]) / 1000 if len(lag_row) else np.nan
        lag_correlation = float(lag_row["correlation"].iloc[0]) if len(lag_row) else np.nan
        if np.isnan(lag_seconds):
            timing_text = "not available"
        else:
            direction = "late" if lag_seconds > 0 else ("early" if lag_seconds < 0 else "on time")
            reliability = "reliable" if lag_correlation >= 0.5 else "low reliability"
            timing_text = f"{abs(lag_seconds):.2f} s {direction} (correlation {lag_correlation:.2f}, {reliability})"

        report_lines += [
            f"Dancer          : {dancer_label}",
            f"Overall score   : {sync_score_from_deviation(np.nanmean(dancer_deviation)):.1f} / 100",
            f"Fix first       : {worst_joint.replace('_', ' ')} (mean deviation {np.nanmax(joint_mean):.1f} deg)",
            f"Hardest section : {worst_window * window_seconds:.0f}-{(worst_window + 1) * window_seconds:.0f} s "
            f"(score {section_scores[worst_window]:.1f}, mostly {worst_window_joint.replace('_', ' ')})",
            f"Timing          : {timing_text}",
            "Practice plan   : 1) drill the hardest section in slow motion, 2) focus on the flagged joint,",
            "                  3) re-film and compare the score next week.",
            "-" * 40,
        ]
    return "\n".join(report_lines) + "\n"


def plot_cleaning_effect(raw_angles, clean_angles, frame_times, dancer_position, dancer_label, output_folder):
    joint_to_plot = list(JOINT_TRIPLES).index("right_elbow")
    figure, axis = plt.subplots(figsize=(12, 4))
    axis.plot(frame_times, raw_angles[:, dancer_position, joint_to_plot], color="#b0b0b0",
              linewidth=1.0, label="Before cleaning (raw keypoints)")
    axis.plot(frame_times, clean_angles[:, dancer_position, joint_to_plot], color="#1f4e9a",
              linewidth=1.5, label="After cleaning")
    axis.set(xlabel="Time (s)", ylabel="Angle (deg)"); axis.set_title(f"Right elbow angle of {dancer_label}: before vs. after cleaning", loc="left")
    axis.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, frameon=False, fontsize=9)  # above the plot, never on the data
    figure.tight_layout(); figure.savefig(output_folder / "fig0_cleaning_before_after.png", dpi=200); plt.close(figure)


def run_analysis(csv_path, output_path="results", num_dancers=None,
                 confidence_threshold=0.5, window_seconds=2.0, max_lag_seconds=0.5, reference_dancer=None):
    """Run cleaning, feature extraction, analysis, and visualization in one call."""
    from types import SimpleNamespace
    arguments = SimpleNamespace(csv=csv_path, out=output_path, num_dancers=num_dancers,
                                conf=confidence_threshold, window=window_seconds, max_lag=max_lag_seconds)

    output_folder = Path(arguments.out)
    output_folder.mkdir(parents=True, exist_ok=True)  # create results folder

    # --- Step 2: load and clean ---
    keypoint_table, dancer_ids = load_keypoints(arguments.csv, arguments.num_dancers)
    keypoint_array, frame_times = to_array(keypoint_table, dancer_ids)
    frames_per_second = 1.0 / np.median(np.diff(frame_times))  # FPS from the time column
    xy_clean = clean_keypoints(keypoint_array, arguments.conf,
                               max_gap_frames=int(frames_per_second / 2), smoothing_frames=5)
    # reference_dancer is 1-based and counted left to right (1 = leftmost); None = group mode
    reference_position = None if reference_dancer is None else reference_dancer - 1
    if reference_position is not None and not 0 <= reference_position < len(dancer_ids):
        raise SystemExit(f"[error] reference dancer {reference_dancer} does not exist ({len(dancer_ids)} dancers found)")
    if reference_position is None:
        dancer_labels = [f"Dancer {position + 1}" for position in range(len(dancer_ids))]
    else:
        dancer_labels, trainee_number = [], 0
        for position in range(len(dancer_ids)):
            if position == reference_position:
                dancer_labels.append("Reference")
            else:
                trainee_number += 1
                dancer_labels.append(f"Trainee {trainee_number}")
    print(f"[info] mode: {'group sync (vs. group mean)' if reference_position is None else 'trainee vs. reference'}")

    # --- Step 3: joint angles (saved as processed data) ---
    joint_angles = compute_joint_angles(xy_clean)  # cleaned keypoints -> joint angles
    angle_rows = []
    for dancer_position, dancer_label in enumerate(dancer_labels):
        dancer_frame = pd.DataFrame(joint_angles[:, dancer_position], columns=list(JOINT_TRIPLES))
        dancer_frame.insert(0, "time_sec", frame_times)
        dancer_frame.insert(1, "dancer", dancer_label)
        angle_rows.append(dancer_frame)
    pd.concat(angle_rows).to_csv(output_folder / "joint_angles_clean.csv", index=False)

    # --- Step 4: analysis ---
    angle_deviation = deviation_from_group(joint_angles, reference_position)  # Q1
    window_table = sync_by_window(angle_deviation, joint_angles, frame_times, arguments.window)  # Q2
    window_table.to_csv(output_folder / "sync_by_section.csv", index=False)
    lag_table = timing_lags(joint_angles, frames_per_second, arguments.max_lag, dancer_labels, reference_position)  # Q3
    lag_table.to_csv(output_folder / "timing_lags.csv", index=False)

    # --- Summary printed for the report ---
    joint_mean_deviation = pd.Series(np.nanmean(angle_deviation, axis=(0, 1)), index=list(JOINT_TRIPLES))
    best_section = window_table.loc[window_table["sync_score"].idxmax()]
    worst_section = window_table.loc[window_table["sync_score"].idxmin()]
    print("\n===== SUMMARY =====")
    print(f"Overall sync score: {sync_score_from_deviation(np.nanmean(angle_deviation)):.1f} / 100")
    print("Q1. Mean deviation per joint (deg):\n" + joint_mean_deviation.round(1).to_string())
    print(f"Q2. Best section : {best_section.start_sec:.0f}-{best_section.end_sec:.0f}s "
          f"(score {best_section.sync_score:.1f})")
    print(f"    Worst section: {worst_section.start_sec:.0f}-{worst_section.end_sec:.0f}s "
          f"(score {worst_section.sync_score:.1f})")
    speed_and_score = window_table.dropna(subset=["sync_score", "movement_speed_deg_per_s"])
    if len(speed_and_score) >= 3:
        speed_sync_r = np.corrcoef(speed_and_score["movement_speed_deg_per_s"], speed_and_score["sync_score"])[0, 1]
        print(f"    Speed vs sync correlation (Pearson r): {speed_sync_r:.2f}  (negative = faster sections are less synchronized)")
    print("Q3. Pooled lag per dancer (ms, + = late; correlation near 0 = unreliable):\n"
          + lag_table[lag_table["joint"] == "ALL"][["dancer", "lag_ms", "correlation"]].round(2).to_string(index=False))

    # --- Practical output: one feedback report per evaluated dancer ---
    report_text = build_feedback_report(angle_deviation, window_table, lag_table, frame_times,
                                        arguments.window, dancer_labels)
    (output_folder / "feedback_report.txt").write_text(report_text)
    print("\n" + report_text)

    # --- Step 5: figures ---
    raw_angles = compute_joint_angles(keypoint_array[..., :2])  # before cleaning, for the comparison figure
    evaluated_position = next((p for p, label in enumerate(dancer_labels) if label != "Reference"), 0)
    plot_cleaning_effect(raw_angles, joint_angles, frame_times, evaluated_position,
                         dancer_labels[evaluated_position], output_folder)
    plot_results(joint_angles, frame_times, angle_deviation, window_table, lag_table, dancer_labels, output_folder)
    print(f"\n[done] results and figures saved in {output_folder}/")
