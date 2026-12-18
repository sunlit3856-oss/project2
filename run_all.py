

import os
import subprocess
import sys
from pathlib import Path

# setting
VIDEO_FILE = "data/raw/practice.mp4"   
NUM_DANCERS = 2                  
REFERENCE_DANCER = 1             
SECTION_SECONDS = 2.0           
SAVE_SKELETON_VIDEO = True       
RESULTS_FOLDER = "results"

# Work inside the folder of this file so that relative paths always work
PROJECT_FOLDER = Path(__file__).resolve().parent
os.chdir(PROJECT_FOLDER)


def install_missing_packages():
    try:
        import cv2, lap, matplotlib, numpy, pandas, ultralytics  # noqa: F401
    except ImportError:
        print("[setup] installing required packages (first run only)...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])


if __name__ == "__main__":
    install_missing_packages()

    from analyze_sync import run_analysis
    from extract_keypoints import extract_keypoints

    if not Path(VIDEO_FILE).exists():
        sys.exit(f"[error] video not found: {PROJECT_FOLDER / VIDEO_FILE}")

    keypoint_csv = Path("data/processed") / "keypoints_raw.csv"   

    # video to raw keypoints
    extract_keypoints(VIDEO_FILE, keypoint_csv, "yolo11n-pose.pt", SAVE_SKELETON_VIDEO)

    # cleaning -> joint angles -> sync analysis -> figures
    run_analysis(keypoint_csv, RESULTS_FOLDER, num_dancers=NUM_DANCERS,
                 window_seconds=SECTION_SECONDS, reference_dancer=REFERENCE_DANCER)

