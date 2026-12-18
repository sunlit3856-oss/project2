# Video-based Motion Feedback for Training (EF1003 Data Literacy Foundation_Project02)

Compares a trainee's dance with the reference choreography from a single video,
using pose estimation (Ultralytics YOLO Pose + ByteTrack) and joint-angle analysis.

Input video: two dancers side by side. Left is reference, and right is trainee.

# Research questions
1. Which body parts deviate most from the reference?
2. Which sections of the song are hardest to match?
3. Is the trainee early or late, and by how much?

# Folder structure
```
run_all.py              one-click runner (settings at the top)
extract_keypoints.py    step 1: video -> raw keypoints (data collection)
analyze_sync.py         steps 2-5: cleaning, joint angles, analysis, figures, feedback report
requirements.txt        Python packages
data/raw/               input video (practice.mp4; large videos are shared by external link)
data/processed/         keypoints_raw.csv (raw keypoint data) + skeleton video
results/                processed data, analysis tables, figures, feedback report
```

# Setup
```
pip install -r requirements.txt
```
The YOLO pose weights (`yolo11n-pose.pt`) download automatically on the first run.

# Run
1. Put the video in `data/raw/` as `practice.mp4` (or change `VIDEO_FILE` in `run_all.py`).
2. Run `python run_all.py` (or press Run in an IDE).

# Outputs
`data/processed/keypoints_raw.csv` : raw keypoints (before cleaning) 
`data/processed/keypoints_raw.annotated.mp4` : video with skeletons (created by run_all.py; large, not included) 
`data/processed/skeleton_video.mp4` : smaller H.264 copy of the skeleton video (included) 
`results/joint_angles_clean.csv` : processed data: cleaned joint angles 
`results/sync_by_section.csv` : score, per-joint deviation and movement speed per section 
`results/timing_lags.csv` : lag per joint and pooled (`ALL`), with correlation 
`results/feedback_report.txt` : practical feedback for the trainee 
`results/fig0_cleaning_before_after.png` : effect of cleaning 
`results/fig1_joint_mean_deviation.png` : Q1. mean deviation per joint, arms vs. legs 
`results/fig2_sync_by_section.png` : Q2. score per 2-s section 
`results/fig3_dancer_lag.png` : Q3. timing lag (all joints pooled) 

# Data
- Input: `data/raw/practice.mp4`, 38.5 s, 1920x1080, 30 fps, 1,155 frames. Two grade-evaluation clips of the
  same choreography edited side by side (left: grade A trainee = reference, right: grade F trainee = evaluated).
- Source: [paste the YouTube link here]
- Skeleton video: `data/processed/skeleton_video.mp4` (H.264 copy of `keypoints_raw.annotated.mp4`, which run_all.py creates)

# Limitations
- 2D angles change with camera viewpoint; turns and side views distort them.
- Occlusion (arms crossing the body) makes keypoints jump.
- Tracking IDs can swap when people overlap.
- The score scale (60 deg = 0 points) is a design choice, not a standard.
- Lag in an edited side-by-side video may partly reflect editing, not dancing.
