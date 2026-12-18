
import argparse
import csv
from pathlib import Path

import cv2
from ultralytics import YOLO

NUM_KEYPOINTS = 17  # COCO body keypoints predicted by YOLO Pose


def build_csv_header():
    header = ["frame", "time_sec", "dancer_id"]
    for keypoint_index in range(NUM_KEYPOINTS):
        header += [f"kp{keypoint_index}_x", f"kp{keypoint_index}_y", f"kp{keypoint_index}_conf"]
    return header


def extract_keypoints(video_path, output_csv_path, model_name, save_annotated_video):
    # Read video properties. yolo는 몇 번째 프레임인지만 알려주니까 초 = 프레임번호 % FPS
    video_capture = cv2.VideoCapture(str(video_path)) #영상파일열기
    frames_per_second = video_capture.get(cv2.CAP_PROP_FPS) or 30.0 #OpenCSV가 저장해놓은, FPS 알려줘
    frame_width = int(video_capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(video_capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    video_capture.release()
    print(f"[info] {video_path}: {frame_width}x{frame_height} @ {frames_per_second:.1f} fps")

    #Load the pose model
    pose_model = YOLO(model_name) #yolo11n-posept를 불러오는 거

    # Create the output folder first 
    Path(output_csv_path).parent.mkdir(parents=True, exist_ok=True)#processed 폴더 만들기

    # Optional writer for a video with skeletons drawn on it
    annotated_writer = None
    if save_annotated_video: #run.py 에서 true로 만들었던 거
        annotated_path = Path(output_csv_path).with_suffix(".annotated.mp4") 
        annotated_writer = cv2.VideoWriter(
            str(annotated_path), cv2.VideoWriter_fourcc(*"mp4v"),
            frames_per_second, (frame_width, frame_height))

    with open(output_csv_path, "w", newline="") as csv_file:
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(build_csv_header())

        tracking_results = pose_model.track(
            source=str(video_path), stream=True, persist=True,
            tracker="bytetrack.yaml", verbose=False)

        for frame_index, frame_result in enumerate(tracking_results):
            if annotated_writer is not None:
                annotated_writer.write(frame_result.plot())

            # Skip frames where nobody was detected or the tracker gave no IDs
            if frame_result.boxes is None or frame_result.boxes.id is None:
                continue

            dancer_ids = frame_result.boxes.id.int().tolist()
            keypoint_xy = frame_result.keypoints.xy.cpu().numpy()      # shape: (people, 17, 2)
            keypoint_conf = frame_result.keypoints.conf.cpu().numpy()  # shape: (people, 17)

            for person_index, dancer_id in enumerate(dancer_ids):
                row = [frame_index, frame_index / frames_per_second, dancer_id]
                for keypoint_index in range(NUM_KEYPOINTS):
                    x_pixel, y_pixel = keypoint_xy[person_index, keypoint_index]
                    row += [float(x_pixel), float(y_pixel),
                            float(keypoint_conf[person_index, keypoint_index])]
                csv_writer.writerow(row)

            if frame_index % 100 == 0:
                print(f"[info] processed frame {frame_index}")

    if annotated_writer is not None:
        annotated_writer.release()
    print(f"[done] keypoints saved to {output_csv_path}")

