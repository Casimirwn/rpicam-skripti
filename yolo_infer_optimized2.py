import os
import sys
import argparse
import glob
import time
import threading

import cv2
import numpy as np
from ultralytics import YOLO

# ─── Example usage on Raspberry Pi ──────────────────────────────────────────
#
# Basic:
#   python yolo_infer_optimized.py --model yolo11n_ncnn_model/ --source picamera0
#
# Recommended (best FPS on Pi 4):
#   python yolo_infer_optimized.py --model yolo11n_ncnn_model/ --source picamera0 --resolution 640x480 --imgsz 320 --frameskip 1
#
# With recording:
#   python yolo_infer_optimized.py --model yolo11n_ncnn_model/ --source picamera0 --resolution 640x480 --imgsz 320 --record
#
# ─── Argument parsing ────────────────────────────────────────────────────────

parser = argparse.ArgumentParser()
parser.add_argument('--model',      required=True,
                    help='Path to YOLO model (e.g. yolo11n_ncnn_model/)')
parser.add_argument('--source',     required=True,
                    help='Image file, folder, video file, usb0, or picamera0')
parser.add_argument('--thresh',     default=0.5,  type=float,
                    help='Confidence threshold')
parser.add_argument('--resolution', default=None,
                    help='Display resolution WxH (e.g. 640x480)')
parser.add_argument('--imgsz',      default=320,  type=int,
                    help='Model inference input size (default: 320 — much faster than 640)')
parser.add_argument('--frameskip',  default=0,    type=int,
                    help='Process every Nth frame; 0 = process all frames')
parser.add_argument('--record',     action='store_true',
                    help='Record output video as demo1.avi (requires --resolution)')
args = parser.parse_args()

# ─── Parse inputs ────────────────────────────────────────────────────────────

model_path  = args.model
img_source  = args.source
min_thresh  = args.thresh
user_res    = args.resolution
infer_size  = args.imgsz
frame_skip  = args.frameskip
record      = args.record

if not os.path.exists(model_path):
    print('ERROR: Model path not found.')
    sys.exit(0)

# Load model
model  = YOLO(model_path, task='detect')
labels = model.names

# ─── Source type detection ────────────────────────────────────────────────────

img_ext_list = ['.jpg','.JPG','.jpeg','.JPEG','.png','.PNG','.bmp','.BMP']
vid_ext_list = ['.avi','.mov','.mp4','.mkv','.wmv']

if os.path.isdir(img_source):
    source_type = 'folder'
elif os.path.isfile(img_source):
    _, ext = os.path.splitext(img_source)
    if ext in img_ext_list:   source_type = 'image'
    elif ext in vid_ext_list: source_type = 'video'
    else:
        print(f'Unsupported file extension: {ext}')
        sys.exit(0)
elif 'usb' in img_source:
    source_type = 'usb'
    usb_idx = int(img_source[3:])
elif 'picamera' in img_source:
    source_type = 'picamera'
    picam_idx = int(img_source[8:])
else:
    print(f'Invalid source: {img_source}')
    sys.exit(0)

# ─── Resolution ──────────────────────────────────────────────────────────────

resize = False
if user_res:
    resize = True
    resW, resH = int(user_res.split('x')[0]), int(user_res.split('x')[1])
else:
    resW, resH = 640, 480   # fallback for picamera init

# ─── Recording setup ─────────────────────────────────────────────────────────

if record:
    if source_type not in ['video', 'usb', 'picamera']:
        print('Recording only works for video and camera sources.')
        sys.exit(0)
    if not user_res:
        print('Please specify --resolution to record.')
        sys.exit(0)
    recorder = cv2.VideoWriter('demo1.avi',
                               cv2.VideoWriter_fourcc(*'MJPG'),
                               30, (resW, resH))

# ─── Threaded PiCamera / USB capture ─────────────────────────────────────────
# Decoupling capture from inference is the single biggest FPS win on Pi.
# The inference thread never waits for a frame — it always has the latest one.

class ThreadedCamera:
    """Grabs frames on a background thread so inference never blocks on I/O."""
    def __init__(self, source_type, cap=None, picam=None):
        self.source_type = source_type
        self.cap   = cap
        self.picam = picam
        self.frame = None
        self.stopped = False
        self.lock = threading.Lock()
        self.thread = threading.Thread(target=self._reader, daemon=True)
        self.thread.start()

    def _reader(self):
        while not self.stopped:
            if self.source_type == 'picamera':
                f = self.picam.capture_array()
                f = cv2.cvtColor(f, cv2.COLOR_RGB2BGR)  # Picamera2 outputs RGB, OpenCV/YOLO needs BGR
            else:
                ret, f = self.cap.read()
                if not ret:
                    self.stopped = True
                    return
            with self.lock:
                self.frame = f

    def read(self):
        with self.lock:
            return self.frame

    def stop(self):
        self.stopped = True
        self.thread.join()

# ─── Initialise source ───────────────────────────────────────────────────────

threaded_cam = None

if source_type == 'image':
    imgs_list = [img_source]
elif source_type == 'folder':
    imgs_list = [f for f in glob.glob(img_source + '/*')
                 if os.path.splitext(f)[1] in img_ext_list]
elif source_type in ('video', 'usb'):
    cap_arg = img_source if source_type == 'video' else usb_idx
    cap = cv2.VideoCapture(cap_arg)
    if user_res:
        cap.set(3, resW); cap.set(4, resH)
    threaded_cam = ThreadedCamera(source_type, cap=cap)

elif source_type == 'picamera':
    from picamera2 import Picamera2
    picam = Picamera2()
    # Use a smaller capture size to reduce USB/CSI bandwidth — huge speed boost.
    # Capturing at display res and letting the model work on imgsz is the sweet spot.
    cam_w, cam_h = (resW, resH) if user_res else (640, 480)
    picam.configure(picam.create_video_configuration(
        main={"format": "RGB888", "size": (cam_w, cam_h)},
        controls={"FrameRate": 30}          # request max framerate from sensor
    ))
    picam.start()
    time.sleep(1)  # let AGC/AWB settle
    threaded_cam = ThreadedCamera(source_type, picam=picam)

# ─── Misc setup ──────────────────────────────────────────────────────────────

bbox_colors = [(164,120,87),(68,148,228),(93,97,209),(178,182,133),(88,159,106),
               (96,202,231),(159,124,168),(169,162,241),(98,118,150),(172,176,184)]

avg_frame_rate  = 0
frame_rate_buffer = []
fps_avg_len     = 200
img_count       = 0
skip_counter    = 0
last_detections = []  # cache last results when frame-skipping

# Pre-warm the model (first inference is always slow due to JIT / NCNN init)
print(f'[INFO] Warming up model at imgsz={infer_size}…')
dummy = np.zeros((infer_size, infer_size, 3), dtype=np.uint8)
model(dummy, imgsz=infer_size, verbose=False)
print('[INFO] Warm-up done. Starting inference loop.')

# Wait until the camera thread has captured at least one frame before starting
if threaded_cam:
    print('[INFO] Waiting for first camera frame...')
    while threaded_cam.read() is None:
        time.sleep(0.05)
    print('[INFO] Camera ready.')

# ─── Main loop ───────────────────────────────────────────────────────────────

while True:
    t_start = time.perf_counter()

    # ── Grab frame ──
    if source_type in ('image', 'folder'):
        if img_count >= len(imgs_list):
            print('All images processed. Exiting.')
            sys.exit(0)
        frame = cv2.imread(imgs_list[img_count])
        img_count += 1

    else:  # video / usb / picamera — from thread
        frame = threaded_cam.read()
        if frame is None:
            time.sleep(0.01)
            continue
        if threaded_cam.stopped:
            print('Camera stopped. Exiting.')
            break
        frame = frame.copy()  # own copy before next thread write

    # ── Resize for display ──
    if resize:
        frame = cv2.resize(frame, (resW, resH))

    # ── Frame-skip: only run inference every (frame_skip+1) frames ──
    run_inference = (skip_counter == 0)
    skip_counter  = (skip_counter + 1) % (frame_skip + 1)

    if run_inference:
        # imgsz=320 is ~4× faster than 640 with only a small accuracy drop
        results = model(frame, imgsz=infer_size, verbose=False)
        detections = results[0].boxes

        last_detections = []
        for i in range(len(detections)):
            xyxy   = detections[i].xyxy.cpu().numpy().squeeze().astype(int)
            xmin, ymin, xmax, ymax = xyxy
            classidx  = int(detections[i].cls.item())
            classname = labels[classidx]
            conf      = detections[i].conf.item()
            if conf > min_thresh:
                last_detections.append((xmin, ymin, xmax, ymax, classidx, classname, conf))

    # ── Draw cached detections (works correctly during frame-skip too) ──
    object_count = 0
    for (xmin, ymin, xmax, ymax, classidx, classname, conf) in last_detections:
        color = bbox_colors[classidx % 10]
        cv2.rectangle(frame, (xmin, ymin), (xmax, ymax), color, 2)
        label     = f'{classname}: {int(conf*100)}%'
        labelSize, baseLine = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        label_ymin = max(ymin, labelSize[1] + 10)
        cv2.rectangle(frame,
                      (xmin, label_ymin - labelSize[1] - 10),
                      (xmin + labelSize[0], label_ymin + baseLine - 10),
                      color, cv2.FILLED)
        cv2.putText(frame, label, (xmin, label_ymin - 7),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        object_count += 1

    # ── OSD ──
    if source_type not in ('image', 'folder'):
        cv2.putText(frame, f'FPS: {avg_frame_rate:0.1f}',
                    (10, 20), cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 255, 255), 2)
    cv2.putText(frame, f'Objects: {object_count}',
                (10, 40), cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 255, 255), 2)

    cv2.imshow('YOLO detection results', frame)
    if record:
        recorder.write(frame)

    # ── Key handling ──
    wait_ms = 0 if source_type in ('image', 'folder') else 1  # 1 ms = non-blocking
    key = cv2.waitKey(wait_ms)
    if   key in (ord('q'), ord('Q')): break
    elif key in (ord('s'), ord('S')): cv2.waitKey()
    elif key in (ord('p'), ord('P')): cv2.imwrite('capture.png', frame)

    # ── FPS calc ──
    t_stop = time.perf_counter()
    frame_rate_calc = 1.0 / (t_stop - t_start)
    frame_rate_buffer.append(frame_rate_calc)
    if len(frame_rate_buffer) > fps_avg_len:
        frame_rate_buffer.pop(0)
    avg_frame_rate = np.mean(frame_rate_buffer)

# ─── Cleanup ─────────────────────────────────────────────────────────────────

print(f'Average pipeline FPS: {avg_frame_rate:.2f}')
if threaded_cam:
    threaded_cam.stop()
if source_type in ('video', 'usb'):
    cap.release()
elif source_type == 'picamera':
    picam.stop()
if record:
    recorder.release()
cv2.destroyAllWindows()
