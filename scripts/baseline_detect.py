import cv2, time, os, argparse
from collections import Counter
from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument('--video', required=True)
ap.add_argument('--out', default='outputs/baseline.mp4')
ap.add_argument('--weights', default='yolov8n.pt')
ap.add_argument('--conf', default= 0.3)
ap.add_argument('--stride', type=int, default=2)
ap.add_argument('--max_frames', type=int, default=300)

a = ap.parse_args()

CLASSES = [1, 2, 3, 5, 7]                      # bicycle, car, motorcycle, bus, truck (chỉ số COCO)
os.makedirs(os.path.dirname(a.out), exist_ok=True)
cap = cv2.VideoCapture(a.video); fps = cap.get(cv2.CAP_PROP_FPS) or 30; cap.release()
model = YOLO(a.weights)

writer, n, totals, t0 = None, 0, Counter(), time.time()
for r in model.predict(source=a.video, conf=a.conf, classes=CLASSES, vid_stride=a.stride, stream=True, verbose = False):
    frame = r.plot()                           #frame drawn bounding box
    if writer is None:
        h, w = frame.shape[:2]
        writer = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*'mp4v'), fps / a.stride, (w, h))
    writer.write(frame)
    totals.update(model.names[int(c)] for c in r.boxes.cls)
    n += 1
    if n >= a.max_frames:
        break
writer.release()
print(f'{n} khung, {(time.time() - t0) / n:.2f} giây/khung')
print('Tổng số hộp theo lớp (cộng dồn qua các khung, KHÔNG phải số xe):', dict(totals))
