import cv2, argparse, os
import numpy as np, pandas as pd
from collections import Counter, defaultdict
from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument('--video', required=True); ap.add_argument('--weights', default='yolov8n.pt')
ap.add_argument('--line', type=float, nargs=4, required=True, help='x1 y1 x2 y2 theo tỉ lệ 0-1')
ap.add_argument('--conf', type=float, default=0.25); ap.add_argument('--stride', type=int, default=1)
ap.add_argument('--min_hits', type=int, default=5); ap.add_argument('--out_dir', default='outputs/count')
a = ap.parse_args()

CLASSES = [1, 2, 3, 5, 7]                                   # bicycle, car, motorcycle, bus, truck (COCO)
model = YOLO(a.weights)
cap = cv2.VideoCapture(a.video); fps = cap.get(cv2.CAP_PROP_FPS) or 30
W, H = int(cap.get(3)), int(cap.get(4)); cap.release()
A = np.array([a.line[0] * W, a.line[1] * H]); B = np.array([a.line[2] * W, a.line[3] * H])
side = lambda p: np.sign((B[0]-A[0])*(p[1]-A[1]) - (B[1]-A[1])*(p[0]-A[0]))
along = lambda p: np.dot(p - A, B - A) / np.dot(B - A, B - A)    # 0..1: nằm trong đoạn vạch

os.makedirs(a.out_dir, exist_ok=True)
name = os.path.splitext(os.path.basename(a.video))[0]
writer = cv2.VideoWriter(f'{a.out_dir}/{name}.mp4', cv2.VideoWriter_fourcc(*'mp4v'), fps / a.stride, (W, H))
last_side, hits, votes, counted, events, k = {}, Counter(), defaultdict(Counter), set(), [], 0

for r in model.track(source=a.video, tracker='bytetrack.yaml', conf=a.conf, classes=CLASSES,
                     vid_stride=a.stride, stream=True, persist=True, verbose=False):
    frame, t = r.orig_img.copy(), k * a.stride / fps; k += 1
    if r.boxes.id is not None:
        for (cx, cy, w, h), tid, c in zip(r.boxes.xywh.cpu().numpy(), r.boxes.id.int().tolist(), r.boxes.cls.int().tolist()):
            p = np.array([cx, cy]); hits[tid] += 1; votes[tid][c] += 1; s = side(p)
            if (tid in last_side and s != 0 and s != last_side[tid] and tid not in counted
                    and 0 <= along(p) <= 1 and hits[tid] >= a.min_hits):
                cls = model.names[votes[tid].most_common(1)[0][0]]         # lớp theo số đông trên quỹ đạo
                events.append({'time': round(t, 2), 'track_id': tid, 'class': cls, 'direction': 'down' if s > 0 else 'up'})
                counted.add(tid)
            if s != 0: last_side[tid] = s
            x1, y1, x2, y2 = int(cx - w/2), int(cy - h/2), int(cx + w/2), int(cy + h/2)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 1)
            cv2.putText(frame, f'{tid}:{model.names[c]}', (x1, y1 - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
    cv2.line(frame, tuple(A.astype(int)), tuple(B.astype(int)), (0, 0, 255), 2)
    cv2.putText(frame, str(dict(Counter(e['class'] for e in events))), (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    writer.write(frame)
writer.release()
df = pd.DataFrame(events); df.to_csv(f'{a.out_dir}/{name}_events.csv', index=False)
print(df.groupby(['class', 'direction']).size() if len(df) else 'không có sự kiện nào')