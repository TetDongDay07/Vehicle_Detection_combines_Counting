import cv2, argparse, os
import numpy as np, pandas as pd
from collections import Counter, defaultdict
from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument('--classes', type=int, nargs='+', default=[1, 2, 3, 5, 7], help='chỉ số lớp cần giữ (COCO mặc định; mô hình fine-tune: 0 1 2 3 4)')
ap.add_argument('--video', required=True); ap.add_argument('--weights', default='yolov8n.pt')
ap.add_argument('--line', type=float, nargs=4, required=True, help='x1 y1 x2 y2 theo tỉ lệ 0-1')
ap.add_argument('--conf', type=float, default=0.1); ap.add_argument('--stride', type=int, default=1)
ap.add_argument('--min_hits', type=int, default=5); ap.add_argument('--out_dir', default='outputs/count')
ap.add_argument('--imgsz', type=int, default=960)
ap.add_argument('--tracker', default='bytetrack.yaml')
a = ap.parse_args()

def draw_box(frame, x1, y1, x2, y2, text, color, scale, thick):
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thick)
    (tw, th), base = cv2.getTextSize(text, FONT, scale, thick)
    y0 = max(y1, th + base + 2)                                           # không để nhãn tràn khỏi mép trên khung
    cv2.rectangle(frame, (x1, y0 - th - base - 2), (x1 + tw + 6, y0), color, -1)
    lum = 0.114 * color[0] + 0.587 * color[1] + 0.299 * color[2]
    cv2.putText(frame, text, (x1 + 3, y0 - base), FONT, scale, (0, 0, 0) if lum > 140 else (255, 255, 255), thick)

def draw_counts(frame, events, scale, thick):
    for i, (name, n) in enumerate(Counter(e['class'] for e in events).items()):
        p, col = (15, int(45 * scale) + i * int(52 * scale)), COLORS.get(name, (200, 200, 200))
        cv2.putText(frame, f'{name}: {n}', p, FONT, scale * 1.1, (0, 0, 0), thick + 3)     # viền đen cho dễ đọc
        cv2.putText(frame, f'{name}: {n}', p, FONT, scale * 1.1, col, thick)


CLASSES = a.classes                                      # bicycle, car, motorcycle, bus, truck (COCO)
model = YOLO(a.weights)
print('lớp được giữ lại:', {c: model.names[c] for c in CLASSES})
cap = cv2.VideoCapture(a.video); fps = cap.get(cv2.CAP_PROP_FPS) or 30
W, H = int(cap.get(3)), int(cap.get(4)); cap.release()
A = np.array([a.line[0] * W, a.line[1] * H]); B = np.array([a.line[2] * W, a.line[3] * H])
side = lambda p: np.sign((B[0]-A[0])*(p[1]-A[1]) - (B[1]-A[1])*(p[0]-A[0])) #tích có hướng
along = lambda p: np.dot(p - A, B - A) / np.dot(B - A, B - A)    # 0..1: nằm trong đoạn vạch

os.makedirs(a.out_dir, exist_ok=True)
name = os.path.splitext(os.path.basename(a.video))[0]
writer = cv2.VideoWriter(f'{a.out_dir}/{name}.mp4', cv2.VideoWriter_fourcc(*'mp4v'), fps / a.stride, (W, H))
last_side, hits, votes, counted, events, k = {}, Counter(), defaultdict(Counter), set(), [], 0

SCALE, THICK = max(0.6, W / 1920 * 0.9), max(1, round(W / 1920 * 2))     # cỡ chữ và nét vẽ theo độ phân giải
FONT = cv2.FONT_HERSHEY_SIMPLEX
COLORS = {'motorcycle': (0, 165, 255), 'car': (0, 220, 0), 'bus': (255, 120, 0),
          'truck': (0, 0, 255), 'bicycle': (255, 0, 255)}                 # BGR, theo TÊN lớp


for r in model.track(source=a.video, tracker=a.tracker, imgsz=a.imgsz, conf=a.conf, classes=CLASSES,
                     vid_stride=a.stride, stream=True, persist=True, verbose=False, agnostic_nms=True):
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
            cls_name = model.names[votes[tid].most_common(1)[0][0]]
            draw_box(frame, x1, y1, x2, y2, f'{cls_name} {tid}', COLORS.get(cls_name, (200, 200, 200)), SCALE, THICK)
    cv2.line(frame, tuple(A.astype(int)), tuple(B.astype(int)), (0, 0, 255), 2)
    draw_counts(frame, events, SCALE, THICK)
    writer.write(frame)
writer.release()
df = pd.DataFrame(events); df.to_csv(f'{a.out_dir}/{name}_events.csv', index=False)
print(df.groupby(['class', 'direction']).size() if len(df) else 'không có sự kiện nào')