import argparse, os
from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument('--images', required=True)
ap.add_argument('--labels', required=True, help='thư mục ghi nhãn nháp (KHÔNG phải data/yolo/labels)')
ap.add_argument('--weights', default='yolov8n.pt')
ap.add_argument('--conf', type=float, default=0.15, help='thấp để lộ nhiều ứng viên, đỡ bỏ sót')
ap.add_argument('--imgsz', type=int, default=1280)
a = ap.parse_args()

MAP = {3: 0, 2: 1, 5: 2, 7: 3, 1: 4}   # COCO motorcycle, car, bus, truck, bicycle -> lớp của bạn
model = YOLO(a.weights)
os.makedirs(a.labels, exist_ok=True)
for r in model.predict(source=a.images, conf=a.conf, classes=list(MAP), imgsz=a.imgsz, stream=True, verbose=False):
    name = os.path.splitext(os.path.basename(r.path))[0]
    lines = [f'{MAP[c]} {x:.6f} {y:.6f} {w:.6f} {h:.6f}'
             for c, (x, y, w, h) in zip(r.boxes.cls.int().tolist(), r.boxes.xywhn.tolist())]
    with open(f'{a.labels}/{name}.txt', 'w') as f:
        f.write('\n'.join(lines) + ('\n' if lines else ''))