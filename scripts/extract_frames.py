import cv2, argparse, os

ap = argparse.ArgumentParser()
ap.add_argument('--video', required=True)
ap.add_argument('--out_dir', default='data/frames')
ap.add_argument('--every', type=float, default=1.0, help='lấy 1 khung mỗi N giây')
a = ap.parse_args()

name = os.path.splitext(os.path.basename(a.video))[0]
out = a.out_dir; os.makedirs(out, exist_ok=True)
cap = cv2.VideoCapture(a.video)
fps = cap.get(cv2.CAP_PROP_FPS) or 30
step = max(1, int(round(fps * a.every)))
i = saved = 0
while True:
    ok, frame = cap.read()
    if not ok: break
    if i % step == 0:
        cv2.imwrite(f'{out}/{name}_{i:06d}.jpg', frame); saved += 1
    i += 1
cap.release()
print(name, 'đã lưu', saved, 'khung')