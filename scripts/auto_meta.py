"""Tạo data/clips_meta.csv khi không nhớ quay ở đâu:
  - gom clip thành "địa điểm" theo khoảng cách thời gian quay (clip cách nhau > gap_min phút = địa điểm mới)
  - đoán ngày/đêm theo độ sáng khung giữa clip
  - vẽ ảnh tổng hợp để bạn kiểm tra bằng mắt
Chạy: python scripts/auto_meta.py --gap_min 20
"""
import argparse, glob, os
import cv2, numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('--videos', default='data/videos')
ap.add_argument('--out', default='data/clips_meta.csv')
ap.add_argument('--sheet', default='outputs/contact_sheet.jpg')
ap.add_argument('--gap_min', type=float, default=3, help='khoảng cách (phút) giữa 2 clip để coi là địa điểm mới')
ap.add_argument('--night_thr', type=float, default=130, help='độ sáng trung bình (0-255) dưới ngưỡng này = night')
ap.add_argument('--cols', type=int, default=8)
a = ap.parse_args()

files = sorted(f for ext in ('mp4', 'mov', 'avi', 'mkv') for f in glob.glob(f'{a.videos}/*.{ext}'))
rows = []
for f in files:
    cap = cv2.VideoCapture(f); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, n // 2); ok, fr = cap.read(); cap.release()
    if not ok: print('Không đọc được', f); continue
    rows.append({'clip': os.path.splitext(os.path.basename(f))[0], 'mtime': os.path.getmtime(f),
                 'brightness': float(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY).mean()),
                 'thumb': cv2.resize(fr, (240, 135))})
df = pd.DataFrame(rows).sort_values('mtime').reset_index(drop=True)
df['grp'] = ((df.mtime.diff().fillna(0) / 60) > a.gap_min).cumsum()
df['location'] = df.grp.map(lambda g: f'L{g + 1:02d}')
df['condition'] = np.where(df.brightness < a.night_thr, 'night', 'day')

if df.grp.nunique() == 1 or (df.mtime.max() - df.mtime.min()) < 60:
    print('CẢNH BÁO: thời gian file gần như trùng nhau (có thể do sao chép hàng loạt), cách gom theo thời gian không đáng tin.')

df[['clip', 'location', 'condition', 'brightness']].round(1).to_csv(a.out, index=False)
print(f'{len(df)} clip -> {df.grp.nunique()} địa điểm. Số clip theo (địa điểm, điều kiện):')
print(pd.crosstab(df.location, df.condition))

# ảnh tổng hợp: mỗi địa điểm một hoặc vài hàng
canvas_rows = []
for g, sub in df.groupby('grp'):
    th = []
    for _, r in sub.iterrows():
        t = r.thumb.copy()
        cv2.putText(t, f'{r.location} {r.condition} {r.brightness:.0f}', (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        th.append(t)
    while len(th) % a.cols: th.append(np.zeros_like(th[0]))
    for i in range(0, len(th), a.cols): canvas_rows.append(np.hstack(th[i:i + a.cols]))
    canvas_rows.append(np.full((6, a.cols * 240, 3), 255, np.uint8))
os.makedirs(os.path.dirname(a.sheet) or '.', exist_ok=True)
cv2.imwrite(a.sheet, np.vstack(canvas_rows))
print('Ảnh kiểm tra:', a.sheet, '| sửa trực tiếp', a.out, 'nếu gom sai')