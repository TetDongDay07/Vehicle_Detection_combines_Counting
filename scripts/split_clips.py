"""Chia clip thành train/val/test, cân bằng ngày/đêm, không để một địa điểm nằm ở 2 tập.

Quy ước tên file:  <diadiem>_<day|night>_<stt>.mp4   ví dụ  Q1_night_03.mp4
(địa điểm không chứa dấu gạch dưới)

Chạy:
  python scripts/split_clips.py                       # chỉ chia, ghi data/splits.csv
  python scripts/split_clips.py --extract             # chia và trích khung hình
  python scripts/split_clips.py --group clip          # chia theo clip (khi ít địa điểm)
"""
import argparse, glob, os, re, sys
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('--videos', default='data/videos')
ap.add_argument('--out', default='data/splits.csv')
ap.add_argument('--val', type=float, default=0.15)
ap.add_argument('--test', type=float, default=0.20)
ap.add_argument('--meta', default=None, help='CSV có cột clip,location,condition (thay cho quy ước tên file)')
ap.add_argument('--group', choices=['location', 'clip'], default='location')
ap.add_argument('--seed', type=int, default=36)
ap.add_argument('--iters', type=int, default=5000)
ap.add_argument('--extract', action='store_true', help='trích khung hình theo tập')
ap.add_argument('--every_train', type=float, default=1.0, help='giây giữa 2 khung (train)')
ap.add_argument('--every_eval', type=float, default=2.0, help='giây giữa 2 khung (val/test)')
ap.add_argument('--frames_dir', default='data/yolo/images')
a = ap.parse_args()

PAT = re.compile(r'^(?P<loc>[A-Za-z0-9\-]+)_(?P<cond>day|night)_(?P<idx>\d+)$')
CONDS, SPLITS = ['day', 'night'], ['train', 'val', 'test']

# ---- 1. đọc danh sách clip ----
files = sorted(f for ext in ('mp4', 'mov', 'avi', 'mkv') for f in glob.glob(f'{a.videos}/*.{ext}'))
if a.meta:
    meta = pd.read_csv(a.meta)
    paths = {os.path.splitext(os.path.basename(f))[0]: f for f in files}
    meta['path'] = meta['clip'].map(paths)
    if meta['path'].isna().any():
        sys.exit('Không thấy video cho các clip: ' + ', '.join(meta[meta['path'].isna()]['clip']))
    df = meta[['clip', 'path', 'location', 'condition']].copy()
else:
    rows, bad = [], []
    for f in files:
        stem = os.path.splitext(os.path.basename(f))[0]
        m = PAT.match(stem)
        if not m: bad.append(os.path.basename(f)); continue
        rows.append({'clip': stem, 'path': f, 'location': m['loc'], 'condition': m['cond']})
    if bad:
        sys.exit('Tên file không đúng quy ước <diadiem>_<day|night>_<stt>, hoặc dùng --meta:\n  ' + '\n  '.join(bad))
    if not rows:
        sys.exit(f'Không tìm thấy video trong {a.videos}')
    df = pd.DataFrame(rows)

try:
    import cv2
    def dur(p):
        c = cv2.VideoCapture(p); n, fps = c.get(cv2.CAP_PROP_FRAME_COUNT), c.get(cv2.CAP_PROP_FPS); c.release()
        return round(n / fps, 1) if fps and n > 0 else np.nan
    df['seconds'] = [dur(p) for p in df.path]
except ImportError:
    df['seconds'] = np.nan

# ---- 2. chia theo nhóm (địa điểm hoặc clip), cân bằng ngày/đêm ----
key = 'location' if a.group == 'location' else 'clip'
units = sorted(df[key].unique())
M = np.array([[((df[key] == u) & (df.condition == c)).sum() for c in CONDS] for u in units], float)
frac = np.array([1 - a.val - a.test, a.val, a.test])
target = frac[:, None] * M.sum(0)[None, :]            # số clip mong muốn mỗi (tập, điều kiện)

if len(units) < 6:
    print(f'CẢNH BÁO: chỉ có {len(units)} nhóm theo "{a.group}". Tập test khó có địa điểm riêng; '
          f'cân nhắc --group clip và ghi rõ hạn chế trong README.')

rng = np.random.default_rng(a.seed)
best, best_score = None, np.inf
for _ in range(a.iters):
    assign = rng.choice(3, size=len(units), p=frac)
    S = np.zeros((3, 2)); np.add.at(S, assign, M)
    score = np.abs(S - target).sum() + 1000 * (S[1:] == 0).any()   # val/test phải có đủ ngày và đêm
    if score < best_score: best, best_score = assign, score
if best_score >= 1000:
    print('CẢNH BÁO: không tìm được cách chia để val/test có cả ngày lẫn đêm; hãy thử --group clip.')

unit2split = {u: SPLITS[i] for u, i in zip(units, best)}
df['split'] = df[key].map(unit2split)

# ---- 3. kiểm tra rò rỉ và ghi kết quả ----
if a.group == 'location':
    assert df.groupby('location').split.nunique().max() == 1, 'một địa điểm nằm ở nhiều tập'
os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
df.drop(columns='path').to_csv(a.out, index=False)

print(f'\nĐã ghi {a.out}  (seed={a.seed}, nhóm theo {key}, {len(units)} nhóm)\n')
print('Số clip:'); print(pd.crosstab(df.split, df.condition).reindex(SPLITS))
if df.seconds.notna().any():
    print('\nTổng giây:'); print(df.pivot_table(index='split', columns='condition', values='seconds', aggfunc='sum').reindex(SPLITS))
print('\nĐịa điểm theo tập:')
for s in SPLITS: print(f'  {s:5s}', sorted(df[df.split == s].location.unique()))

# ---- 4. trích khung hình (tuỳ chọn) ----
if a.extract:
    import cv2
    for _, r in df.iterrows():
        every = a.every_train if r['split'] == 'train' else a.every_eval
        out = os.path.join(a.frames_dir, r['split']); os.makedirs(out, exist_ok=True)
        cap = cv2.VideoCapture(r['path']); fps = cap.get(cv2.CAP_PROP_FPS) or 30
        step, i, n = max(1, int(round(fps * every))), 0, 0
        while True:
            ok, fr = cap.read()
            if not ok: break
            if i % step == 0:
                p = f"{out}/{r['clip']}_{i:06d}.jpg"
                if not os.path.exists(p): cv2.imwrite(p, fr)
                n += 1
            i += 1
        cap.release()
    print('\nSố khung hình mỗi tập:')
    for s in SPLITS: print(f'  {s:5s}', len(glob.glob(f'{a.frames_dir}/{s}/*.jpg')))