"""Đưa nhãn xuất từ Roboflow (định dạng YOLOv8) về cấu trúc data/yolo của dự án.
  - bỏ hậu tố _jpg.rf.<hash> để khôi phục tên ảnh gốc
  - đổi chỉ số lớp của Roboflow -> thứ tự lớp của dự án (theo TÊN lớp trong data.yaml của bản xuất)
  - chia tập theo data/splits.csv (không tin split của Roboflow)
  - ghi data/yolo/labels/{split}/ và danh sách train.txt / val.txt / test.txt chỉ gồm ảnh ĐÃ có nhãn
Chạy: python scripts/import_roboflow.py --export data/roboflow_export
"""
import argparse, glob, os, re, sys
from collections import Counter
import pandas as pd
import yaml

CLASSES = ['motorcycle', 'car', 'bus', 'truck', 'bicycle']       # thứ tự lớp của dự án
ap = argparse.ArgumentParser()
ap.add_argument('--export', required=True, help='thư mục đã giải nén bản xuất YOLOv8 của Roboflow')
ap.add_argument('--splits', default='data/splits.csv')
ap.add_argument('--yolo', default='data/yolo')
a = ap.parse_args()

names = yaml.safe_load(open(f'{a.export}/data.yaml'))['names']
if isinstance(names, dict): names = [names[k] for k in sorted(names)]
names = [str(n).strip().lower() for n in names]
bad = [n for n in names if n not in CLASSES]
if bad: sys.exit(f'Tên lớp lạ trong bản xuất: {bad}. Hãy đổi tên lớp trong Roboflow hoặc sửa CLASSES.')
remap = {i: CLASSES.index(n) for i, n in enumerate(names)}
print('Ánh xạ lớp Roboflow -> dự án:', {names[i]: j for i, j in remap.items()})

meta = pd.read_csv(a.splits).set_index('clip')
norm = lambda s: re.sub(r'[^A-Za-z0-9_]', '-', s)       # Roboflow đổi ký tự lạ trong tên file (vd. dấu chấm -> gạch ngang)
alias = {}
for c in meta.index:
    if norm(c) != c: alias.setdefault(norm(c), c)
labeled = {s: [] for s in ['train', 'val', 'test']}
seen, skipped, dups, n_box = set(), Counter(), 0, Counter()
for f in sorted(glob.glob(f'{a.export}/**/labels/*.txt', recursive=True)):
    base = os.path.basename(f)
    m = re.match(r'^(.*)_jpg\.rf\.[0-9A-Za-z]+\.txt$', base)
    stem = m.group(1) if m else base[:-4]
    clip, _, frame = stem.rpartition('_')
    if clip not in meta.index and clip in alias:
        clip = alias[clip]; stem = f'{clip}_{frame}'
    if clip not in meta.index: skipped['clip không có trong splits.csv'] += 1; continue
    if stem in seen: dups += 1; continue
    seen.add(stem)
    split, cond = meta.loc[clip, 'split'], meta.loc[clip, 'condition']
    out = []
    for ln in open(f):
        p = ln.split()
        if not p: continue
        if len(p) != 5: sys.exit(f'{base}: dòng không phải hộp (có polygon?): {ln.strip()[:60]}')
        c = remap[int(p[0])]; out.append(' '.join([str(c)] + p[1:])); n_box[(split, cond, CLASSES[c])] += 1
    os.makedirs(f'{a.yolo}/labels/{split}', exist_ok=True)
    open(f'{a.yolo}/labels/{split}/{stem}.txt', 'w').write('\n'.join(out) + ('\n' if out else ''))
    if os.path.exists(f'{a.yolo}/images/{split}/{stem}.jpg'): labeled[split].append(stem)
    else: skipped['có nhãn nhưng thiếu ảnh'] += 1

for s, stems in labeled.items():
    with open(f'{a.yolo}/{s}.txt', 'w') as fh:
        fh.write(''.join(f'./images/{s}/{x}.jpg\n' for x in sorted(stems)))

print('\nẢnh đã có nhãn / tổng ảnh trong thư mục:')
for s in labeled: print(f'  {s:5s} {len(labeled[s]):4d} / {len(glob.glob(f"{a.yolo}/images/{s}/*.jpg"))}')
if dups: print(f'CẢNH BÁO: bỏ qua {dups} file trùng tên (có thể bật augmentation khi tạo version; hãy tắt).')
for k, v in skipped.items(): print(f'CẢNH BÁO: {v} file: {k}')
print('\nSố hộp theo (tập, ngày/đêm, lớp):')
t = pd.Series(n_box).unstack().reindex(columns=CLASSES).fillna(0).astype(int)
print(t if len(t) else '  (không có hộp nào)')