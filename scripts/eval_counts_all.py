"""Chạy đếm cho nhiều clip và so với đáp án đếm tay: sai số tổng + khớp theo sự kiện, gộp theo ngày/đêm.
Cần: data/gt/<clip>.csv (time,class,direction), data/gt/lines.csv (clip,x1,y1,x2,y2 theo tỉ lệ 0-1), data/splits.csv
Chạy: python scripts/eval_counts_all.py --weights yolov8s.pt --classes 1 2 3 5 7 --tag coco --split val
      python scripts/eval_counts_all.py --weights models/best.pt --classes 0 1 2 3 4 --tag ft --split val
"""
import argparse, glob, os, subprocess, sys
import pandas as pd
from evaluate_counts import totals, match_events

ap = argparse.ArgumentParser()
ap.add_argument('--weights', required=True)
ap.add_argument('--classes', type=int, nargs='+', required=True)
ap.add_argument('--tag', required=True)
ap.add_argument('--split', default='val', help='val | test | all (test chỉ dùng một lần ở cuối)')
ap.add_argument('--stride', type=int, default=2); ap.add_argument('--conf', type=float, default=0.1)
ap.add_argument('--videos', default='data/videos'); ap.add_argument('--tol', type=float, default=1.5)
ap.add_argument('--tracker', default='bytetrack_custom.yaml')
ap.add_argument('--imgsz', type=int, default=960)
a = ap.parse_args()

lines = pd.read_csv('data/gt/lines.csv').set_index('clip')
meta = pd.read_csv('data/splits.csv').set_index('clip')
out_dir = f'outputs/count_{a.tag}'; os.makedirs(out_dir, exist_ok=True)
COLS = ['time', 'track_id', 'class', 'direction']
per_clip, per_class, per_cls_ev = [], [], []

for clip in lines.index:
    if clip not in meta.index: print('bỏ qua (không có trong splits.csv):', clip); continue
    if a.split != 'all' and meta.loc[clip, 'split'] != a.split: continue
    gt_path = f'data/gt/{clip}.csv'
    vids = glob.glob(f'{a.videos}/{clip}.*')
    if not os.path.exists(gt_path) or not vids: print('thiếu GT hoặc video:', clip); continue
    cond = meta.loc[clip, 'condition']
    subprocess.run([sys.executable, 'scripts/count_baseline.py', '--video', vids[0], '--weights', a.weights,
                    '--line', *[str(v) for v in lines.loc[clip, ['x1', 'y1', 'x2', 'y2']]],
                    '--stride', str(a.stride), '--conf', str(a.conf), '--classes', *map(str, a.classes),
                    '--out_dir', out_dir, '--tracker', a.tracker, '--imgsz', str(a.imgsz)], check=True, capture_output=True)
    ev = f'{out_dir}/{clip}_events.csv'
    try: pred = pd.read_csv(ev)
    except pd.errors.EmptyDataError: pred = pd.DataFrame(columns=COLS)
    gt = pd.read_csv(gt_path)
    t = totals(gt, pred); t['clip'] = clip; t['condition'] = cond; per_class.append(t.reset_index())
    m1, m2 = match_events(gt, pred, tol=a.tol), match_events(gt, pred, tol=a.tol, by_class=False)
    per_clip.append({'clip': clip, 'condition': cond, 'gt': len(gt), 'pred': len(pred),
                     **{f'{k}_cls': v for k, v in m1.items()}, **{f'{k}_nocls': v for k, v in m2.items()}})
    for c in sorted(set(gt['class']) | set(pred['class'])):
        m = match_events(gt[gt['class'] == c], pred[pred['class'] == c], tol=a.tol, by_class=False)
        per_cls_ev.append({'condition': cond, 'class': c, **m})

if not per_clip: sys.exit('Không có clip nào để đánh giá (kiểm tra --split, lines.csv, GT).')
pc = pd.DataFrame(per_clip); pc.to_csv(f'outputs/eval_counts_{a.tag}_per_clip.csv', index=False)
print(f'\n=== {a.tag} | split={a.split} | {len(pc)} clip ===')
print(pc.to_string(index=False))

def pr(df, sfx):
    s = df[[f'TP_{sfx}', f'FP_{sfx}', f'FN_{sfx}']].sum()
    return pd.Series({'GT': int(s[f'TP_{sfx}'] + s[f'FN_{sfx}']), 'TP': int(s[f'TP_{sfx}']), 'FP': int(s[f'FP_{sfx}']),
                      'FN': int(s[f'FN_{sfx}']), 'precision': round(s[f'TP_{sfx}'] / max(s[f'TP_{sfx}'] + s[f'FP_{sfx}'], 1), 3),
                      'recall': round(s[f'TP_{sfx}'] / max(s[f'TP_{sfx}'] + s[f'FN_{sfx}'], 1), 3)})
for sfx, title in (('cls', 'khớp theo sự kiện, CÓ tính lớp'), ('nocls', 'khớp theo sự kiện, KHÔNG tính lớp')):
    print(f'\n--- {title} ---')
    r = pc.groupby('condition').apply(lambda d: pr(d, sfx), include_groups=False); r.loc['all'] = pr(pc, sfx); print(r)

print('\n--- sai số tổng theo lớp (đủ clip) ---')
tc = pd.concat(per_class).groupby(['condition', 'class'])[['gt', 'pred']].sum()
tc['err'] = tc['pred'] - tc['gt']; tc['err_%'] = (100 * tc['err'] / tc['gt'].where(tc['gt'] > 0)).round(1); print(tc)

print('\n--- khớp theo sự kiện từng lớp (bỏ qua nhầm lớp để tách riêng) ---')
ce = pd.DataFrame(per_cls_ev).groupby(['condition', 'class'])[['TP', 'FP', 'FN']].sum()
ce['recall'] = (ce.TP / (ce.TP + ce.FN).where((ce.TP + ce.FN) > 0)).round(3)
ce['precision'] = (ce.TP / (ce.TP + ce.FP).where((ce.TP + ce.FP) > 0)).round(3); print(ce)