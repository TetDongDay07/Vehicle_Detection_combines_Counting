import argparse, glob, os, yaml
import pandas as pd
from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument('--weights', default='models/best.pt')
ap.add_argument('--root', default='data/yolo')
ap.add_argument('--split', default='test')
ap.add_argument('--meta', default='data/splits.csv')       # cần cột clip, condition (day/night)
ap.add_argument('--tag', default='ft_test')
ap.add_argument('--imgsz', type=int, default=960)
a = ap.parse_args()

NAMES = {0: 'motorcycle', 1: 'car', 2: 'bus', 3: 'truck', 4: 'bicycle'}
root = os.path.abspath(a.root)
out = f'outputs/det_{a.tag}'; os.makedirs(out, exist_ok=True)
imgs = sorted(glob.glob(f'{root}/images/{a.split}/*.jpg'))
clip = lambda f: os.path.basename(f)[:-4].rsplit('_', 1)[0]
meta = pd.read_csv(a.meta).set_index('clip')

def n_inst(files):   # số nhãn mỗi lớp, đếm trực tiếp từ file nhãn
    n = dict.fromkeys(NAMES, 0)
    for f in files:
        lab = f.replace('/images/', '/labels/')[:-4] + '.txt'
        if os.path.exists(lab):
            for l in open(lab):
                if l.strip(): n[int(l.split()[0])] += 1
    return n

model, rows = YOLO(a.weights), []
for cond in ['all', 'day', 'night']:
    lst = imgs if cond == 'all' else [f for f in imgs if meta.loc[clip(f), 'condition'] == cond]
    if not lst: continue
    lf = os.path.abspath(f'{out}/{a.split}_{cond}.txt')
    open(lf, 'w').write('\n'.join(lst) + '\n')
    yml = f'{out}/data_{cond}.yaml'
    yaml.safe_dump({'path': root, 'train': lf, 'val': lf, 'names': NAMES}, open(yml, 'w'))
    m = model.val(data=yml, imgsz=a.imgsz, plots=(cond == 'all'), verbose=False,
                  project=out, name=f'run_{cond}', exist_ok=True)
    cnt = n_inst(lst)
    rows.append(dict(cond=cond, cls='ALL', imgs=len(lst), inst=sum(cnt.values()),
                     P=m.box.mp, R=m.box.mr, mAP50=m.box.map50, mAP50_95=m.box.map))
    for k, ci in enumerate(m.box.ap_class_index):
        p, r, ap50, ap = m.box.class_result(k)
        rows.append(dict(cond=cond, cls=NAMES[int(ci)], imgs=len(lst), inst=cnt[int(ci)],
                         P=p, R=r, mAP50=ap50, mAP50_95=ap))
df = pd.DataFrame(rows).round(3)
df.to_csv(f'outputs/det_{a.tag}.csv', index=False)
print(df.to_string(index=False))