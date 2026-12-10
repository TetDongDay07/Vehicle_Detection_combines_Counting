import glob, os, pandas as pd
meta = pd.read_csv('data/splits.csv').set_index('clip')
rows = []
for s in ['train', 'val', 'test']:
    for f in glob.glob(f'data/yolo/labels/{s}/*.txt'):
        clip = os.path.basename(f)[:-4].rsplit('_', 1)[0]
        rows.append({'split': s, 'cond': meta.loc[clip, 'condition'], 'boxes': sum(1 for l in open(f) if l.strip())})
d = pd.DataFrame(rows)
print(d.groupby(['split', 'cond'])['boxes'].agg(frames='count', boxes='sum', per_frame='mean').round(1))