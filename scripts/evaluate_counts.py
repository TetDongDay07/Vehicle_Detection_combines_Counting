import pandas as pd


def totals(gt, pred):
    t = pd.concat([gt.groupby('class').size().rename('gt'), pred.groupby('class').size().rename('pred')], axis=1).fillna(0).astype(int)
    t['err'] = t['pred'] - t['gt']
    t['err_%'] = (100 * t['err'] / t['gt'].where(t['gt'] > 0)).round(1) 
    return t

def match_events(gt, pred, tol=1.5, by_class=True, by_dir=True):
    used, tp = set(), 0
    for _, g in gt.sort_values('time').iterrows():
        m = (pred['time'] - g['time']).abs() <= tol
        if by_class: m &= pred['class'] == g['class']
        if by_dir:   m &= pred['direction'] == g['direction']
        cand = pred[m & ~pred.index.isin(used)]
        if len(cand):
            used.add((cand['time'] - g['time']).abs().idxmin()); tp += 1
    return {'TP': tp, 'FP': len(pred) - tp, 'FN': len(gt) - tp}

