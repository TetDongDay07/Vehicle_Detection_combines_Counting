"""Đếm xe qua vạch cho MỘT video (bản mỏng gọi src/counting.py).
Chạy:    python scripts/count_baseline.py --video data/videos/<clip>.mp4 --line 0.05 0.5 0.95 0.5 --weights models/best.pt
"""
import argparse, os, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.counting import CountConfig, process_video

d = CountConfig()                                         # giá trị mặc định lấy từ một nơi duy nhất
ap = argparse.ArgumentParser()
ap.add_argument('--video', required=True); ap.add_argument('--weights', default='models/best.pt')
ap.add_argument('--line', type=float, nargs=4, required=True, help='x1 y1 x2 y2 theo tỉ lệ 0-1')
ap.add_argument('--classes', type=int, nargs='+', default=None,
                help='chỉ số lớp cần giữ; bỏ trống = tự chọn theo TÊN lớp (đúng cho cả COCO lẫn mô hình fine-tune)')
ap.add_argument('--conf', type=float, default=d.conf); ap.add_argument('--stride', type=int, default=d.stride)
ap.add_argument('--imgsz', type=int, default=d.imgsz); ap.add_argument('--tracker', default=d.tracker)
ap.add_argument('--min_hits', type=int, default=d.min_hits)
ap.add_argument('--out_dir', default='outputs/count'); ap.add_argument('--no_video', action='store_true')
a = ap.parse_args()

cfg = CountConfig(classes=tuple(a.classes) if a.classes else None, conf=a.conf, imgsz=a.imgsz,
                  stride=a.stride, tracker=a.tracker, min_hits=a.min_hits)
name = os.path.splitext(os.path.basename(a.video))[0]
os.makedirs(a.out_dir, exist_ok=True)
df, _ = process_video(a.video, a.line, weights=a.weights, cfg=cfg,
                      out_path=None if a.no_video else f'{a.out_dir}/{name}.mp4')
df.to_csv(f'{a.out_dir}/{name}_events.csv', index=False)
print(df.groupby(['class', 'direction']).size() if len(df) else 'không có sự kiện nào')