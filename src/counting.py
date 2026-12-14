"""Đếm phương tiện qua vạch trong video.

Dùng chung cho dòng lệnh (scripts/count_baseline.py, scripts/eval_counts_all.py) và giao diện Streamlit (app.py).
Logic đếm giữ NGUYÊN so với bản count_baseline.py trước khi tách: cùng ByteTrack (agnostic_nms), cùng quy tắc cắt vạch,
cùng bỏ phiếu lớp theo quỹ đạo, nên kết quả phải trùng với bản cũ khi dùng cùng tham số.
"""
from __future__ import annotations

import os
import shutil
import subprocess
from collections import Counter, defaultdict
from dataclasses import dataclass

import cv2
import numpy as np
import pandas as pd

FONT = cv2.FONT_HERSHEY_SIMPLEX
COLORS = {'motorcycle': (0, 165, 255), 'car': (0, 220, 0), 'bus': (255, 120, 0),
          'truck': (0, 0, 255), 'bicycle': (255, 0, 255)}                 # BGR, theo TÊN lớp
EVENT_COLS = ['time', 'track_id', 'class', 'direction']


@dataclass
class CountConfig:
    """Cấu hình đếm. Giá trị mặc định lấy từ eval_counts_all.py"""
    classes: tuple | None = None      # None: tự giữ các lớp có TÊN là xe (COLORS), đúng cho cả COCO lẫn mô hình fine-tune
    conf: float = 0.1
    imgsz: int = 960
    stride: int = 2
    tracker: str = 'bytetrack_custom.yaml'
    min_hits: int = 5


def select_classes(names, classes=None):
    """Chỉ số lớp cần giữ. Chọn theo TÊN lớp nên không còn nhầm giữa chỉ số COCO và chỉ số mô hình fine-tune."""
    if classes:
        return list(classes)
    items = names.items() if isinstance(names, dict) else enumerate(names)
    keep = [int(c) for c, n in items if n in COLORS]
    if not keep:
        raise ValueError(f'Mô hình không có lớp xe nào trong {list(COLORS)}: {names}')
    return keep


class LineCrossCounter:
    """Lõi đếm thuần túy (không phụ thuộc YOLO hay OpenCV, nên kiểm thử được).

    Mỗi khung gọi update(t, tracks) với tracks = [(track_id, cx, cy, class_id), ...].
    Một track được đếm đúng một lần khi tâm hộp đổi phía của vạch A-B, nằm trong đoạn AB,
    và đã xuất hiện ít nhất min_hits khung.
    """
    def __init__(self, A, B, min_hits=5):
        self.A, self.B, self.min_hits = np.asarray(A, float), np.asarray(B, float), min_hits
        self.last_side, self.hits, self.votes, self.counted = {}, Counter(), defaultdict(Counter), set()

    def _side(self, p):
        A, B = self.A, self.B
        return np.sign((B[0] - A[0]) * (p[1] - A[1]) - (B[1] - A[1]) * (p[0] - A[0]))   # tích có hướng

    def _along(self, p):
        d = self.B - self.A
        return np.dot(p - self.A, d) / np.dot(d, d)                                      # 0..1: nằm trong đoạn vạch

    def label(self, tid):
        """Lớp theo số đông trên quỹ đạo (chỉ số lớp)."""
        return self.votes[tid].most_common(1)[0][0]

    def update(self, t, tracks):
        events = []
        for tid, cx, cy, c in tracks:
            p = np.array([cx, cy]); self.hits[tid] += 1; self.votes[tid][c] += 1; s = self._side(p)
            if (tid in self.last_side and s != 0 and s != self.last_side[tid] and tid not in self.counted
                    and 0 <= self._along(p) <= 1 and self.hits[tid] >= self.min_hits):
                events.append({'time': round(t, 2), 'track_id': tid, 'class_id': self.label(tid),
                               'direction': 'down' if s > 0 else 'up'})
                self.counted.add(tid)
            if s != 0:
                self.last_side[tid] = s
        return events


def draw_box(frame, x1, y1, x2, y2, text, color, scale, thick):
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thick)
    (tw, th), base = cv2.getTextSize(text, FONT, scale, thick)
    y0 = max(y1, th + base + 2)                                   # không để nhãn tràn khỏi mép trên khung
    cv2.rectangle(frame, (x1, y0 - th - base - 2), (x1 + tw + 6, y0), color, -1)
    lum = 0.114 * color[0] + 0.587 * color[1] + 0.299 * color[2]
    cv2.putText(frame, text, (x1 + 3, y0 - base), FONT, scale, (0, 0, 0) if lum > 140 else (255, 255, 255), thick)


def draw_counts(frame, events, scale, thick):
    for i, (name, n) in enumerate(Counter(e['class'] for e in events).items()):
        p, col = (15, int(45 * scale) + i * int(52 * scale)), COLORS.get(name, (200, 200, 200))
        cv2.putText(frame, f'{name}: {n}', p, FONT, scale * 1.1, (0, 0, 0), thick + 3)     # viền đen cho dễ đọc
        cv2.putText(frame, f'{name}: {n}', p, FONT, scale * 1.1, col, thick)


def process_video(video_path, line, weights=None, model=None, cfg=None, out_path=None, progress_cb=None, every=5):
    """Chạy phát hiện, theo dõi và đếm trên một video.

    line        : (x1, y1, x2, y2) theo tỉ lệ 0-1 của khung hình
    weights     : đường dẫn trọng số (bỏ qua nếu truyền model đã nạp sẵn, ví dụ model lưu bằng st.cache_resource)
    out_path    : nếu có, ghi video có hộp, vạch và bộ đếm (mp4v; dùng reencode_h264 để phát trên trình duyệt)
    progress_cb : hàm nhận tiến độ 0..1, gọi mỗi `every` khung
    Trả về (events_df, out_path). events_df có các cột time, track_id, class, direction.
    """
    cfg = cfg or CountConfig()
    if model is None:
        if weights is None:
            raise ValueError('Cần weights hoặc model')
        from ultralytics import YOLO                              # nhập muộn để import module này nhanh và dễ kiểm thử
        model = YOLO(weights)
    model.predictor = None        # xoá trạng thái tracker của lần chạy trước (bắt buộc khi dùng lại một model cho nhiều video)
    names = model.names
    classes = select_classes(names, cfg.classes)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f'Không mở được video: {video_path}')
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    W, H, total = int(cap.get(3)), int(cap.get(4)), int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    A = (line[0] * W, line[1] * H); B = (line[2] * W, line[3] * H)
    counter = LineCrossCounter(A, B, cfg.min_hits)
    scale, thick = max(0.6, W / 1920 * 0.9), max(1, round(W / 1920 * 2))     # cỡ chữ và nét vẽ theo độ phân giải

    writer = None
    if out_path:
        os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
        writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*'mp4v'), fps / cfg.stride, (W, H))

    events, k = [], 0
    try:
        for r in model.track(source=video_path, tracker=cfg.tracker, imgsz=cfg.imgsz, conf=cfg.conf, classes=classes,
                             vid_stride=cfg.stride, stream=True, persist=True, verbose=False, agnostic_nms=True):
            t = k * cfg.stride / fps; k += 1
            tracks = []
            if r.boxes.id is not None:
                for (cx, cy, w, h), tid, c in zip(r.boxes.xywh.cpu().numpy(), r.boxes.id.int().tolist(),
                                                  r.boxes.cls.int().tolist()):
                    tracks.append((tid, cx, cy, w, h, c))
            for e in counter.update(t, [(tid, cx, cy, c) for tid, cx, cy, w, h, c in tracks]):
                events.append({'time': e['time'], 'track_id': e['track_id'], 'class': names[e['class_id']],
                               'direction': e['direction']})
            if writer is not None:
                frame = r.orig_img.copy()
                for tid, cx, cy, w, h, c in tracks:
                    name = names[counter.label(tid)]
                    draw_box(frame, int(cx - w / 2), int(cy - h / 2), int(cx + w / 2), int(cy + h / 2),
                             f'{name} {tid}', COLORS.get(name, (200, 200, 200)), scale, thick)
                cv2.line(frame, tuple(int(v) for v in A), tuple(int(v) for v in B), (0, 0, 255), 2)
                draw_counts(frame, events, scale, thick)
                writer.write(frame)
            if progress_cb and total and k % every == 0:
                progress_cb(min(1.0, k * cfg.stride / total))
    finally:
        if writer is not None:
            writer.release()
    if progress_cb:
        progress_cb(1.0)
    return pd.DataFrame(events, columns=EVENT_COLS), out_path


def reencode_h264(src, dst=None):
    """Mã hóa lại video sang H.264 để trình duyệt (Streamlit) phát được; mp4v của OpenCV thường không phát được.
    Trả về đường dẫn file mới. Nếu máy không có ffmpeg thì trả về src (cài bằng: sudo apt install ffmpeg)."""
    ff = shutil.which('ffmpeg')
    if ff is None:
        return src
    dst = dst or os.path.splitext(src)[0] + '_h264.mp4'
    subprocess.run([ff, '-y', '-loglevel', 'error', '-i', src, '-vcodec', 'libx264', '-pix_fmt', 'yuv420p',
                    '-preset', 'veryfast', '-crf', '23', '-movflags', '+faststart', dst], check=True)
    return dst