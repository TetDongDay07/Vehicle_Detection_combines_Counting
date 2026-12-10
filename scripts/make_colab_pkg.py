"""Đóng gói dữ liệu để tải lên Colab: chỉ ảnh ĐÃ có nhãn, mặc định KHÔNG gồm tập test.
Cấu trúc đầu ra: images/{train,val}, labels/{train,val}, data.yaml, và file .zip
Chạy: python scripts/make_kaggle_pkg.py            # train + val
      python scripts/make_kaggle_pkg.py --with_test  # thêm test (chỉ khi chốt cấu hình cuối)
"""
import argparse, os, shutil, sys

ap = argparse.ArgumentParser()
ap.add_argument('--yolo', default='data/yolo')
ap.add_argument('--out', default='data/colab_pkg')
ap.add_argument('--with_test', action='store_true')
a = ap.parse_args()

splits = ['train', 'val'] + (['test'] if a.with_test else [])
shutil.rmtree(a.out, ignore_errors=True)
for s in splits:
    lst = [l.strip() for l in open(f'{a.yolo}/{s}.txt') if l.strip()]
    if not lst: sys.exit(f'{a.yolo}/{s}.txt rỗng, hãy chạy import_roboflow.py trước')
    os.makedirs(f'{a.out}/images/{s}'); os.makedirs(f'{a.out}/labels/{s}')
    for rel in lst:                                        # dạng ./images/train/xxx.jpg
        stem = os.path.splitext(os.path.basename(rel))[0]
        shutil.copy(os.path.join(a.yolo, rel), f'{a.out}/images/{s}/{stem}.jpg')
        shutil.copy(f'{a.yolo}/labels/{s}/{stem}.txt', f'{a.out}/labels/{s}/{stem}.txt')
    print(f'{s:5s} {len(lst)} ảnh')

with open(f'{a.out}/data.yaml', 'w') as f:
    f.write('path: .\ntrain: images/train\nval: images/val\n' + ('test: images/test\n' if a.with_test else '')
            + 'names:\n  0: motorcycle\n  1: car\n  2: bus\n  3: truck\n  4: bicycle\n')
z = shutil.make_archive(a.out, 'zip', a.out)
print(f'Đã tạo {z} ({os.path.getsize(z) / 1e6:.1f} MB)')