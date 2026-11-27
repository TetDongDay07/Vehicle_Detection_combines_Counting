import cv2, sys
for path in sys.argv[1:]:
    print(path)
    cap = cv2.VideoCapture(path)
    assert cap.isOpened(), f'Không mở được {path}'
    fps = cap.get(cv2.CAP_PROP_FPS); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f'{path}: {w}x{h}, {fps:.1f} fps, {n} khung, {n/fps:.1f} giây')
    ok, frame = cap.read()
    cv2.imwrite(path.rsplit('.', 1)[0] + '_frame0.jpg', frame)     # khung đầu, dùng để chọn vạch đếm ở buổi sau