- Đánh nhãn hoàn tất với 5 class car, bicycle, motorcycle, bus, truck
- Xuất file dữ liệu đánh nhãn bằng auto tool từ roboflow
- Finetune model yolov8s, sử dụng dữ liệu đã đánh nhãn
- Tinh chỉnh hyperparameter như track_buffer, conf, track_low_thres để tăng khả năng mô hình dự đoán vẫn đúng phương tiện dù đã bị che lấp một khoảng thời gian
- Chạy kết quả cuối cùng trên tập test bằng `python scripts/eval_counts_all.py --weights models/best.pt --class 0 1 2 3 4 --tag final_test --split test --tracker bytetrack_custom.yaml`
![alt text](image-1.png)