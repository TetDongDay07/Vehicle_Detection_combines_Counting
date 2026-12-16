# Đếm phương tiện qua vạch trên video đường phố Việt Nam

Hệ thống phát hiện, theo dõi và **đếm phương tiện cắt qua một vạch** trong video giao thông tự quay ở Việt Nam (ban ngày và ban đêm, nhiều xe máy). Mô hình YOLOv8s được fine-tune trên dữ liệu tự thu thập, kết hợp ByteTrack để gán ID cho từng xe, và có giao diện Streamlit để tải video, đặt vạch đếm và so sánh mô hình.

[Link_streamlit](https://vehicle-detection-07.streamlit.app/)



## Điểm chính

- **Dữ liệu tự thu thập:** 54 video (khoảng 20 giây mỗi video), góc quay chéo từ trên xuống, ngày và đêm xấp xỉ 50/50, quay ở khoảng chục địa điểm.
- **Bài toán khó của đường phố Việt Nam:** mật độ xe máy rất cao, xe máy bật đèn ban đêm, xe bị che khuất.
- **Fine-tune thay vì dùng mô hình COCO sẵn có:** xe máy được phát hiện tốt hơn nhiều (mAP50 cua motorcycle
- **Đánh giá ở mức sự kiện đếm** (có xe đi qua vạch hay không, đúng lớp, đúng hướng), không chỉ mAP phát hiện.
- **Giao diện Streamlit** có chế độ so sánh mô hình fine-tune với mô hình COCO gốc trên cùng video và cùng vạch.

## Pipeline

```mermaid
flowchart LR
    A[Video tự quay] --> B[Tách khung hình<br/>chia train/val/test theo clip]
    B --> C[Gán nhãn trên Roboflow<br/>Auto Label]
    C --> D[Fine-tune YOLOv8s<br/>Colab T4, imgsz 960]
    D --> E[Phát hiện + ByteTrack]
    E --> F[Đếm qua vạch<br/>majority vote lớp]
    F --> G[CSV sự kiện + video có chú thích]
    F --> H[Streamlit]
```

## Dữ liệu

| Tập   | Số khung hình |
| ----- | ------------- |
| train | 610           |
| val   | 68            |
| test  | 194           |

- **5 lớp:** `motorcycle`, `car`, `bus`, `truck`, `bicycle`.
- **Chia theo clip, không chia theo khung hình**, để các khung hình của cùng một video không rơi vào cả train lẫn val/test (tránh rò rỉ dữ liệu).
- **Nhãn phát hiện** được tạo bằng nhãn nháp từ mô hình kết hợp tính năng Auto Label của Roboflow.
- **Nhãn đếm (ground truth) làm tay:** mỗi clip có một file `time, class, direction` ghi lại từng xe cắt qua vạch. Đây là cơ sở của đánh giá đếm và đáng tin hơn nhãn phát hiện.
- **Dữ liệu không công khai** (video có thể chứa biển số và khuôn mặt), nên repo không chứa video hay ảnh gốc.

## Mô hình và huấn luyện

|                |                                                                              |
| -------------- | ---------------------------------------------------------------------------- |
| Mô hình nền    | YOLOv8s (COCO pretrained)                                                    |
| Kích thước ảnh | 960                                                                          |
| Epoch          | tối đa 60, dừng sớm với `patience=15` (dừng ở epoch 38, tốt nhất ở epoch 23) |
| Batch / seed   | 16 / 36                                                                      |
| Phần cứng      | Google Colab, GPU T4, khoảng 0,34 giờ                                        |
| Phiên bản      | `ultralytics==8.4.218`                                                       |

Notebook huấn luyện: [`notebooks/train_colab.ipynb`](notebooks/train_colab.ipynb). Log và đồ thị của lần train: [`training_y8s_960`](training/y8s_960/). Notebook cần gói dữ liệu `colab_pkg.zip` (không công khai) nên không chạy lại hoàn toàn được nếu thiếu dữ liệu.

Trọng số:  [models/best.pt].

## Kết quả

### Detection
**Fine-tune so với YOLOv8s COCO gốc (xe máy và ô tô, tập val)**

|                         | Fine-tune | COCO gốc |
| ----------------------- | --------- | -------- |
| Xe máy, ban ngày, mAP50 | 0,911     | 0,542    |
| Xe máy, ban đêm, mAP50  | 0,966     | 0,498    |
| Ô tô, ban ngày, mAP50   | 0,817     | 0,913    |
| Ô tô, ban đêm, mAP50    | 0.93      | 0.928    |

Fine-tune cải thiện lớn ở xe máy, nhưng ô tô ban ngày lại kém hơn mô hình COCO gốc một chút. Một phần chênh lệch ở xe máy đến từ quy ước hộp (nhãn của dự án bao cả người lái), nên đánh giá đếm ở bên dưới là thước đo công bằng hơn vì không phụ thuộc quy ước hộp.

**Detection trên tập test**

| Lớp        | Số mẫu | P     | R     | mAP50 | mAP50-95 |
| ---------- | ------ | ----- | ----- | ----- | -------- |
| motorcycle | 2461   | 0.947 | 0.856 | 0.931 | 0.721    |
| car        | 1645   | 0.919 | 0.758 | 0.879 | 0.653    |
| bus        | 59     | 0.748 | 0.353 | 0.511 | 0.313    |
| truck      | 245    | 0.582 | 0.555 | 0.567 | 0.456    |
| bicycle    | 31     | 0.493 | 0.290 | 0.270 | 0.211    |
| **Tất cả** | 4441   | 0.738 | 0.563 | 0.632 | 0.471    |

Các class chính như xe máy, ô tô có metrics ở mức tốt, còn các class phụ như xe bus, xe tải, xe đạp có thông số nhìn qua có vẻ khá tệ. Một phần lí do có thể là 
- Mô hình đoán nhầm thành các class chính khi phương tiện đó ở xa.
- Dữ liệu khi train cũng chỉ quay trên đường phố Việt Nam, nên xe máy và ô tô chiếm đa số, các class còn lại có ít trong tập train hơn nên mô hình cũng khó phân biệt hơn.
Các metrics sẽ được cải thiện ở phần Counting do lúc này, các xe cần phải đi qua các vạch thì mới được tính, giúp giảm khả năng bị đoán nhầm khi ở xa. 


### Counting 

Một sự kiện đếm của mô hình được tính là đúng khi khớp một sự kiện ground truth trong khoảng ±1,5 giây, cùng lớp và cùng hướng.

| Mô hình            | Tập  | Precision                             | Recall              |
| ------------------ | ---- | ------------------------------------- | ------------------- |
| COCO chưa Finetune | Test | 0.914<!-- TODO: điền số chính xác --> | 0.802 <!-- TODO --> |
| Sau Finetune       | Test | 0.938<!-- TODO -->                    | 0.918<!-- TODO -->  |

Trước khi chỉnh, phần lớn sự kiện bị bỏ sót là xe máy (đặc biệt là khi trời tối) và các xe bị che khuất rồi bị đổi ID. Việc finetune cùng với tăng `track_buffer` lên 60 khung (khoảng 2 giây ở stride 2 và 60 fps) giữ ID qua thời gian bị che và khắc phục đa số các trường hợp này.

**Cấu hình đếm (đóng băng)**

| Tham số    | Giá trị                                        |
| ---------- | ---------------------------------------------- |
| `imgsz`    | 960                                            |
| `conf`     | 0,10                                           |
| `stride`   | 2                                              |
| `tracker`  | [bytetrack_custom.yaml](bytetrack_custom.yaml) |
| `min_hits` | 5                                              |
| NMS        | `agnostic_nms=True `                           |
- Tham số `agnostic_nms=True` giúp loại bỏ các bounding box khác class của cùng 1 đối tượng, tránh trường hợp 1 đối tượng lại có cả 2 class cùng tồn tại
- Trong [bytetrack_custom.yaml](bytetrack_custom.yaml), `track_buffer` được tăng từ 30 (mặc định) lên 60, giúp tăng thời gian lưu trữ của các track có conf thấp để ghép nối lại sau này, từ đó giúp giảm tình trạng bị mất giấu đối tượng sau khi bị che lấp. Điều này cũng tiềm ẩn rủi ro bị ID switch nếu các xe đứng quá sát nhau, nhưng trong quá trình kiểm tra, không thấy sự xuất hiện của hiện tượng này. 
- Tham số `fuse_score: True` trong [bytetrack_custom.yaml](bytetrack_custom.yaml) giúp kết hợp cả Conf và IoU khi tính chi phí ghép nối
## Cách đếm hoạt động

1. YOLO phát hiện, ByteTrack gán ID mỗi xe qua các khung hình.
2. Với mỗi track, kiểm tra tâm hộp đã **đổi phía** của vạch chưa (dấu của tích có hướng) và có nằm trong đoạn vạch (hình chiếu thuộc 0 đến 1).
<img src="assets/Math.png" alt="Math" width="600" />
3. Track phải xuất hiện ít nhất `min_hits` khung mới được đếm, để loại bỏ track nhiễu.
4. Mỗi track được đếm **đúng một lần**. Lớp của xe lấy theo **số đông** trên toàn quỹ đạo, tránh nhãn nhảy lớp giữa các khung. Hướng ('down' hoặc 'up') theo chiều cắt qua vạch.

## Cài đặt

Yêu cầu: Python 3.13 (đã thử trên 3.13.7) và `ffmpeg` (`sudo apt install ffmpeg`).

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Đặt trọng số vào `models/best.pt` (fine-tune) và `models/yolov8s.pt` (COCO, dùng cho chế độ so sánh).

## Sử dụng

### Giao diện Streamlit

```bash
streamlit run app.py
```

Tải video lên, kéo thanh trượt để đặt vạch đếm (có xem trước trên khung hình đầu), chọn mô hình và bấm **Chạy đếm**. Bật **So sánh** để chạy cả mô hình fine-tune lẫn COCO gốc trên cùng video và vạch.

<img src="assets/Step1.png" alt="Giao diện đếm phương tiện qua vạch" width="600" />
<img src="assets/Step2.png" alt="Giao diện đếm phương tiện qua vạch" width="600" />

### Dòng lệnh

```bash
python scripts/count_baseline.py \
    --video data/videos/<clip>.mp4 \
    --line 0.05 0.50 0.95 0.50 \
    --weights models/best.pt
```

`--line x1 y1 x2 y2` theo tỉ lệ 0 đến 1 của khung hình. Kết quả: `outputs/count/<clip>.mp4` (video có hộp, vạch, bộ đếm) và `outputs/count/<clip>_events.csv` với các cột `time, track_id, class, direction`.

### Dùng như thư viện

```python
from src.counting import CountConfig, process_video

df, out = process_video("clip.mp4", (0.05, 0.5, 0.95, 0.5),
                        weights="models/best.pt", cfg=CountConfig(),
                        out_path="result.mp4", progress_cb=print)
```

### Đánh giá

```bash
# Đếm: so sánh sự kiện với ground truth, theo từng clip và điều kiện ngày/đêm
python scripts/eval_counts_all.py --weights models/best.pt --classes 0 1 2 3 4 --tag ft_val --split val

# Phát hiện: mAP theo lớp, tách ngày/đêm
python scripts/eval_det.py --weights models/best.pt --split val --tag ft_val
```

## Cấu trúc thư mục

```
Vehicle-Detection/
├── app.py   # giao diện Streamlit     
├── assets    
├── src/
    └── counting.py         # Đếm phương tiện qua vạch
├── scripts/                # Chứa các file script linh tinh
├── models/ 
	├── best.pt
	└── yolov8s.pt
├── data/                   # data.yaml, video mẫu, đáp án đếm tay
├── notebooks/  
	└── train_colab.ipynb   # File notebook mẫu, dùng để train trên Google Colab
├── .streamlit/config.toml
├── requirements.txt
├── note/                   # ghi lại hành trình
├── test/                   # để test counting trên mock data
├── training_y8s_960/       # ghi lại kết quả sau khi train (confusion_matrix, csv_file)
├── bytetrack_custom.yaml   # file cấu hình bytetrack
├── packages.txt
└── README.md
```

## Phân tích lỗi và hạn chế

- **Xe buýt bị nhầm thành xe tải.** Khoảng 70% xe buýt thật trong val bị dự đoán là `truck`, phần lớn là xe buýt ở xa, nhỏ trong khung hình. Recall của lớp bus chỉ 0,13. Cần thêm mẫu xe buýt ở nhiều khoảng cách.
- **Lớp ít mẫu:** val chỉ có 1 xe đạp và 23 xe buýt, nên chỉ số các lớp này không ổn định. Không nên kết luận chắc chắn từ chúng.
- **Dữ liệu nhỏ và hẹp:** 54 clip, khoảng chục địa điểm, một góc quay. Chưa kiểm chứng với góc quay, thời tiết (mưa) và camera khác.
- **Chọn mô hình theo val:** `best.pt` được chọn theo val, nên số trên val hơi lạc quan; số trên test là thước đo chính.
- **Che khuất kéo dài:** khi xe bị che lâu hơn `track_buffer`, ID vẫn có thể bị đổi và xe bị đếm thiếu hoặc đếm đôi.
- **Dùng chung mô hình khi triển khai:** mô hình được cache và dùng chung giữa các phiên, nên app chỉ phù hợp cho một người dùng mỗi lúc nếu không có khóa.



## Giấy phép và quyền riêng tư

- Dự án dùng thư viện [Ultralytics](https://github.com/ultralytics/ultralytics) theo giấy phép **AGPL-3.0**. Mã nguồn của dự án được công khai theo giấy phép tương thích. <!-- TODO: chọn và thêm file LICENSE cho repo -->
- Video và ảnh gốc không được công khai vì có thể chứa biển số xe và khuôn mặt.


