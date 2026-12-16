import os
import shutil
import sys
import tempfile
from pathlib import Path

import cv2
import streamlit as st
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from src.counting import CountConfig, process_video, reencode_h264

st.set_page_config(page_title="Đếm phương tiện", layout="wide")
st.title("Đếm phương tiện qua vạch")

ASSETS = ROOT / "assets"


def show_asset(name, kind="image", caption=None):
    """Hiện file minh họa nếu có, bỏ qua nếu thiếu để app không bị lỗi."""
    p = ASSETS / name
    if not p.exists():
        return
    if kind == "video":
        st.video(str(p))
    else:
        st.image(str(p), caption=caption, use_container_width=True)


def show_guide():
    # Mở sẵn khi chưa có video, tự thu gọn sau khi người dùng đã tải video lên
    with st.expander("📖 Hướng dẫn sử dụng", expanded="video_path" not in st.session_state):
        t1, t2, t3 = st.tabs(["Các bước", "Video minh họa", "Quay video thế nào"])
        with t1:
            st.markdown(
                """
1. **Tải video** (mp4, mov, avi; tối đa 60 giây) ở khung bên dưới, hoặc bấm *Dùng video mẫu*.
2. **Đặt vạch đếm**: chọn một mẫu vạch rồi bấm *Áp dụng*, hoặc kéo bốn thanh trượt `x1, y1, x2, y2`.
   Đường màu đỏ trên ảnh là vạch; chấm xanh lá là điểm đầu, chấm xanh lơ là điểm cuối.
3. **Chọn mô hình** ở thanh bên. Bật *So sánh* để chạy cả mô hình fine-tune lẫn COCO gốc.
4. Bấm **Chạy đếm** và chờ thanh tiến độ. Kết quả gồm video có chú thích, biểu đồ và bảng sự kiện (có nút tải CSV).
"""
            )
        
        with t2:
            show_asset("demo.mp4", kind="video")
            if not (ASSETS / "demo.mp4").exists():
                st.info("Chưa có video minh họa.")
        with t3:
            st.markdown(
                """
- Camera **cố định**, không rung, quay chéo từ trên cao xuống.
- Đặt vạch ở đoạn xe **đi rõ và không bị che nhiều**, vuông góc với hướng xe chạy.
- Tránh đặt vạch sát mép khung hình hoặc chỗ xe đứng yên lâu (đèn đỏ), vì xe dừng sát vạch dễ bị đếm nhầm.
- Ban đêm vẫn dùng được thoải mái.
- Video **ngắn** (dưới 60 giây) sẽ xử lý nhanh hơn.
"""
            )


show_guide()

DEFAULT_WEIGHTS = {
    "Fine-tune (best.pt)": ROOT / "models/best.pt",
    "COCO (yolov8s.pt)": ROOT / "models/yolov8s.pt",
}

LINE_PRESETS = {
    "Ngang (50% khung hình)": (0.05, 0.50, 0.95, 0.50),
    "Chéo (trái cao → phải thấp)": (0.05, 0.45, 0.95, 0.70),
    "Chéo (trái thấp → phải cao)": (0.05, 0.70, 0.95, 0.45),
    "Dọc (giữa khung hình)": (0.50, 0.10, 0.50, 0.90),
}

MAX_SEC = 60

@st.cache_resource
def load_model(path: str):
    from ultralytics import YOLO
    return YOLO(path)


def first_frame(path: str):
    cap = cv2.VideoCapture(path)
    dur = cap.get(cv2.CAP_PROP_FRAME_COUNT) / (cap.get(cv2.CAP_PROP_FPS) or 30)
    if dur > MAX_SEC:
        st.error(f"Video dài {dur:.0f}s, bản demo chỉ nhận tối đa {MAX_SEC}s.")
        st.stop()
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None


def cleanup_dir(dir_path: str | None):
    if dir_path and os.path.exists(dir_path):
        shutil.rmtree(dir_path, ignore_errors=True)


# ---- Thanh bên: cấu hình ----
with st.sidebar:
    st.header("Cấu hình mô hình")
    available_weights = {k: str(v) for k, v in DEFAULT_WEIGHTS.items() if v.exists()}

    custom_pt = st.file_uploader("Tải trọng số ngoài (.pt)", type=["pt"])
    if custom_pt is not None:
        pt_sig = (custom_pt.name, custom_pt.size)
        if st.session_state.get("pt_sig") != pt_sig:
            cleanup_dir(st.session_state.get("pt_tmp"))
            pt_tmp = tempfile.mkdtemp()
            pt_path = os.path.join(pt_tmp, custom_pt.name)
            with open(pt_path, "wb") as f:
                f.write(custom_pt.getbuffer())
            st.session_state.update(pt_sig=pt_sig, custom_pt_path=pt_path, pt_tmp=pt_tmp)
        available_weights[f"Tải lên ({custom_pt.name})"] = st.session_state["custom_pt_path"]

    if not available_weights:
        st.error("Không tìm thấy file trọng số nào trong `models/`. Hãy chép file `.pt` vào thư mục hoặc tải lên ở trên.")
        st.stop()

    wname = st.selectbox("Chọn trọng số", list(available_weights))
    compare = st.checkbox("So sánh fine-tune với COCO (chạy 2 lần, lâu gấp đôi)")
    if compare and any(n not in available_weights for n in DEFAULT_WEIGHTS):
        st.warning("Thiếu `models/best.pt` hoặc `models/yolov8s.pt`, chế độ so sánh sẽ không chạy.")

    st.divider()
    st.header("Tham số xử lý")
    d = CountConfig()
    conf = st.slider("Ngưỡng conf", 0.05, 0.90, d.conf, 0.01,
                 help="Thấp: phát hiện nhiều xe hơn nhưng dễ nhầm. Cao: ít nhầm nhưng bỏ sót xe.")
    stride = st.select_slider("Stride (bỏ khung)", [1, 2, 3, 4], d.stride,
                          help="Xử lý mỗi N khung. Lớn hơn thì nhanh hơn nhưng dễ mất dấu xe.")
    min_hits = st.slider("min_hits", 1, 15, d.min_hits,
                     help="Số khung tối thiểu một xe phải xuất hiện mới được đếm, để loại nhiễu.")
    st.caption(f"imgsz={d.imgsz}, tracker={d.tracker}")

# ---- Tải video ----
SAMPLE = ASSETS / "sample.mp4"

up = st.file_uploader("Chọn video", type=["mp4", "mov", "avi"])
if SAMPLE.exists() and st.button("Hoặc dùng video mẫu"):
    st.session_state["sample_mode"] = True
if up is not None:
    st.session_state["sample_mode"] = False

if up is not None:
    name, size, data = up.name, up.size, up.getbuffer()
elif st.session_state.get("sample_mode"):
    name, size, data = SAMPLE.name, SAMPLE.stat().st_size, SAMPLE.read_bytes()
else:
    st.info("Hãy tải một video lên hoặc dùng video mẫu để bắt đầu.")
    st.stop()

file_sig = (name, size)
if st.session_state.get("file_sig") != file_sig:
    cleanup_dir(st.session_state.get("tmp"))
    tmp = tempfile.mkdtemp()
    p = os.path.join(tmp, name)
    with open(p, "wb") as f:
        f.write(data)
    st.session_state.update(file_sig=file_sig, video_path=p, tmp=tmp, result=None)

video_path = st.session_state["video_path"]
frame = first_frame(video_path)
if frame is None:
    st.error("Không đọc được video này. Vui lòng kiểm tra định dạng hoặc codec tệp.")
    st.stop()

# ---- Đặt vạch ----
for key, val in zip(("x1", "y1", "x2", "y2"), LINE_PRESETS["Ngang (50% khung hình)"]):
    st.session_state.setdefault(key, val)

left, right = st.columns([2, 1])
with right:
    st.subheader("Vạch đếm (tỉ lệ 0-1)")
    preset = st.selectbox("Mẫu vạch nhanh", list(LINE_PRESETS))
    if st.button("Áp dụng mẫu vạch", use_container_width=True):
        for key, val in zip(("x1", "y1", "x2", "y2"), LINE_PRESETS[preset]):
            st.session_state[key] = val

    c_x1, c_y1 = st.columns(2)
    x1 = c_x1.slider("x1 (Đầu)", 0.0, 1.0, key="x1", step=0.01)
    y1 = c_y1.slider("y1 (Đầu)", 0.0, 1.0, key="y1", step=0.01)
    c_x2, c_y2 = st.columns(2)
    x2 = c_x2.slider("x2 (Cuối)", 0.0, 1.0, key="x2", step=0.01)
    y2 = c_y2.slider("y2 (Cuối)", 0.0, 1.0, key="y2", step=0.01)

with left:
    H, W = frame.shape[:2]
    prev = frame.copy()
    p1 = (int(x1 * W), int(y1 * H))
    p2 = (int(x2 * W), int(y2 * H))
    thickness = max(2, W // 400)
    cv2.line(prev, p1, p2, (0, 0, 255), thickness)
    cv2.circle(prev, p1, thickness * 2, (0, 255, 0), -1)  # Điểm đầu màu xanh lá
    cv2.circle(prev, p2, thickness * 2, (255, 255, 0), -1)  # Điểm cuối màu xanh lơ
    st.image(cv2.cvtColor(prev, cv2.COLOR_BGR2RGB), caption="Xem trước vạch (Xanh lá: A → Xanh lơ: B)", use_container_width=True)

# ---- Chạy ----
if st.button("Chạy đếm", type="primary"):
    cfg = CountConfig(conf=conf, stride=stride, min_hits=min_hits)

    if compare:
        missing = [n for n in DEFAULT_WEIGHTS if n not in available_weights]
        if missing:
            st.error(f"Chế độ so sánh cần cả hai file trong `models/`. Đang thiếu: {', '.join(missing)}")
            st.stop()
        run_names = list(DEFAULT_WEIGHTS)          # Fine-tune rồi COCO
    else:
        run_names = [wname]

    results = []
    try:
        for i, name in enumerate(run_names):
            model = load_model(available_weights[name])
            raw_out = os.path.join(st.session_state["tmp"], f"result_{i}_raw.mp4")
            bar = st.progress(0.0, text=f"Đang xử lý ({i + 1}/{len(run_names)}): {name}")
            df, out = process_video(
                video_path,
                (x1, y1, x2, y2),
                model=model,
                cfg=cfg,
                out_path=raw_out,
                progress_cb=bar.progress,
            )
            bar.empty()
            with st.spinner("Đang chuyển video sang định dạng phát được trên trình duyệt..."):
                h264_out = reencode_h264(out)
                if h264_out != raw_out and os.path.exists(raw_out):
                    os.remove(raw_out)
            results.append((name, df, h264_out))
        st.session_state["result"] = results
    except Exception as e:
        st.session_state["result"] = None
        st.error(f"Lỗi khi xử lý: {e}")

# ---- Kết quả ----
def show_result(df, out, key=""):
    tab_vid, tab_stat, tab_raw = st.tabs(["Video", "Thống kê", "Sự kiện"])
    with tab_vid:
        st.video(out)
    with tab_stat:
        if df.empty:
            st.write("Không có xe nào qua vạch.")
        else:
            m = st.columns(4)
            m[0].metric("Tổng", len(df))
            for col, cls in zip(m[1:], df["class"].value_counts().index[:3]):
                col.metric(cls, int((df["class"] == cls).sum()))
            st.subheader("Số xe tích lũy theo thời gian")
            cum = (df.assign(n=1).pivot_table(index="time", columns="class", values="n", aggfunc="sum")
                     .fillna(0).cumsum())
            st.line_chart(cum)
            st.subheader("Theo lớp và hướng")
            st.bar_chart(df.groupby(["class", "direction"]).size().unstack(fill_value=0))
    with tab_raw:
        st.dataframe(df, use_container_width=True)
        st.download_button("Tải events.csv", df.to_csv(index=False).encode(), "events.csv", "text/csv", key=f"dl{key}")

results = st.session_state.get("result")
if isinstance(results, list) and results:      # isinstance để bỏ qua kết quả định dạng cũ còn trong session
    st.divider()
    if len(results) == 1:
        name, df, out = results[0]
        show_result(df, out, key="0")
    else:
        table = pd.DataFrame({name: df["class"].value_counts() for name, df, _ in results}).fillna(0).astype(int)
        table.loc["TỔNG"] = table.sum()
        st.subheader("Số xe đếm được theo lớp")
        st.dataframe(table, use_container_width=True)

        cols = st.columns(len(results))
        for i, (col, (name, df, out)) in enumerate(zip(cols, results)):
            with col:
                st.markdown(f"**{name}**")
                show_result(df, out, key=str(i))