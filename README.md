# Nhận diện biển số xe Việt Nam (ALPR)

Hệ thống phát hiện và nhận dạng biển số xe Việt Nam theo thời gian thực từ ảnh và video, ứng dụng thị giác máy tính và học sâu.

> Bài tập lớn học phần **Trí tuệ nhân tạo (INFO3005)**, Trường Đại học CMC, năm học 2025–2026.  
> Giảng viên hướng dẫn: ThS. Vũ Việt Vũ. Thực hiện: Nhóm 3.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.5.1-EE4C2C?logo=pytorch&logoColor=white)
![Ultralytics](https://img.shields.io/badge/Ultralytics-YOLOv8%20%7C%2011%20%7C%20RT--DETR-00FFFF)
![PaddleOCR](https://img.shields.io/badge/OCR-PaddleOCR-red)
![LaTeX](https://img.shields.io/badge/Báo_cáo-XeLaTeX-008080?logo=latex&logoColor=white)
![Status](https://img.shields.io/badge/Trạng_thái-Hoàn_thành_thực_nghiệm-brightgreen)

---

## Mục lục

- [Tổng quan](#tổng-quan)
- [Tiến độ thực hiện](#tiến-độ-thực-hiện)
- [Cấu trúc repo](#cấu-trúc-repo)
- [Dữ liệu](#dữ-liệu)
- [Kết quả so sánh mô hình](#kết-quả-so-sánh-mô-hình)
- [Cài đặt và hướng dẫn chạy](#cài-đặt-và-hướng-dẫn-chạy)
- [Biên dịch báo cáo](#biên-dịch-báo-cáo)
- [Thành viên nhóm](#thành-viên-nhóm)
- [Tài liệu tham khảo](#tài-liệu-tham-khảo)

---

## Tổng quan

**Mục tiêu đề tài:**
- Phát hiện vị trí biển số xe ô tô và nhận dạng chính xác ký tự trên biển theo quy chuẩn biển số xe Việt Nam.
- Tích hợp quy trình xử lý video thời gian thực với ByteTrack và cơ chế bỏ phiếu đa khung hình (Adaptive Voting) để hạn chế rung lắc và che khuất.
- So sánh toàn diện 5 mô hình phát hiện đối tượng: **YOLOv8n, YOLOv8s, RT-DETR, YOLO11s và YOLO26s**.

**Kiến trúc xử lý hệ thống (ALPR Pipeline):**

```mermaid
flowchart LR
    A[Ảnh / Video đầu vào] --> B[Phát hiện biển số<br/>YOLOv8 / RT-DETR]
    B -->|BBox + Loại biển| C[Cắt vùng biển số<br/>& Tiền xử lý]
    C --> D[Nhận dạng ký tự<br/>PaddleOCR]
    D --> E[Chuẩn hóa định dạng<br/>Luật Regex biển số VN]
    E --> F[Theo dõi ByteTrack<br/>+ Bầu chọn đa khung hình]
    F --> G[Kết quả hiển thị<br/>CSV log & Video]
```

---

## Tiến độ thực hiện

- [x] **Dữ liệu:** Kiểm tra và làm sạch từ bộ VNLP gốc (`https://github.com/fict-labs/VNLP`, 37.297 ảnh gốc); trích xuất tập ô tô sạch gồm 31.679 ảnh (`19.061` biển 1 dòng, `12.618` biển 2 dòng), loại bỏ 25 ảnh xoay dọc lỗi bbox và chia train/val/test không rò rỉ biển số.
- [x] **Mô hình phát hiện:** Huấn luyện và đánh giá 5 mô hình trên cùng tập test ô tô (3.211 ảnh): YOLOv8n, YOLOv8s, RT-DETR, YOLO11s, YOLO26s.
- [x] **Nhận dạng ký tự (OCR):** Tích hợp PaddleOCR (tương thích đa phiên bản 2.x/3.x, `lang='en'`) kết hợp tiền xử lý ảnh biển số và hậu xử lý quy tắc Việt Nam.
- [x] **Xử lý Video:** Xây dựng cơ chế theo dõi ByteTrack tối ưu hóa tham số kết hợp thuật toán bỏ phiếu có trọng số thích ứng (Adaptive Weighted Voting).
- [x] **Báo cáo khoa học:** Hoàn thiện báo cáo bằng XeLaTeX kèm đầy đủ số liệu và biểu đồ phân tích.

---

## Cấu trúc repo

```text
.
├── bao_cao/                                          # Toàn bộ mã nguồn LaTeX và bản in PDF
│   ├── chapters/                                     # Nội dung các chương 1 đến 5
│   ├── images/                                       # Sơ đồ kiến trúc, logo, hình ảnh thực nghiệm
│   ├── Nhóm 3 - Hệ thống nhận dạng biển số xe ô tô.tex  # File biên dịch chính XeLaTeX
│   └── Nhóm 3 - Hệ thống nhận dạng biển số xe ô tô.pdf  # Bản PDF đồ án hoàn chỉnh
│
├── alpr-project/                       # Mã nguồn và thực nghiệm kỹ thuật
│   ├── configs/                        # Tệp cấu hình hệ thống
│   │   ├── bytetrack_custom.yaml       # Tham số ByteTrack tối ưu
│   │   └── video_pipeline_config.json  # Ngưỡng Adaptive Voting
│   ├── weights/                        # Các checkpoint mô hình (.pt)
│   │   ├── yolov8n.pt                  # YOLOv8n checkpoint
│   │   ├── yolov8s.pt                  # YOLOv8s checkpoint
│   │   ├── bestrtdetr.pt               # RT-DETR checkpoint
│   │   ├── bestyolo11s.pt              # YOLO11s checkpoint
│   │   └── bestyolo26s.pt              # YOLO26s checkpoint
│   ├── src/alpr/                       # Module dùng chung (paths, plate_format, ocr_engine)
│   ├── scripts/                        # Bộ script CLI đầy đủ (check_env, check_dataset, prepare_dataset, demo, batch, video, train, eval)
│   ├── reports/                        # Kết quả thực nghiệm và nhật ký kiểm thử
│   ├── data/samples/                   # Ảnh mẫu ô tô kiểm tra nhanh
│   ├── notebooks/                      # Jupyter Notebooks phân tích và chuẩn bị dữ liệu
│   └── requirements.txt                # Danh sách thư viện Python
│
├── config.json                         # Đường dẫn dữ liệu cục bộ (VNLP gốc & datasets sinh ra)
├── README.md                           # Hướng dẫn tổng quan
└── .gitignore                          # Cấu hình bỏ qua tệp nặng và file tạm
```

---

## Dữ liệu

Nhóm sử dụng **duy nhất** bộ dữ liệu **VNLP (Vietnamese License Plate)** (`https://github.com/fict-labs/VNLP`, 37.297 ảnh gốc gồm 19.086 `one_row`, 12.618 `two_rows`, 5.593 `two_rows_label_xe_may`), lọc bỏ 25 ảnh xoay dọc dị biệt ($H > W$) và tập trung đánh giá cho **31.679 ảnh ô tô** (19.061 biển 1 dòng và 12.618 biển 2 dòng):

| Tập dữ liệu | Tổng ảnh ô tô | Ô tô 1 dòng | Ô tô 2 dòng |
| :--- | :---: | :---: | :---: |
| **Train** | 25.332 | 15.260 | 10.072 |
| **Validation** | 3.136 | 1.873 | 1.263 |
| **Test** | 3.211 | 1.928 | 1.283 |

Đường dẫn dữ liệu được quản lý tập trung qua tệp `config.json` (hoặc biến môi trường `VNLP_ROOT`, `DATASETS_DIR`), không commit dữ liệu ảnh lớn vào Git:
```json
{
  "vnlp_root": "E:/vietnamese-license-plate-recognition/VNLP",
  "datasets_dir": "E:/vietnamese-license-plate-recognition/datasets"
}
```

---

## Kết quả so sánh mô hình

Kết quả kiểm thử 5 mô hình phát hiện (đều cấu hình 1 lớp `license_plate`) bằng `scripts/eval_detectors.py` trên cùng tập test gồm **3.211 ảnh ô tô** (GPU RTX 3050 Laptop 4 GB, `batch=4`, `imgsz=640`, log tại `alpr-project/reports/test_eval_3211.json`):

| Chỉ số đánh giá | YOLOv8n | YOLOv8s | RT-DETR | YOLO11s | YOLO26s |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Precision** | 99,9665% | 99,9676% | 97,5306% | **99,9978%** | 99,9657% |
| **Recall** | **100%** | **100%** | 99,6304% | **100%** | **100%** |
| **mAP@50** | **99,50%** | **99,50%** | 98,4026% | **99,50%** | **99,50%** |
| **mAP@50-95** | 78,7881% | **79,9454%** | 75,5736% | 79,8530% | 79,8698% |
| **Inference (ms)** | **4,63 ms** | 8,93 ms | 42,78 ms | 9,42 ms | 9,65 ms |
| **Số tham số (Params)** | **3.138.003** | 11.135.987 | 32.808.131 | 9.428.179 | 9.948.638 |
| **Dung lượng Checkpoint** | **18,24 MB\*** | 21,47 MB | 63,15 MB | **18,27 MB** | 57,42 MB\* |

*\*Ghi chú: Tệp `yolov8n.pt` (18,24 MB) và `bestyolo26s.pt` (57,42 MB) còn lưu kèm optimizer state (khi lược bỏ optimizer để suy luận, YOLOv8n chỉ khoảng 6,2 MB).*

> **Kết luận:** **YOLOv8n** là mô hình được lựa chọn cho hệ thống ALPR nhờ tốc độ suy luận nhanh nhất (4,63 ms, tương đương ~216 FPS thuần suy luận GPU, nhanh gấp ~1,9 lần YOLOv8s và ~9,2 lần RT-DETR) cùng số tham số nhỏ nhất (3,14M) trong khi vẫn duy trì Recall 100% và mAP50 đạt 99,50%.

---

## Cài đặt và hướng dẫn chạy

### 1. Cài đặt môi trường

Yêu cầu: Python 3.10+, GPU NVIDIA (tùy chọn).

```powershell
# Di chuyển vào thư mục dự án
cd D:\vietnamese-license-plate-recognition\alpr-project

# Khởi tạo và kích hoạt môi trường ảo
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate

# Cài đặt các thư viện cần thiết
pip install -r requirements.txt
```

### 2. Nhận diện trên ảnh đơn (Demo)

```powershell
python scripts/demo_single_image.py --image data/samples/1_1010_1_36A38587_102_344_227_413.jpg --model weights/yolov8n.pt
```
*Kết quả ảnh đóng khung và biển số được lưu tại `reports/figures/demo_result.jpg`.*

### 3. Đánh giá hàng loạt & Video Pipeline

```powershell
python scripts/batch_analyze.py --input-dir data/samples --model weights/yolov8n.pt
python scripts/run_video_pipeline.py --video "path/to/video.mp4" --model weights/yolov8n.pt --save-video
```
*Kết quả video được ghi vào `reports/video_run/plate_results.csv` và `reports/video_run/result_<video>.mp4`.*

---

## Biên dịch báo cáo

Báo cáo được soạn thảo bằng LaTeX và biên dịch bằng **XeLaTeX**:

```bash
cd bao_cao
xelatex "Nhóm 3 - Hệ thống nhận dạng biển số xe ô tô.tex"
xelatex "Nhóm 3 - Hệ thống nhận dạng biển số xe ô tô.tex"
```

Tệp PDF xuất xưởng: [`bao_cao/Nhóm 3 - Hệ thống nhận dạng biển số xe ô tô.pdf`](bao_cao/Nh%C3%B3m%203%20-%20H%E1%BB%87%20th%E1%BB%91ng%20nh%E1%BA%ADn%20d%E1%BA%A1ng%20bi%E1%BB%83n%20s%E1%BB%91%20xe%20%C3%B4%20t%C3%B4.pdf).

---

## Thành viên nhóm

| Họ và tên | Mã sinh viên | Vai trò | Nhiệm vụ AI chính |
| :--- | :---: | :--- | :--- |
| **Nguyễn Thanh Tùng** | BIT253534 | Trưởng nhóm; Huấn luyện YOLOv8n và video | Kiểm định dữ liệu đầu vào; huấn luyện mô hình cốt lõi YOLOv8n; cấu hình theo dõi ByteTrack, thuật toán bỏ phiếu có trọng số và chẩn đoán đứt gãy track. |
| **Vũ Viết Trí** | BAI250063 | Xử lý dữ liệu VNLP và đánh giá lô ảnh | Chuyển đổi tọa độ hộp biển số sang chuẩn YOLO, đối soát sửa nhãn sai và làm sạch dữ liệu; chuẩn bị cấu hình tập 1 lớp, 2 lớp và đánh giá hàng loạt. |
| **Nguyễn Hải Dương** | BAI250020 | Tiền xử lý ảnh và huấn luyện Kaggle | Sửa lỗi ký tự nhãn gốc, lọc bỏ 25 ảnh chụp dọc lệch trục; huấn luyện đối sánh YOLO11s, YOLO26s, RT-DETR trên Kaggle và bộ lọc tiền xử lý vùng cắt. |
| **Trần Thị Kim Uyên** | BAI250072 | Chia tập, huấn luyện YOLOv8s và báo cáo | Chia tập Group Split chống rò rỉ 0%; huấn luyện mô hình đối chứng YOLOv8s (100 epoch); đánh giá 5 mô hình trên 3.211 ảnh kiểm thử và biên tập báo cáo. |
| **Chu Minh Tuệ** | BIT250378 | Nhận dạng OCR, hậu xử lý và thử nghiệm | Lọc phạm vi dữ liệu ô tô từ VNLP; tích hợp PaddleOCR cho biển 1–2 dòng; xây dựng luật chuẩn hóa theo Thông tư 24/2023/TT-BCA và phân tích lỗi OCR. |

---

## Tài liệu tham khảo

1. T.-A.-L. Trinh, T. A. Pham, V.-D. Hoang. *Layout-invariant license plate detection and recognition.* MAPR 2022.
2. T. A. Pham. *Effective deep neural networks for license plate detection and recognition.* The Visual Computer, 2023.
3. Ultralytics YOLOv8 / YOLO11 Documentation: [https://docs.ultralytics.com](https://docs.ultralytics.com).
4. Y. Zhang et al. *ByteTrack: Multi-object tracking by associating every detection box.* ECCV 2022.
5. PaddleOCR Team. *PP-OCRv4: A State-of-the-art Optical Character Recognition System.* 2023.
