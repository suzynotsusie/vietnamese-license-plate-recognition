# ALPR Việt Nam: Dự án Nhận diện Biển số Xe Ô tô

Hệ thống nhận diện biển số xe thông minh ứng dụng học sâu (Deep Learning) 2 giai đoạn:
1. **Phát hiện vị trí biển số (Plate Detection):** YOLOv8 (kèm đối sánh YOLO11, YOLO26, RT-DETR)
2. **Theo dõi đa khung hình (Tracking):** ByteTrack với tham số tinh chỉnh
3. **Bầu chọn thích ứng (Adaptive Multi-frame Voting):** Tối ưu độ chính xác và giảm thiểu rung nhiễu
4. **Nhận dạng ký tự (Text Recognition / OCR):** PaddleOCR kết hợp chuẩn hóa định dạng biển số Việt Nam

---

## Cấu trúc dự án

Project và tập dữ liệu lớn nằm ở hai ổ khác nhau (Code tại `D:`, Dataset tại `E:`):

```text
D:\vietnamese-license-plate-recognition\
├── bao_cao\                                # Báo cáo LaTeX học thuật (Nhóm 3 - Hệ thống nhận dạng biển số xe ô tô.tex/.pdf)
└── alpr-project\                           # Mã nguồn chính của dự án
    ├── configs\                            # Cấu hình ByteTrack, Adaptive Voting, Dataset
    │   ├── bytetrack_custom.yaml
    │   └── video_pipeline_config.json
    ├── weights\                            # Các checkpoint mô hình (.pt)
    │   ├── yolov8n.pt                      # Mô hình chuẩn nhẹ nhất
    │   ├── yolov8s.pt                      # Mô hình độ chính xác cao
    │   ├── bestrtdetr.pt                   # Transformer detector (RT-DETR)
    │   ├── bestyolo11s.pt                  # Thế hệ YOLO11s
    │   └── bestyolo26s.pt                  # Thế hệ YOLO26s
    ├── src\alpr\                           # Thư viện dùng chung (core package)
    │   ├── paths.py                        # Quản lý đường dẫn tập trung (config.json / env vars)
    │   ├── plate_format.py                 # Chuẩn hóa & regex biển số xe Việt Nam
    │   └── ocr_engine.py                   # Bộ bọc PaddleOCR 2.x/3.x + hậu xử lý biển số
    ├── scripts\                            # Các script CLI độc lập
    │   ├── check_env.py                    # Kiểm tra Python, CUDA, thư viện và đường dẫn
    │   ├── check_dataset.py                # Kiểm tra toàn vẹn VNLP gốc & bộ YOLO (chống rò rỉ)
    │   ├── prepare_dataset.py              # Tạo bộ YOLO Zero-Leakage từ VNLP gốc
    │   ├── demo_single_image.py            # Nhận diện biển số trên ảnh đơn
    │   ├── run_video_pipeline.py           # Pipeline Video (YOLO + ByteTrack + PaddleOCR + Voting)
    │   ├── batch_analyze.py                # Đánh giá hàng loạt trên thư mục ảnh (CER, IoU, Acc)
    │   ├── train_yolo.py                   # Huấn luyện chung YOLO / RT-DETR
    │   ├── train_yolov8n.py                # Wrapper huấn luyện YOLOv8n
    │   ├── train_yolov8s.py                # Wrapper huấn luyện YOLOv8s
    │   └── eval_detectors.py               # Đối sánh các checkpoint trên tập test/val
    ├── reports\                            # Báo cáo thực nghiệm, bảng đối sánh, CSV logs
    │   ├── plate_results.csv               # Kết quả biển số nhận diện theo Track ID
    │   ├── track_fragmentation.csv         # Phân tích đứt gãy tracking
    │   ├── video_run_summary.txt           # Tổng kết hiệu năng chạy video
    │   └── figures\                        # Hình ảnh minh họa kết quả
    ├── data\samples\                       # Ảnh mẫu ô tô (1 dòng & 2 dòng) để test nhanh
    ├── notebooks\                          # 00 đến 03: phân tích & tiền xử lý dataset VNLP (https://github.com/fict-labs/VNLP)
    └── requirements.txt                    # Danh sách thư viện Python
```

---

## Cài đặt môi trường & kiểm tra

```powershell
cd D:\vietnamese-license-plate-recognition\alpr-project
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python scripts/check_env.py
```

Cấu hình đường dẫn VNLP gốc trong `config.json` (hoặc đặt biến môi trường `VNLP_ROOT`):
```json
{
  "vnlp_root": "E:/vietnamese-license-plate-recognition/VNLP",
  "datasets_dir": "E:/vietnamese-license-plate-recognition/datasets"
}
```

---

## Hướng dẫn chạy

### 1. Kiểm tra & tạo bộ dữ liệu YOLO từ VNLP gốc (Zero-Leakage)
```powershell
python scripts/check_dataset.py --vnlp-root "E:/vietnamese-license-plate-recognition/VNLP"
python scripts/prepare_dataset.py --vnlp-root "E:/vietnamese-license-plate-recognition/VNLP" --vehicle car --num-classes 1 --dry-run
```

### 2. Nhận diện trên một ảnh đơn
```powershell
python scripts/demo_single_image.py --image data/samples/1_1010_1_36A38587_102_344_227_413.jpg --model weights/yolov8n.pt
```

### 3. Đánh giá hàng loạt (Batch Evaluation) trên thư mục ảnh
```powershell
python scripts/batch_analyze.py --input-dir data/samples --model weights/yolov8n.pt
```

### 4. Chạy Pipeline Video (YOLO + ByteTrack + PaddleOCR + Adaptive Voting)
```powershell
python scripts/run_video_pipeline.py --video "path/to/video.mp4" --model weights/yolov8n.pt --save-video
```
Kết quả được xuất ra:
- `reports/video_run/plate_results.csv`: Danh sách biển số và trạng thái (`CONFIRMED_MULTI_FRAME`, `CONFIRMED_SINGLE_FRAME`, `PROVISIONAL_SINGLE_FRAME`, `UNCONFIRMED`).
- `reports/video_run/track_fragmentation.csv`: Chẩn đoán đứt gãy Track ID.
- `reports/video_run/result_<video_name>.mp4`: Video trực quan hóa có bounding box và biển số hiển thị.

### 5. Huấn luyện & đánh giá mô hình Detection
```powershell
python scripts/train_yolo.py --model yolov8n.pt --epochs 100 --dry-run
python scripts/eval_detectors.py --split test --dry-run
```
