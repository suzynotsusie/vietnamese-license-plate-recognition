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
├── bao_cao\                                # Báo cáo LaTeX học thuật (main.tex, main.pdf)
└── alpr-project\                           # Mã nguồn chính của dự án
    ├── configs\                            # Cấu hình ByteTrack, Adaptive Voting, Dataset
    │   ├── bytetrack_custom.yaml
    │   └── video_pipeline_config.json
    ├── weights\                            # Các checkpoint mô hình (.pt) - được Git ignore
    │   ├── yolov8n.pt                      # Mô hình chuẩn (nhẹ nhất: 6.2MB, 3.8ms)
    │   ├── yolov8s.pt                      # Mô hình độ chính xác cao (mAP50-95: 79.95%)
    │   ├── bestrtdetr.pt                   # Transformer detector
    │   ├── bestyolo11s.pt                  # Thế hệ YOLO11
    │   └── bestyolo26s.pt                  # Thế hệ YOLO26
    ├── src\alpr\                           # Thư viện dùng chung (core package)
    │   ├── paths.py                        # Quản lý đường dẫn tập trung
    │   └── plate_format.py                 # Chuẩn hóa & regex biển số xe Việt Nam
    ├── scripts\                            # Các script chạy thực thi
    │   ├── demo_single_image.py            # Nhận diện biển số trên ảnh đơn
    │   ├── run_video_pipeline.py           # Pipeline hoàn chỉnh trên Video (Tracking + Voting)
    │   ├── batch_analyze.py                # Đánh giá hàng loạt trên tập test (CER, IoU, Accuracy)
    │   ├── train_yolov8n.py                # Huấn luyện YOLOv8n
    │   └── train_yolov8s.py                # Huấn luyện YOLOv8s
    ├── reports\                            # Báo cáo thực nghiệm, bảng đối sánh, CSV logs
    │   ├── plate_results.csv               # Kết quả biển số nhận diện theo Track ID
    │   ├── track_fragmentation.csv         # Phân tích đứt gãy tracking
    │   ├── video_run_summary.txt           # Tổng kết hiệu năng chạy video
    │   └── figures\                        # Hình ảnh minh họa kết quả
    ├── data\samples\                       # Ảnh mẫu test nhanh
    ├── notebooks\                          # 00 đến 03: phân tích & tiền xử lý dataset VNLP (https://github.com/fict-labs/VNLP)
    └── requirements.txt                    # Danh sách thư viện Python
```

---

## Cài đặt môi trường

```powershell
cd D:\vietnamese-license-plate-recognition\alpr-project
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

---

## Hướng dẫn chạy

### 1. Nhận diện trên một ảnh đơn
```powershell
python scripts/demo_single_image.py --image data/samples/2_117_0_29T153052_421_145_551_278.jpg --model weights/yolov8n.pt
```

### 2. Chạy Pipeline Video hoàn chỉnh (YOLO + ByteTrack + PaddleOCR + Voting)
```powershell
python scripts/run_video_pipeline.py --video "E:/LicensePlateAI/car_video8.mp4" --model weights/yolov8n.pt --save-video
```
Kết quả được xuất ra:
- `reports/plate_results.csv`: Danh sách biển số và trạng thái (CONFIRMED / PROVISIONAL).
- `reports/result_<video_name>.mp4`: Video trực quan hóa có bounding box và biển số hiển thị.

### 3. Đánh giá hàng loạt (Batch Evaluation) trên tập test
```powershell
python scripts/batch_analyze.py --model weights/yolov8n.pt --dataset "E:/vietnamese-license-plate-recognition/datasets/vnlp_det"
```
