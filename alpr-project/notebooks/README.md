# Hướng dẫn cấu trúc & Thực thi Notebooks

Thư mục `notebooks/` chứa toàn bộ quy trình tiền xử lý, kiểm định chất lượng và sinh tập dữ liệu huấn luyện cho đề tài ALPR.

---

## 1. Sơ đồ luồng xử lý

```
[Dữ liệu gốc E:\...\VNLP]
         │
         ├──► [LUỒNG CHÍNH - NGHIÊN CỨU & BÁO CÁO TOÀN DIỆN]
         │       │
         │       ▼
         │    01_phan_tich_va_lam_sach_nhan.ipynb   (Làm sạch nhãn, chia Group Split 0% leakage)
         │       │                                  -> Xuất: data/labels/vnlp_manifest.csv
         │       ▼
         │    02_kiem_tra_anh.ipynb                 (Quét ảnh, loại 25 ảnh dọc lỗi, tính dHash)
         │       │                                  -> Xuất: reports/image_check.csv
         │       ▼
         │    03_tao_dataset.ipynb                  (Sinh YOLO 1/2 class + crop OCR có padding)
         │       │                                  -> Xuất: E:/.../datasets/{vnlp_det, vnlp_ocr}
         │       ▼
         │    04_du_lieu_ngoai.ipynb                (Video -> khung hình, nhập dataset Roboflow)
         │
         └──► [LUỒNG NHANH - FAST PROTOTYPE CHO Ô TÔ]
                 │
                 ▼
              00_quickstart_yolo_car.ipynb          (All-in-one siêu tốc 1 click cho Ô tô)
                                                    -> Xuất: data/VNLP_detection
```

---

## 2. Chi tiết từng Notebook

###  Chuỗi chính (Official Pipeline - Bắt buộc cho Đồ án & Báo cáo)

| Notebook | Tên nhiệm vụ | Đầu vào | Đầu ra | Cần ảnh gốc? |
|---|---|---|---|:---:|
| `01_phan_tich_va_lam_sach_nhan.ipynb` | Phân tích và làm sạch nhãn | Tên file VNLP gốc | `data/labels/vnlp_manifest.csv` | Không (chạy cực nhanh) |
| `02_kiem_tra_anh.ipynb` | Kiểm định chất lượng ảnh | Ảnh gốc ổ E + manifest | `reports/image_check.csv` (loại 25 ảnh dọc) | Có |
| `03_tao_dataset.ipynb` | Sinh Dataset YOLO & OCR | Manifest + image_check | `vnlp_det` (YOLO) và `vnlp_ocr` (OCR crops) | Có (dùng hard link) |
| `04_du_lieu_ngoai.ipynb` | Dữ liệu video ngoài | Video MP4 / Zip Roboflow | `datasets/external` (đã lọc trùng với VNLP) | Có |

*Lưu ý tại `03_tao_dataset.ipynb`:* Hỗ trợ cấu hình linh hoạt:
- `VEHICLE_FILTER = 'car'` (chỉ Ô tô: 31.679 ảnh) hoặc `'all'` (cả xe máy: 37.272 ảnh).
- `NUM_CLASSES = 2` (phân loại 1 dòng / 2 dòng) hoặc `1` (biển số chung `license_plate`).

---

###  Chuỗi nhanh (Quickstart Standalone)

* **`00_quickstart_yolo_car.ipynb`**:
  * **Mục đích:** Tích hợp trọn gói A-Z trong 1 file duy nhất cho thành viên phụ trách huấn luyện mô hình Detection Ô tô.
  * **Đặc điểm:** Tự động lọc 25 ảnh dọc, gom nhóm xe chống rò rỉ, sinh nhãn YOLO 1 lớp và file `data.yaml` ngay trong thư mục project để sẵn sàng huấn luyện thử nghiệm ngay.
