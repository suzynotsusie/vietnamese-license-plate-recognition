# Báo cáo phân tích và làm sạch dữ liệu VNLP

> **Cập nhật ngày:** 03/11/2026  
> **Dữ liệu nguồn:** Kho lưu trữ chính thức VNLP: [https://github.com/fict-labs/VNLP](https://github.com/fict-labs/VNLP) (`E:\vietnamese-license-plate-recognition\VNLP`)  
> **Cam kết phạm vi dữ liệu:** Nhóm quyết định sử dụng 100% dữ liệu từ VNLP, không thu thập hay dùng bất kỳ tập dữ liệu ngoài nào.  
> **Số liệu thống kê:** 37.297 ảnh ban đầu $\rightarrow$ **31.679 ảnh ô tô chuẩn hóa** (loại 5.593 ảnh xe máy, loại 25 ảnh dọc lỗi lệch nhãn, sửa 37 nhãn sai chính tả).

---

## 1. Cấu hình môi trường & Đường dẫn dữ liệu

Hệ thống được cấu hình tự động nhận diện và đọc dữ liệu tại ổ `E:` mà không cần sao chép tốn dung lượng:

```json
{
  "vnlp_root": "E:/vietnamese-license-plate-recognition/VNLP",
  "datasets_dir": "E:/vietnamese-license-plate-recognition/datasets"
}
```

* **`vnlp_root`**: Thư mục chứa dữ liệu gốc `VNLP/detection` gồm 3 thư mục con: `one_row`, `two_rows`, và `two_rows_label_xe_may` cùng các file danh sách (`list_one_row.txt`, `list_two_row.txt`, `list_two_rows_label_xe_may.txt`).
* **`datasets_dir`**: Nằm cùng ổ `E:` với `vnlp_root` để cho phép tạo **hard link** (không nhân đôi dung lượng đĩa).
* **`config.json`**: Đã được tạo và đồng bộ tại cả `alpr-project/config.json` và thư mục gốc project.

---

## 2. Tổng quan tập dữ liệu

| Thư mục | Số ảnh ban đầu | Số ảnh sau làm sạch | Loại biển | Phương tiện | Ghi chú |
|---|---:|---:|---|---|---|
| `one_row` | 19.086 | **19.061** | 1 dòng | Ô tô | Cận đầu/đuôi xe; đã loại bỏ 25 ảnh chụp dọc lỗi |
| `two_rows` | 12.618 | **12.618** | 2 dòng | Ô tô | Đuôi xe, toàn thân xe con, tải, khách |
| `two_rows_label_xe_may` | 5.593 | **5.593** | 2 dòng | Xe máy | Camera IP phía sau xe máy |
| **Tổng cộng** | **37.297** | **37.272** | - | - | **Loại bỏ 25 ảnh chụp dọc dị biệt** |

* **Kích thước ảnh thực tế (37.297 ảnh):**
  * 31.676 ảnh $640 \times 480$
  * 3.715 ảnh $640 \times 352$
  * 1.878 ảnh $640 \times 360$
  * 1 ảnh $611 \times 437$, 1 ảnh $622 \times 437$, 1 ảnh $5152 \times 3864$
  * 25 ảnh $480 \times 640$ (ảnh chụp dọc dị biệt, đã được loại bỏ).
* **Quy cách nhãn:** Tọa độ trong tên file là **$(x_1, y_1, x_2, y_2)$** (hai góc đối diện: góc trên-trái và góc dưới-phải), **không phải** $(x, y, w, h)$ như tài liệu gốc mô tả.

![Ảnh mẫu](figures/vnlp_samples.jpg)
![Thống kê](figures/vnlp_stats.png)

---

## 3. Các vấn đề phát hiện và giải pháp xử lý

### 3.1 Cùng một xe xuất hiện ở nhiều ảnh (Rò rỉ dữ liệu - Data Leakage)
* **Thực trạng:** Có **20.912 nhóm biển số chuẩn hóa** cho 37.297 ảnh gốc (riêng tập ô tô có **17.704 biển gốc** / **17.687 nhóm chuẩn hóa**).
* **10.465 biển xuất hiện ở cả `one_row` và `two_rows` (23.355/31.704 ảnh, tương đương 73,67% ảnh ô tô):** Cùng một chiếc ô tô được chụp cả biển trước (1 dòng) lẫn biển sau (2 dòng).
* **29.304 ảnh (78.6%)** có biển số xuất hiện lặp lại $\ge 2$ lần.
* **Nguy cơ nếu chia ngẫu nhiên (Random Split 80/10/10):** Khoảng **65.7%** ảnh trong tập test/val sẽ có biển số từng xuất hiện trong tập train. Khi đó mô hình OCR và Detector sẽ bị hiện tượng học vẹt (overfitting/memorization), làm độ đo bị thổi phồng giả tạo (điểm kiểm thử cao nhưng ra thực tế nhận diện sai).
* **Giải pháp:** **Chia theo danh tính từng chiếc xe (Group Split theo Unique Plate ID)**. Toàn bộ ảnh của cùng một xe (cả đầu và đuôi) bắt buộc vào chung một tập duy nhất.
* **Kết quả:** **Độ rò rỉ ranh giới đạt đúng 0.00%**.

### 3.2 Nhãn sai và dị biệt ký tự
Lọc bằng biểu thức chính quy theo quy chuẩn biển số Việt Nam phát hiện 59 nhãn bất thường. Đối chiếu trực quan từng ảnh:
* **37 nhãn sai đã sửa:** Gõ nhầm tiền tố (`BC36C26957` $\rightarrow$ `36C26957`, `B14A14304` $\rightarrow$ `14A14304`), thừa số (`36A041270` $\rightarrow$ `36A04270`), thiếu số (`29A814` $\rightarrow$ `29A81473`, `33H522` $\rightarrow$ `33H5242`), gõ sai ký tự (`3600204` $\rightarrow$ `36A00204`).
* **21 nhãn đúng định dạng đặc biệt:** Biển xe máy kiểu cũ (`31 960-H4`), biển nước ngoài (`29-636-NN-479`), biển xanh.
* **1 nhãn không thể đọc được:** `29I113873` (loại khỏi OCR, giữ cho detection).
* Chi tiết đối soát lưu tại `alpr-project/data/labels/label_fixes.csv`.

### 3.3 Chuẩn hóa định dạng nhãn
* Chuyển toàn bộ 3.715 nhãn chữ thường (`29g141081`) về chữ in hoa chuẩn (`29G141081`).
* Giữ ký tự `D` trong từ điển OCR để nhận diện xe máy điện biển `MD` (`MĐ`).

### 3.4 Lệch phân bố địa phương
* Mã tỉnh 36 (Thanh Hóa) chiếm **74,20%** toàn bộ tập dữ liệu 37.297 ảnh (và **86,71%** nếu chỉ tính trên tập ô tô 31.704 ảnh: 27.490/31.704).
* Sau khi chia tập: Tập test có đủ ảnh thuộc các tỉnh thành ngoài mã 36, bảo đảm đánh giá độc lập năng lực tổng quát hóa của mô hình.

### 3.5 Phát hiện & Loại bỏ 25 ảnh chụp dọc dị biệt ($480 \times 640$, $H > W$)
* **Bản chất vấn đề:** Trong toàn bộ 37.297 ảnh, có đúng 25 ảnh người chụp quay dọc điện thoại/camera ($480 \times 640$). Tác giả bộ dữ liệu gốc khi gán nhãn đã bị tráo đổi trục tọa độ hoặc xoay ngang ảnh nhưng quên xoay nhãn, dẫn đến bounding box nằm ngang ($x_2 = 480$) cắt ngang thân xe thay vì bao quanh biển số.
* **Giải pháp:** Tự động phát hiện qua điều kiện kích thước ($H > W$), ghi nhận vào `reports/image_check.csv` với mã lỗi `portrait_rotated_bbox_error`, và **loại bỏ hoàn toàn 25 ảnh này khỏi pipeline** để đạt độ tinh khiết dữ liệu 100%.

---

## 4. Thống kê phân bổ dữ liệu sau làm sạch

### 4.1 Toàn bộ dữ liệu (37.272 ảnh sạch cả Ô tô + Xe máy)

| Tập chia | Tổng số ảnh | Ô tô 1 dòng (`one_row`) | Ô tô 2 dòng (`two_rows`) | Xe máy (`xe_may`) | Tỷ lệ mã tỉnh 36 |
|---|---:|---:|---:|---:|:---:|
| **Train (80%)** | **29.821** | 15.238 | 10.108 | 4.475 | 74.2% |
| **Val (10%)** | **3.727** | 1.927 | 1.241 | 559 | 74.2% |
| **Test (10%)** | **3.724** | 1.896 | 1.269 | 559 | 74.2% |
| **Tổng cộng** | **37.272** | **19.061** | **12.618** | **5.593** | **74.2%** |

### 4.2 Nhánh chuyên biệt Ô tô (31.679 ảnh sạch)
Khi tập trung vào bài toán nhận diện biển số ô tô (phần huấn luyện & kiểm thử chính):

* **Tổng số lượng:** **31.679 ảnh** (19.061 biển dài + 12.618 biển vuông).
* **Phân chia theo Group Split theo Unique Plates (khớp bộ huấn luyện/đánh giá 5 mô hình):**
  * **Tập Train (Huấn luyện):** **25.332 ảnh** (15.260 biển 1 dòng + 10.072 biển 2 dòng, 79,96%)
  * **Tập Validation (Kiểm định):** **3.136 ảnh** (1.873 biển 1 dòng + 1.263 biển 2 dòng, 9,90%)
  * **Tập Test (Kiểm thử độc lập):** **3.211 ảnh** (1.928 biển 1 dòng + 1.283 biển 2 dòng, 10,14%)
  *(Tổng: $25.332 + 3.136 + 3.211 = 31.679$ ảnh).*
* **Độ rò rỉ ranh giới (Data Leakage):** **0,00%** (không có bất kỳ biển số nào vừa nằm ở Train vừa nằm ở Val/Test). *(Nhánh quickstart `data/VNLP_detection` tạo một phép chia độc lập khác gồm 25.365 / 3.160 / 3.154 ảnh cũng đạt 0,00% rò rỉ).*

---

## 5. Hướng dẫn thực thi các Notebook với dữ liệu ổ E:

Hệ thống notebook được thiết kế để chạy mượt mà từ đầu đến cuối với thư mục `E:\vietnamese-license-plate-recognition\VNLP`:

```
alpr-project/notebooks/
├── 00_quickstart_yolo_car.ipynb         # Pipeline All-in-one siêu tốc cho Ô tô (sinh data/VNLP_detection)
├── 01_phan_tich_va_lam_sach_nhan.ipynb   # Đọc 37.297 nhãn, sửa lỗi label_fixes.csv, chia group split
├── 02_kiem_tra_anh.ipynb                 # Mở kiểm tra 37.297 ảnh gốc trên ổ E:, lọc 25 ảnh dọc
└── 03_tao_dataset.ipynb                  # Sinh dataset YOLO 2 lớp và ảnh crop OCR tại E:/.../datasets
```

1. **Chạy `00_quickstart_yolo_car.ipynb`:**
   * Tự động nhận diện thư mục `E:\vietnamese-license-plate-recognition\VNLP\detection`.
   * Tự động lọc 25 ảnh dọc và sinh trọn bộ dataset YOLO Ô tô gồm **31.679 ảnh/nhãn** và file `data.yaml`.
2. **Chạy `01_phan_tich_va_lam_sach_nhan.ipynb`:**
   * Đọc cấu hình từ `alpr-project/config.json`.
   * Xuất file tổng hợp `data/labels/vnlp_manifest.csv`.
3. **Chạy `02_kiem_tra_anh.ipynb`:**
   * Đọc trực tiếp ảnh từ `E:\vietnamese-license-plate-recognition\VNLP\detection`.
   * Xuất `reports/image_check.csv` đánh dấu 25 ảnh lỗi.
4. **Chạy `03_tao_dataset.ipynb`:**
   * Sinh thư mục `vnlp_det` và `vnlp_ocr` tại `E:\vietnamese-license-plate-recognition\datasets` bằng hard link tốc độ cao.
