import sys
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from pathlib import Path

# Typography chuẩn học thuật, chữ to rõ cho khổ A4 nằm ngang
plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["mathtext.fontset"] = "stix"


def render_diagram():
    # Tỷ lệ 13.6 x 8.2 inch (~1.66:1) khớp tối đa vùng in A4 landscape (24.7 x 14.8 cm)
    fig = plt.figure(figsize=(13.6, 8.2), dpi=300)
    ax = fig.add_axes([0.005, 0.005, 0.99, 0.99])
    ax.set_xlim(1.0, 99.0)
    ax.set_ylim(0.8, 74.5)
    ax.axis("off")
    fig.patch.set_facecolor("#FFFFFF")

    c_white = "#FFFFFF"
    c_black = "#000000"
    c_text_dark = "#0B2545"
    c_gray_dark = "#222222"
    c_border = "#2B5B84"
    c_border_sub = "#95A5A6"
    c_fill_header = "#EBF3FA"
    c_fill_light = "#F8F9FA"
    c_fill_accent = "#EAECEE"
    c_arrow = "#1B4F72"

    c_green_border = "#27AE60"
    c_green_bg = "#EAF8F0"
    c_amber_border = "#D35400"
    c_amber_bg = "#FEF9E7"
    c_blue_border = "#2980B9"
    c_blue_bg = "#EBF5FB"

    # Tiêu đề lớn
    ax.text(
        50,
        72.6,
        "QUY TRÌNH KỸ THUẬT VÀ THỰC NGHIỆM HỆ THỐNG ALPR",
        ha="center",
        va="center",
        fontsize=18.5,
        fontweight="bold",
        color=c_black,
    )
    ax.text(
        50,
        69.8,
        "Pipeline: Chuẩn bị dữ liệu chống rò rỉ  →  Đối sánh mô hình phát hiện  →  Nhận dạng PaddleOCR & Hậu xử lý Regex",
        ha="center",
        va="center",
        fontsize=13.5,
        fontstyle="italic",
        color=c_gray_dark,
    )
    ax.plot([1.8, 98.2], [67.8, 67.8], color=c_border, lw=1.8)

    # -------------------------------------------------------------
    # HÀNG 1 (y: 37.5 -> 66.2, height = 28.7)
    # -------------------------------------------------------------
    r1_y = 37.5
    r1_h = 28.7
    w1 = 30.2
    b1_x = 1.8
    b2_x = 34.9
    b3_x = 68.0
    hdr_h = 4.6

    # ===== BƯỚC 1 =====
    ax.add_patch(Rectangle((b1_x, r1_y), w1, r1_h, facecolor=c_white, edgecolor=c_border, lw=1.6))
    ax.add_patch(Rectangle((b1_x, r1_y + r1_h - hdr_h), w1, hdr_h, facecolor=c_fill_header, edgecolor=c_border, lw=1.2))
    ax.text(
        b1_x + w1 / 2,
        r1_y + r1_h - hdr_h / 2,
        "BƯỚC 1: DỮ LIỆU GỐC VNLP",
        ha="center",
        va="center",
        fontsize=14.2,
        fontweight="bold",
        color=c_text_dark,
    )

    ax.add_patch(Rectangle((b1_x + 1.1, r1_y + 17.0), w1 - 2.2, 6.0, facecolor=c_fill_light, edgecolor=c_border_sub, lw=1.0))
    ax.text(b1_x + 2.0, r1_y + 20.9, "• Tổng ảnh gốc:", fontsize=13.0, fontweight="bold", color=c_black)
    ax.text(b1_x + w1 - 2.0, r1_y + 20.9, "37.297 ảnh", ha="right", fontsize=13.5, fontweight="bold", color=c_text_dark)
    ax.text(b1_x + 2.0, r1_y + 18.2, "(Gồm cả ô tô và xe máy)", fontsize=12.0, fontstyle="italic", color=c_gray_dark)

    ax.annotate(
        "",
        xy=(b1_x + w1 / 2, r1_y + 14.5),
        xytext=(b1_x + w1 / 2, r1_y + 17.0),
        arrowprops=dict(arrowstyle="-|>", color=c_arrow, lw=1.8, mutation_scale=13),
    )

    ax.add_patch(Rectangle((b1_x + 1.1, r1_y + 4.8), w1 - 2.2, 9.6, facecolor=c_white, edgecolor=c_border_sub, lw=1.1))
    ax.text(b1_x + w1 / 2, r1_y + 12.5, "Lọc dữ liệu ô tô:", ha="center", fontsize=13.0, fontweight="bold", color=c_black)
    ax.text(b1_x + 2.0, r1_y + 10.2, "• Biển 1 dòng (dài):", fontsize=12.4, color=c_black)
    ax.text(b1_x + w1 - 2.0, r1_y + 10.2, "19.086", ha="right", fontsize=12.4, fontweight="bold", color=c_black)
    ax.text(b1_x + 2.0, r1_y + 8.0, "• Biển 2 dòng (vuông):", fontsize=12.4, color=c_black)
    ax.text(b1_x + w1 - 2.0, r1_y + 8.0, "12.618", ha="right", fontsize=12.4, fontweight="bold", color=c_black)
    ax.plot([b1_x + 2.0, b1_x + w1 - 2.0], [r1_y + 7.1, r1_y + 7.1], color=c_border_sub, lw=0.9)
    ax.text(b1_x + 2.0, r1_y + 5.6, "Tổng ô tô thô:", fontsize=12.6, fontweight="bold", color=c_black)
    ax.text(b1_x + w1 - 2.0, r1_y + 5.6, "31.704 ảnh", ha="right", fontsize=12.8, fontweight="bold", color=c_text_dark)

    ax.text(
        b1_x + w1 / 2,
        r1_y + 2.4,
        "Loại bỏ 5.593 ảnh xe máy (15%)",
        ha="center",
        va="center",
        fontsize=12.0,
        fontstyle="italic",
        color=c_gray_dark,
    )

    ax.annotate(
        "",
        xy=(b2_x, r1_y + r1_h / 2),
        xytext=(b1_x + w1, r1_y + r1_h / 2),
        arrowprops=dict(arrowstyle="-|>", color=c_arrow, lw=2.2, mutation_scale=16),
    )

    # ===== BƯỚC 2 =====
    ax.add_patch(Rectangle((b2_x, r1_y), w1, r1_h, facecolor=c_white, edgecolor=c_border, lw=1.6))
    ax.add_patch(Rectangle((b2_x, r1_y + r1_h - hdr_h), w1, hdr_h, facecolor=c_fill_header, edgecolor=c_border, lw=1.2))
    ax.text(
        b2_x + w1 / 2,
        r1_y + r1_h - hdr_h / 2,
        "BƯỚC 2: LÀM SẠCH & LỌC LỖI",
        ha="center",
        va="center",
        fontsize=14.2,
        fontweight="bold",
        color=c_text_dark,
    )

    ax.add_patch(Rectangle((b2_x + 1.1, r1_y + 15.8), w1 - 2.2, 7.2, facecolor=c_fill_light, edgecolor=c_border_sub, lw=1.0))
    ax.text(b2_x + 2.0, r1_y + 20.9, "1. Sửa lỗi nhãn gốc:", fontsize=13.0, fontweight="bold", color=c_black)
    ax.text(b2_x + 2.0, r1_y + 18.6, "• Sửa 37 nhãn sai (label_fixes.csv)", fontsize=12.2, color=c_black)
    ax.text(b2_x + 2.0, r1_y + 16.6, "• Chuẩn hóa chữ hoa & tọa độ bbox", fontsize=11.8, fontstyle="italic", color=c_gray_dark)

    ax.add_patch(Rectangle((b2_x + 1.1, r1_y + 7.8), w1 - 2.2, 7.2, facecolor=c_fill_light, edgecolor=c_border_sub, lw=1.0))
    ax.text(b2_x + 2.0, r1_y + 12.9, "2. Loại ảnh lỗi (Outliers):", fontsize=13.0, fontweight="bold", color=c_black)
    ax.text(b2_x + 2.0, r1_y + 10.6, "• Ảnh chuẩn ngang (W > H)", fontsize=12.2, color=c_black)
    ax.text(b2_x + 2.0, r1_y + 8.6, "• Loại 25 ảnh dọc 480×640 lỗi", fontsize=12.2, fontweight="bold", color=c_black)

    ax.add_patch(Rectangle((b2_x + 1.1, r1_y + 1.2), w1 - 2.2, 5.8, facecolor=c_green_bg, edgecolor=c_green_border, lw=1.5))
    ax.text(b2_x + w1 / 2, r1_y + 4.9, "TẬP Ô TÔ SẠCH CHUẨN:", ha="center", fontsize=12.6, fontweight="bold", color="#196F3D")
    ax.text(b2_x + w1 / 2, r1_y + 2.4, "31.679 ảnh (99,92%)", ha="center", fontsize=14.4, fontweight="bold", color="#145A32")

    ax.annotate(
        "",
        xy=(b3_x, r1_y + r1_h / 2),
        xytext=(b2_x + w1, r1_y + r1_h / 2),
        arrowprops=dict(arrowstyle="-|>", color=c_arrow, lw=2.2, mutation_scale=16),
    )

    # ===== BƯỚC 3 =====
    ax.add_patch(Rectangle((b3_x, r1_y), w1, r1_h, facecolor=c_white, edgecolor=c_border, lw=1.6))
    ax.add_patch(Rectangle((b3_x, r1_y + r1_h - hdr_h), w1, hdr_h, facecolor=c_fill_header, edgecolor=c_border, lw=1.2))
    ax.text(
        b3_x + w1 / 2,
        r1_y + r1_h - hdr_h / 2,
        "BƯỚC 3: CHIA TẬP CHỐNG RÒ RỈ",
        ha="center",
        va="center",
        fontsize=14.0,
        fontweight="bold",
        color=c_text_dark,
    )

    ax.text(b3_x + w1 / 2, r1_y + 21.4, "Group Split: 17.704 biển gốc", ha="center", fontsize=13.2, fontweight="bold", color=c_black)
    ax.text(b3_x + w1 / 2, r1_y + 19.3, "(Mỗi xe chỉ nằm trong 1 tập)", ha="center", fontsize=11.8, fontstyle="italic", color=c_gray_dark)

    sp_w = 8.6
    sp_h = 8.2
    sp_y = r1_y + 9.8
    # Train
    ax.add_patch(Rectangle((b3_x + 1.1, sp_y), sp_w, sp_h, facecolor=c_fill_light, edgecolor=c_border_sub, lw=1.1))
    ax.text(b3_x + 1.1 + sp_w / 2, sp_y + 6.0, "TRAIN", ha="center", fontsize=12.4, fontweight="bold", color=c_black)
    ax.text(b3_x + 1.1 + sp_w / 2, sp_y + 3.6, "25.332", ha="center", fontsize=13.4, fontweight="bold", color=c_text_dark)
    ax.text(b3_x + 1.1 + sp_w / 2, sp_y + 1.4, "79,96%", ha="center", fontsize=11.6, color=c_gray_dark)
    # Val
    ax.add_patch(Rectangle((b3_x + 10.8, sp_y), sp_w, sp_h, facecolor=c_fill_light, edgecolor=c_border_sub, lw=1.1))
    ax.text(b3_x + 10.8 + sp_w / 2, sp_y + 6.0, "VAL", ha="center", fontsize=12.4, fontweight="bold", color=c_black)
    ax.text(b3_x + 10.8 + sp_w / 2, sp_y + 3.6, "3.136", ha="center", fontsize=13.4, fontweight="bold", color=c_text_dark)
    ax.text(b3_x + 10.8 + sp_w / 2, sp_y + 1.4, "9,90%", ha="center", fontsize=11.6, color=c_gray_dark)
    # Test
    ax.add_patch(Rectangle((b3_x + 20.5, sp_y), sp_w, sp_h, facecolor=c_blue_bg, edgecolor=c_blue_border, lw=1.4))
    ax.text(b3_x + 20.5 + sp_w / 2, sp_y + 6.0, "TEST", ha="center", fontsize=12.4, fontweight="bold", color="#1B4F72")
    ax.text(b3_x + 20.5 + sp_w / 2, sp_y + 3.6, "3.211", ha="center", fontsize=13.4, fontweight="bold", color="#1B4F72")
    ax.text(b3_x + 20.5 + sp_w / 2, sp_y + 1.4, "10,14%", ha="center", fontsize=11.6, color="#1B4F72")

    ax.add_patch(Rectangle((b3_x + 1.1, r1_y + 1.2), w1 - 2.2, 7.6, facecolor=c_white, edgecolor=c_green_border, lw=1.4))
    ax.text(b3_x + w1 / 2, r1_y + 6.8, "ĐỘ RÒ RỈ BIỂN SỐ: 0,00%", ha="center", fontsize=13.4, fontweight="bold", color="#1E8449")
    ax.plot([b3_x + 2.0, b3_x + w1 - 2.0], [r1_y + 5.6, r1_y + 5.6], color=c_border_sub, lw=0.9)
    ax.text(b3_x + w1 / 2, r1_y + 4.0, "• Train ∩ Test: 0 xe (0 ảnh)", ha="center", fontsize=12.2, color=c_black)
    ax.text(b3_x + w1 / 2, r1_y + 2.1, "• Train ∩ Val:  0 xe (0 ảnh)", ha="center", fontsize=12.2, color=c_black)

    # Nhánh nối Hàng 1 -> Hàng 2
    turn_x = b3_x + w1 / 2
    turn_y1 = r1_y
    turn_y2 = 33.4
    ax.plot([turn_x, turn_x], [turn_y1, turn_y2], color=c_arrow, lw=2.0)
    ax.plot([turn_x, 25.0], [turn_y2, turn_y2], color=c_arrow, lw=2.0)
    ax.annotate(
        "",
        xy=(25.0, 30.8),
        xytext=(25.0, turn_y2),
        arrowprops=dict(arrowstyle="-|>", color=c_arrow, lw=2.0, mutation_scale=15),
    )
    ax.text(
        50,
        34.3,
        "Chuyển giao 3.211 ảnh Test độc lập để đánh giá mô hình",
        ha="center",
        va="bottom",
        fontsize=13.2,
        fontweight="bold",
        color=c_text_dark,
    )

    # -------------------------------------------------------------
    # HÀNG 2 (y: 1.4 -> 30.8, height = 29.4)
    # -------------------------------------------------------------
    r2_y = 1.4
    r2_h = 29.4
    w2 = 46.8
    b4_x = 1.8
    b5_x = 51.4

    # ===== BƯỚC 4 =====
    ax.add_patch(Rectangle((b4_x, r2_y), w2, r2_h, facecolor=c_white, edgecolor=c_border, lw=1.6))
    ax.add_patch(Rectangle((b4_x, r2_y + r2_h - hdr_h), w2, hdr_h, facecolor=c_fill_header, edgecolor=c_border, lw=1.2))
    ax.text(
        b4_x + w2 / 2,
        r2_y + r2_h - hdr_h / 2,
        "BƯỚC 4: ĐỐI ĐẦU MÔ HÌNH TRÊN 3.211 ẢNH TEST",
        ha="center",
        va="center",
        fontsize=14.0,
        fontweight="bold",
        color=c_text_dark,
    )

    tbl_x = b4_x + 1.2
    tbl_y = r2_y + 8.8
    tbl_w = w2 - 2.4
    tbl_h = 15.0
    ax.add_patch(Rectangle((tbl_x, tbl_y), tbl_w, tbl_h, facecolor=c_white, edgecolor=c_border_sub, lw=1.2))

    ax.add_patch(Rectangle((tbl_x, tbl_y + tbl_h - 3.0), tbl_w, 3.0, facecolor=c_fill_accent, edgecolor=c_border_sub, lw=1.0))
    ax.text(tbl_x + 9.2, tbl_y + tbl_h - 1.5, "Chỉ số đo", ha="center", va="center", fontsize=12.8, fontweight="bold", color=c_black)
    ax.text(tbl_x + 27.6, tbl_y + tbl_h - 1.5, "YOLOv8n", ha="center", va="center", fontsize=13.0, fontweight="bold", color="#1E8449")
    ax.text(tbl_x + 39.2, tbl_y + tbl_h - 1.5, "YOLOv8s", ha="center", va="center", fontsize=13.0, fontweight="bold", color=c_text_dark)

    c_rows = [
        ("mAP@0.50 / Recall", "99,50% / 100%", "99,50% / 100%"),
        ("mAP@0.50:0.95", "78,79%", "79,95%"),
        ("Suy luận (RTX 3050)", "4,63 ms (~216 FPS)", "8,93 ms (~112 FPS)"),
        ("Số lượng tham số", "3,14 triệu", "11,14 triệu"),
        ("Tệp checkpoint", "18,24 MB* (6,2M infer)", "21,47 MB"),
    ]
    r_h = 2.40
    for r_i, (c_label, val_n, val_s) in enumerate(c_rows):
        cur_y = tbl_y + tbl_h - 3.0 - (r_i + 1) * r_h
        if r_i % 2 == 1:
            ax.add_patch(Rectangle((tbl_x, cur_y), tbl_w, r_h, facecolor="#F8F9FA", edgecolor="none"))
        ax.plot([tbl_x, tbl_x + tbl_w], [cur_y + r_h, cur_y + r_h], color=c_border_sub, lw=0.8)
        ax.text(tbl_x + 1.0, cur_y + 1.2, c_label, va="center", fontsize=12.0, color=c_black)
        ax.text(
            tbl_x + 27.6,
            cur_y + 1.2,
            val_n,
            ha="center",
            va="center",
            fontsize=11.8,
            fontweight="bold" if r_i in [0, 2, 3, 4] else "normal",
            color="#196F3D" if r_i in [2, 3, 4] else c_black,
        )
        ax.text(
            tbl_x + 39.2,
            cur_y + 1.2,
            val_s,
            ha="center",
            va="center",
            fontsize=11.8,
            fontweight="bold" if r_i == 1 else "normal",
            color=c_black,
        )

    ax.add_patch(Rectangle((b4_x + 1.2, r2_y + 1.1), w2 - 2.4, 6.7, facecolor=c_amber_bg, edgecolor=c_amber_border, lw=1.5))
    ax.text(b4_x + w2 / 2, r2_y + 5.9, "QUYẾT ĐỊNH: CHỌN YOLOV8N LÀM CỐT LÕI", ha="center", va="center", fontsize=13.5, fontweight="bold", color="#B9770E")
    ax.text(b4_x + w2 / 2, r2_y + 3.9, "• Nhanh gấp ~1,9x YOLOv8s (4,63 ms ~216 FPS), chỉ 3,14M tham số", ha="center", va="center", fontsize=12.0, color=c_black)
    ax.text(b4_x + w2 / 2, r2_y + 2.1, "• mAP50 99,50% (*18,24 MB do chứa optimizer state)", ha="center", va="center", fontsize=11.4, color=c_gray_dark)

    ax.annotate(
        "",
        xy=(b5_x, r2_y + r2_h / 2),
        xytext=(b4_x + w2, r2_y + r2_h / 2),
        arrowprops=dict(arrowstyle="-|>", color=c_arrow, lw=2.2, mutation_scale=16),
    )

    # ===== BƯỚC 5 =====
    ax.add_patch(Rectangle((b5_x, r2_y), w2, r2_h, facecolor=c_white, edgecolor=c_border, lw=1.6))
    ax.add_patch(Rectangle((b5_x, r2_y + r2_h - hdr_h), w2, hdr_h, facecolor=c_fill_header, edgecolor=c_border, lw=1.2))
    ax.text(
        b5_x + w2 / 2,
        r2_y + r2_h - hdr_h / 2,
        "BƯỚC 5: NHẬN DẠNG OCR & CHUẨN HÓA REGEX",
        ha="center",
        va="center",
        fontsize=14.0,
        fontweight="bold",
        color=c_text_dark,
    )

    ax.add_patch(Rectangle((b5_x + 1.2, r2_y + 18.8), w2 - 2.4, 5.0, facecolor=c_fill_light, edgecolor=c_border_sub, lw=1.0))
    ax.text(b5_x + 2.2, r2_y + 22.1, "1. Cắt & Tiền xử lý vùng biển (Cropping & Filter):", fontsize=12.6, fontweight="bold", color=c_black)
    ax.text(b5_x + 2.2, r2_y + 19.9, "• Cắt BBox + lề 3–6%  |  Lọc crop: CLAHE, Bilateral, Sharpen, Otsu", fontsize=11.8, color=c_black)

    ax.add_patch(Rectangle((b5_x + 1.2, r2_y + 8.3), w2 - 2.4, 9.6, facecolor=c_white, edgecolor=c_border_sub, lw=1.2))
    ax.add_patch(Rectangle((b5_x + 1.2, r2_y + 15.2), w2 - 2.4, 2.7, facecolor=c_fill_accent, edgecolor=c_border_sub, lw=0.9))
    ax.text(b5_x + 2.2, r2_y + 16.55, "2. PaddleOCR (lang='en') & Luật hậu xử lý Regex:", va="center", fontsize=12.6, fontweight="bold", color=c_black)

    ax.add_patch(Rectangle((b5_x + 2.0, r2_y + 9.0), w2 - 4.0, 5.6, facecolor="#F4F6F9", edgecolor=c_border_sub, lw=1.0))
    ax.text(b5_x + 2.8, r2_y + 13.1, "• Vị trí SỐ:", fontsize=12.2, fontweight="bold", color="#1B4F72")
    ax.text(b5_x + 12.6, r2_y + 13.1, "O,D,Q→0  |  I,L→1  |  B→8  |  S→5  |  Z→2", fontsize=12.0, fontweight="bold", color=c_black)
    ax.plot([b5_x + 2.8, b5_x + w2 - 2.8], [r2_y + 11.7, r2_y + 11.7], color=c_border_sub, lw=0.8)
    ax.text(b5_x + 2.8, r2_y + 10.1, "• Vị trí CHỮ:", fontsize=12.2, fontweight="bold", color="#196F3D")
    ax.text(b5_x + 12.6, r2_y + 10.1, "0→D  |  1→T  |  8→B  |  5→S  |  4→A", fontsize=12.0, fontweight="bold", color=c_black)

    ax.add_patch(Rectangle((b5_x + 1.2, r2_y + 1.1), w2 - 2.4, 6.4, facecolor=c_fill_light, edgecolor=c_border_sub, lw=1.2))
    ax.text(b5_x + 2.4, r2_y + 4.3, "ĐẦU RA CHUẨN:", va="center", fontsize=12.8, fontweight="bold", color=c_black)

    plate_w = 17.6
    plate_h = 4.6
    plate_x = b5_x + 16.6
    plate_y = r2_y + 2.0
    ax.add_patch(Rectangle((plate_x, plate_y), plate_w, plate_h, facecolor=c_white, edgecolor=c_border, lw=2.2, zorder=3))
    ax.text(plate_x + plate_w / 2, plate_y + plate_h / 2, "30A - 123.45", ha="center", va="center", fontsize=16.8, fontweight="bold", color=c_black, zorder=4)

    ax.text(b5_x + 40.3, r2_y + 4.3, "Khớp chuẩn VN\n(100% Regex)", ha="center", va="center", fontsize=11.8, fontweight="bold", color="#1E8449")

    project_root = Path(__file__).resolve().parents[1]
    repo_root = project_root.parent
    target_dir = (
        repo_root / "bao_cao" / "images" / "dataset"
        if (repo_root / "bao_cao").is_dir()
        else project_root / "reports" / "figures"
    )
    target_dir.mkdir(parents=True, exist_ok=True)
    out_png = target_dir / "alpr_pipeline_mindmap.png"
    out_pdf = target_dir / "alpr_pipeline_mindmap.pdf"

    fig.savefig(str(out_png), dpi=300, facecolor=fig.get_facecolor(), edgecolor="none", bbox_inches="tight", pad_inches=0.05)
    fig.savefig(str(out_pdf), format="pdf", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print("Generated pipeline mindmap diagram successfully (large legible format)!")


if __name__ == "__main__":
    render_diagram()
