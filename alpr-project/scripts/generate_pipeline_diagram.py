import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import Rectangle
from pathlib import Path

# Configure Times New Roman typography for academic presentation
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['mathtext.fontset'] = 'stix'

def render_diagram():
    # Figure size 13.5 x 9.0 inches at 300 DPI (Optimized for full A4 landscape page)
    fig = plt.figure(figsize=(13.5, 9.0), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 75)
    ax.axis('off')
    fig.patch.set_facecolor('#FFFFFF')

    # Unified Palette (Matches Stages Diagram, High Contrast, Print Friendly)
    c_white = '#FFFFFF'
    c_black = '#000000'
    c_text_dark = '#0B2545'
    c_gray_dark = '#333333'
    c_border = '#2B5B84'        # Steel Blue Border
    c_border_sub = '#BDC3C7'    # Subtle Gray Border
    c_fill_header = '#EBF3FA'   # Light Pastel Blue Header
    c_fill_light = '#F8F9FA'     # Off-white Body
    c_fill_accent = '#EAECEE'   # Light Gray Sub-header
    c_arrow = '#1B4F72'         # Deep Navy Arrow

    # Accent Boxes
    c_green_border = '#27AE60'
    c_green_bg = '#EAF8F0'
    c_amber_border = '#D35400'
    c_amber_bg = '#FEF9E7'
    c_blue_border = '#2980B9'
    c_blue_bg = '#EBF5FB'

    # Title (Large, prominent academic header)
    ax.text(50, 72.4, 'QUY TRÌNH KỸ THUẬT VÀ THỰC NGHIỆM HỆ THỐNG ALPR',
            ha='center', va='center', fontsize=16.0, fontweight='bold', color=c_black)
    ax.text(50, 70.0, 'Pipeline: Chuẩn bị dữ liệu chống rò rỉ  →  Đánh giá đối đầu mô hình  →  Nhận dạng ký tự & Hậu xử lý',
            ha='center', va='center', fontsize=11.6, fontstyle='italic', color=c_gray_dark)
    ax.plot([3.5, 96.5], [68.5, 68.5], color=c_border, lw=1.6)

    # -------------------------------------------------------------
    # ROW 1 (y: 38.5 to 66.5, height: 28.0)
    # -------------------------------------------------------------
    r1_y = 38.5
    r1_h = 28.0
    w1 = 28.5
    b1_x = 3.5
    b2_x = 35.8
    b3_x = 68.0

    # ===== BLOCK 1: DỮ LIỆU GỐC VNLP =====
    ax.add_patch(Rectangle((b1_x, r1_y), w1, r1_h, facecolor=c_white, edgecolor=c_border, lw=1.4))
    ax.add_patch(Rectangle((b1_x, r1_y + r1_h - 4.4), w1, 4.4, facecolor=c_fill_header, edgecolor=c_border, lw=1.1))
    ax.text(b1_x + w1/2, r1_y + r1_h - 2.2, 'BƯỚC 1: DỮ LIỆU GỐC VNLP',
            ha='center', va='center', fontsize=12.5, fontweight='bold', color=c_text_dark)

    # Sub-item 1
    ax.add_patch(Rectangle((b1_x + 1.2, r1_y + 16.6), w1 - 2.4, 5.8, facecolor=c_fill_light, edgecolor=c_border_sub, lw=0.9))
    ax.text(b1_x + 2.2, r1_y + 20.3, '• Tổng số ảnh gốc:', fontsize=11.0, fontweight='bold', color=c_black)
    ax.text(b1_x + w1 - 2.2, r1_y + 20.3, '37.297 ảnh', ha='right', fontsize=11.0, fontweight='bold', color=c_text_dark)
    ax.text(b1_x + 2.2, r1_y + 18.0, '  (Bao gồm cả xe máy và ô tô)', fontsize=10.2, fontstyle='italic', color=c_gray_dark)

    # Arrow down
    ax.annotate('', xy=(b1_x + w1/2, r1_y + 14.3), xytext=(b1_x + w1/2, r1_y + 16.6),
                arrowprops=dict(arrowstyle="-|>", color=c_arrow, lw=1.6, mutation_scale=11))

    # Sub-item 2: Filtered Cars
    ax.add_patch(Rectangle((b1_x + 1.2, r1_y + 5.3), w1 - 2.4, 8.8, facecolor=c_white, edgecolor=c_border_sub, lw=1.0))
    ax.text(b1_x + w1/2, r1_y + 12.3, 'Lọc đối tượng xe ô tô:', ha='center', fontsize=11.2, fontweight='bold', color=c_black)
    ax.text(b1_x + 2.2, r1_y + 10.3, '• Biển 1 dòng (dài):', fontsize=10.6, color=c_black)
    ax.text(b1_x + w1 - 2.2, r1_y + 10.3, '19.086 ảnh', ha='right', fontsize=10.6, color=c_black)
    ax.text(b1_x + 2.2, r1_y + 8.4, '• Biển 2 dòng (vuông):', fontsize=10.6, color=c_black)
    ax.text(b1_x + w1 - 2.2, r1_y + 8.4, '12.618 ảnh', ha='right', fontsize=10.6, color=c_black)
    ax.plot([b1_x + 2.2, b1_x + w1 - 2.2], [r1_y + 7.4, r1_y + 7.4], color=c_border_sub, lw=0.8)
    ax.text(b1_x + 2.2, r1_y + 6.1, 'Tổng ô tô hợp lệ:', fontsize=10.8, fontweight='bold', color=c_black)
    ax.text(b1_x + w1 - 2.2, r1_y + 6.1, '31.704 ảnh', ha='right', fontsize=10.8, fontweight='bold', color=c_text_dark)

    # Sub-item 3: Motorbikes note
    ax.text(b1_x + w1/2, r1_y + 2.6, 'Tách bỏ 5.593 ảnh xe máy (15% tập gốc)',
            ha='center', va='center', fontsize=10.2, fontstyle='italic', color=c_gray_dark)

    # Arrow 1 -> 2
    ax.annotate('', xy=(b2_x, r1_y + r1_h/2), xytext=(b1_x + w1, r1_y + r1_h/2),
                arrowprops=dict(arrowstyle="-|>", color=c_arrow, lw=2.0, mutation_scale=15))

    # ===== BLOCK 2: TIỀN XỬ LÝ & LÀM SẠCH =====
    ax.add_patch(Rectangle((b2_x, r1_y), w1, r1_h, facecolor=c_white, edgecolor=c_border, lw=1.4))
    ax.add_patch(Rectangle((b2_x, r1_y + r1_h - 4.4), w1, 4.4, facecolor=c_fill_header, edgecolor=c_border, lw=1.1))
    ax.text(b2_x + w1/2, r1_y + r1_h - 2.2, 'BƯỚC 2: TIỀN XỬ LÝ & LÀM SẠCH',
            ha='center', va='center', fontsize=12.5, fontweight='bold', color=c_text_dark)

    # Item 1: Fix typos
    ax.add_patch(Rectangle((b2_x + 1.2, r1_y + 15.6), w1 - 2.4, 6.8, facecolor=c_fill_light, edgecolor=c_border_sub, lw=0.9))
    ax.text(b2_x + 2.2, r1_y + 20.4, '1. Sửa lỗi gán nhãn gốc:', fontsize=11.0, fontweight='bold', color=c_black)
    ax.text(b2_x + 2.2, r1_y + 18.4, '• Phát hiện & sửa 37 nhãn sai chính tả', fontsize=10.6, color=c_black)
    ax.text(b2_x + 2.2, r1_y + 16.6, '• Đối soát trực quan với ảnh: label_fixes.csv', fontsize=9.8, fontstyle='italic', color=c_gray_dark)

    # Item 2: Remove outliers
    ax.add_patch(Rectangle((b2_x + 1.2, r1_y + 7.6), w1 - 2.4, 7.0, facecolor=c_fill_light, edgecolor=c_border_sub, lw=0.9))
    ax.text(b2_x + 2.2, r1_y + 12.6, '2. Loại bỏ ảnh dị biệt (Outliers):', fontsize=11.0, fontweight='bold', color=c_black)
    ax.text(b2_x + 2.2, r1_y + 10.6, '• Chuẩn ngang chuẩn hóa: 640 × 480 px', fontsize=10.6, color=c_black)
    ax.text(b2_x + 2.2, r1_y + 8.7, '• Loại bỏ 25 ảnh chụp dọc (480×640) lỗi', fontsize=10.4, fontweight='bold', color=c_black)

    # Item 3: Output Clean (Mint Green Academic Box)
    ax.add_patch(Rectangle((b2_x + 1.2, r1_y + 1.2), w1 - 2.4, 5.4, facecolor=c_green_bg, edgecolor=c_green_border, lw=1.3))
    ax.text(b2_x + w1/2, r1_y + 4.7, 'DỮ LIỆU SẠCH HOÀN TOÀN:', ha='center', fontsize=10.8, fontweight='bold', color='#196F3D')
    ax.text(b2_x + w1/2, r1_y + 2.4, '31.679 ảnh ô tô chuẩn (99,92%)', ha='center', fontsize=12.0, fontweight='bold', color='#145A32')

    # Arrow 2 -> 3
    ax.annotate('', xy=(b3_x, r1_y + r1_h/2), xytext=(b2_x + w1, r1_y + r1_h/2),
                arrowprops=dict(arrowstyle="-|>", color=c_arrow, lw=2.0, mutation_scale=15))

    # ===== BLOCK 3: GROUP SPLIT CHỐNG RÒ RỈ =====
    ax.add_patch(Rectangle((b3_x, r1_y), w1, r1_h, facecolor=c_white, edgecolor=c_border, lw=1.4))
    ax.add_patch(Rectangle((b3_x, r1_y + r1_h - 4.4), w1, 4.4, facecolor=c_fill_header, edgecolor=c_border, lw=1.1))
    ax.text(b3_x + w1/2, r1_y + r1_h - 2.2, 'BƯỚC 3: GROUP SPLIT CHỐNG RÒ RỈ',
            ha='center', va='center', fontsize=12.2, fontweight='bold', color=c_text_dark)

    # Logic description
    ax.text(b3_x + w1/2, r1_y + 20.8, 'Gom nhóm theo 17.708 biển số xe', ha='center', fontsize=11.4, fontweight='bold', color=c_black)
    ax.text(b3_x + w1/2, r1_y + 19.0, '(Mỗi xe chỉ xuất hiện ở đúng 1 tập)', ha='center', fontsize=10.2, fontstyle='italic', color=c_gray_dark)

    # 3 Sub-splits side by side
    sp_w = 7.9
    sp_h = 7.6
    sp_y = r1_y + 9.8
    # Train
    ax.add_patch(Rectangle((b3_x + 1.2, sp_y), sp_w, sp_h, facecolor=c_fill_light, edgecolor=c_border_sub, lw=1.0))
    ax.text(b3_x + 1.2 + sp_w/2, sp_y + 5.5, 'TRAIN', ha='center', fontsize=10.8, fontweight='bold', color=c_black)
    ax.text(b3_x + 1.2 + sp_w/2, sp_y + 3.4, '25.332', ha='center', fontsize=11.4, fontweight='bold', color=c_text_dark)
    ax.text(b3_x + 1.2 + sp_w/2, sp_y + 1.4, '79,96%', ha='center', fontsize=10.2, color=c_gray_dark)

    # Val
    ax.add_patch(Rectangle((b3_x + 10.3, sp_y), sp_w, sp_h, facecolor=c_fill_light, edgecolor=c_border_sub, lw=1.0))
    ax.text(b3_x + 10.3 + sp_w/2, sp_y + 5.5, 'VAL', ha='center', fontsize=10.8, fontweight='bold', color=c_black)
    ax.text(b3_x + 10.3 + sp_w/2, sp_y + 3.4, '3.136', ha='center', fontsize=11.4, fontweight='bold', color=c_text_dark)
    ax.text(b3_x + 10.3 + sp_w/2, sp_y + 1.4, '9,90%', ha='center', fontsize=10.2, color=c_gray_dark)

    # Test
    ax.add_patch(Rectangle((b3_x + 19.4, sp_y), sp_w, sp_h, facecolor=c_blue_bg, edgecolor=c_blue_border, lw=1.2))
    ax.text(b3_x + 19.4 + sp_w/2, sp_y + 5.5, 'TEST', ha='center', fontsize=10.8, fontweight='bold', color='#1B4F72')
    ax.text(b3_x + 19.4 + sp_w/2, sp_y + 3.4, '3.211', ha='center', fontsize=11.4, fontweight='bold', color='#1B4F72')
    ax.text(b3_x + 19.4 + sp_w/2, sp_y + 1.4, '10,14%', ha='center', fontsize=10.2, color='#1B4F72')

    # Zero leakage guarantee
    ax.add_patch(Rectangle((b3_x + 1.2, r1_y + 1.2), w1 - 2.4, 7.3, facecolor=c_white, edgecolor=c_green_border, lw=1.2))
    ax.text(b3_x + w1/2, r1_y + 6.6, 'ĐỘ RÒ RỈ RANH GIỚI: 0,00%', ha='center', fontsize=11.8, fontweight='bold', color='#1E8449')
    ax.plot([b3_x + 2.2, b3_x + w1 - 2.2], [r1_y + 5.5, r1_y + 5.5], color=c_border_sub, lw=0.8)
    ax.text(b3_x + w1/2, r1_y + 3.9, '• Giao thoa Train - Test: 0 xe (0 ảnh)', ha='center', fontsize=10.4, color=c_black)
    ax.text(b3_x + w1/2, r1_y + 2.1, '• Giao thoa Train - Val:  0 xe (0 ảnh)', ha='center', fontsize=10.4, color=c_black)

    # Connector Row 1 -> Row 2
    turn_x = b3_x + w1/2
    turn_y1 = r1_y
    turn_y2 = 34.6
    ax.plot([turn_x, turn_x], [turn_y1, turn_y2], color=c_arrow, lw=1.8)
    ax.plot([turn_x, 26.0], [turn_y2, turn_y2], color=c_arrow, lw=1.8)
    ax.annotate('', xy=(26.0, 31.8), xytext=(26.0, turn_y2),
                arrowprops=dict(arrowstyle="-|>", color=c_arrow, lw=1.8, mutation_scale=14))
    ax.text(50, 35.6, 'Chuyển giao tập Test độc lập (3.211 ảnh) để đánh giá mô hình',
            ha='center', va='bottom', fontsize=11.2, fontweight='bold', color=c_text_dark)

    # -------------------------------------------------------------
    # ROW 2 (y: 2.2 to 31.0, height: 28.8)
    # -------------------------------------------------------------
    r2_y = 2.2
    r2_h = 29.0
    w2 = 45.0
    b4_x = 3.5
    b5_x = 51.5

    # ===== BLOCK 4: ĐỐI ĐẦU MÔ HÌNH =====
    ax.add_patch(Rectangle((b4_x, r2_y), w2, r2_h, facecolor=c_white, edgecolor=c_border, lw=1.4))
    ax.add_patch(Rectangle((b4_x, r2_y + r2_h - 4.4), w2, 4.4, facecolor=c_fill_header, edgecolor=c_border, lw=1.1))
    ax.text(b4_x + w2/2, r2_y + r2_h - 2.2, 'BƯỚC 4: ĐỐI ĐẦU MÔ HÌNH TRÊN 3.211 ẢNH TEST',
            ha='center', va='center', fontsize=12.2, fontweight='bold', color=c_text_dark)

    # Table
    tbl_x = b4_x + 1.5
    tbl_y = r2_y + 9.0
    tbl_w = w2 - 3.0
    tbl_h = 14.5
    ax.add_patch(Rectangle((tbl_x, tbl_y), tbl_w, tbl_h, facecolor=c_white, edgecolor=c_border_sub, lw=1.1))

    # Table Header
    ax.add_patch(Rectangle((tbl_x, tbl_y + tbl_h - 2.8), tbl_w, 2.8, facecolor=c_fill_accent, edgecolor=c_border_sub, lw=0.9))
    ax.text(tbl_x + 9.8, tbl_y + tbl_h - 1.4, 'Chỉ số đánh giá', ha='center', va='center', fontsize=11.0, fontweight='bold', color=c_black)
    ax.text(tbl_x + 25.5, tbl_y + tbl_h - 1.4, 'YOLOv8n (Nano)', ha='center', va='center', fontsize=11.0, fontweight='bold', color='#1E8449')
    ax.text(tbl_x + 36.5, tbl_y + tbl_h - 1.4, 'YOLOv8s (Small)', ha='center', va='center', fontsize=11.0, fontweight='bold', color=c_text_dark)

    c_rows = [
        ('Độ chính xác phát hiện (mAP50)', '99,50%', '99,50%'),
        ('Độ khớp khung bao (mAP50-95)', '79,04%', '79,95%'),
        ('Thời gian suy luận (Inference)', '3,82 ms (~262 FPS)', '7,89 ms (~127 FPS)'),
        ('Số lượng tham số (Parameters)', '3,14 triệu tham số', '11,14 triệu tham số'),
        ('Dung lượng trọng số (Size)', '6,20 MB (nhẹ hơn 3,5x)', '21,47 MB')
    ]
    r_h = 2.34
    for r_i, (c_label, val_n, val_s) in enumerate(c_rows):
        cur_y = tbl_y + tbl_h - 2.8 - (r_i + 1) * r_h
        if r_i % 2 == 1:
            ax.add_patch(Rectangle((tbl_x, cur_y), tbl_w, r_h, facecolor='#F8F9FA', edgecolor='none'))
        ax.plot([tbl_x, tbl_x + tbl_w], [cur_y + r_h, cur_y + r_h], color=c_border_sub, lw=0.7)
        ax.text(tbl_x + 1.2, cur_y + 1.15, c_label, va='center', fontsize=10.2, color=c_black)
        ax.text(tbl_x + 25.5, cur_y + 1.15, val_n, ha='center', va='center', fontsize=10.4,
                fontweight='bold' if r_i in [0, 2, 3, 4] else 'normal',
                color='#196F3D' if r_i in [2, 3, 4] else c_black)
        ax.text(tbl_x + 36.5, cur_y + 1.15, val_s, ha='center', va='center', fontsize=10.4,
                fontweight='bold' if r_i == 1 else 'normal', color=c_black)

    # Selected Decision Box (Warm Amber Palette)
    ax.add_patch(Rectangle((b4_x + 1.5, r2_y + 1.2), w2 - 3.0, 6.6, facecolor=c_amber_bg, edgecolor=c_amber_border, lw=1.3))
    ax.text(b4_x + w2/2, r2_y + 5.8, 'QUYẾT ĐỊNH KỸ THUẬT: LỰA CHỌN YOLOV8N',
            ha='center', va='center', fontsize=12.2, fontweight='bold', color='#B9770E')
    ax.text(b4_x + w2/2, r2_y + 3.8, '• Tốc độ nhanh gấp 2,07 lần (đạt 262 FPS), dung lượng chỉ 6,20 MB',
            ha='center', va='center', fontsize=10.6, color=c_black)
    ax.text(b4_x + w2/2, r2_y + 2.0, '• mAP50 đạt 99,50% ngang bản Small, giải phóng tối đa tài nguyên cho OCR',
            ha='center', va='center', fontsize=10.2, color=c_gray_dark)

    # Arrow 4 -> 5
    ax.annotate('', xy=(b5_x, r2_y + r2_h/2), xytext=(b4_x + w2, r2_y + r2_h/2),
                arrowprops=dict(arrowstyle="-|>", color=c_arrow, lw=2.0, mutation_scale=15))

    # ===== BLOCK 5: NHẬN DẠNG KÝ TỰ & CHUẨN HÓA REGEX =====
    ax.add_patch(Rectangle((b5_x, r2_y), w2, r2_h, facecolor=c_white, edgecolor=c_border, lw=1.4))
    ax.add_patch(Rectangle((b5_x, r2_y + r2_h - 4.4), w2, 4.4, facecolor=c_fill_header, edgecolor=c_border, lw=1.1))
    ax.text(b5_x + w2/2, r2_y + r2_h - 2.2, 'BƯỚC 5: NHẬN DẠNG KÝ TỰ & CHUẨN HÓA REGEX',
            ha='center', va='center', fontsize=12.0, fontweight='bold', color=c_text_dark)

    # Sub-item 1: Cropping & Preprocessing
    ax.add_patch(Rectangle((b5_x + 1.5, r2_y + 19.0), w2 - 3.0, 4.6, facecolor=c_fill_light, edgecolor=c_border_sub, lw=0.9))
    ax.text(b5_x + 2.5, r2_y + 22.3, '1. Trích xuất & Tiền xử lý vùng biển (Cropping & Filter):', fontsize=10.8, fontweight='bold', color=c_black)
    ax.text(b5_x + 2.5, r2_y + 20.3, '• BBox từ YOLOv8n + padding 5%  |  Lọc thích ứng: CLAHE, Bilateral, Sharpen', fontsize=10.2, color=c_black)

    # Sub-item 2: Rules Box (QUY TẮC SỬA LỖI REGEX - CHỮ TO RÕ NÉT)
    ax.add_patch(Rectangle((b5_x + 1.5, r2_y + 8.2), w2 - 3.0, 9.8, facecolor=c_white, edgecolor=c_border_sub, lw=1.1))
    ax.add_patch(Rectangle((b5_x + 1.5, r2_y + 15.6), w2 - 3.0, 2.4, facecolor=c_fill_accent, edgecolor=c_border_sub, lw=0.8))
    ax.text(b5_x + 2.5, r2_y + 16.8, '2. Nhận dạng PaddleOCR & Quy tắc sửa đổi ký tự (Regex):', va='center', fontsize=11.0, fontweight='bold', color=c_black)

    # High-contrast rule container
    ax.add_patch(Rectangle((b5_x + 2.5, r2_y + 9.0), w2 - 5.0, 6.0, facecolor='#F4F6F9', edgecolor=c_border_sub, lw=1.0))
    # Rule 1: SỐ
    ax.text(b5_x + 3.5, r2_y + 13.6, '• Vị trí SỐ:', fontsize=10.8, fontweight='bold', color='#1B4F72')
    ax.text(b5_x + 13.0, r2_y + 13.6, 'Chữ nhầm sang số → Sửa: O, D, Q → 0 | I → 1 | B → 8 | S → 5', fontsize=10.0, fontweight='bold', color=c_black)

    ax.plot([b5_x + 3.5, b5_x + w2 - 3.5], [r2_y + 12.0, r2_y + 12.0], color=c_border_sub, lw=0.7)

    # Rule 2: CHỮ
    ax.text(b5_x + 3.5, r2_y + 10.4, '• Vị trí CHỮ:', fontsize=10.8, fontweight='bold', color='#196F3D')
    ax.text(b5_x + 13.0, r2_y + 10.4, 'Số nhầm sang chữ → Sửa: 0 → O | 1 → I | 8 → B | 5 → S', fontsize=10.0, fontweight='bold', color=c_black)

    # Sub-item 3: Final Output Box
    ax.add_patch(Rectangle((b5_x + 1.5, r2_y + 1.2), w2 - 3.0, 6.2, facecolor=c_fill_light, edgecolor=c_border_sub, lw=1.2))
    ax.text(b5_x + 3.0, r2_y + 4.5, 'KẾT QUẢ ĐẦU RA:', va='center', fontsize=11.2, fontweight='bold', color=c_black)

    # Plate simulation
    plate_w = 17.5
    plate_h = 4.8
    plate_x = b5_x + 17.0
    plate_y = r2_y + 1.9
    ax.add_patch(Rectangle((plate_x, plate_y), plate_w, plate_h, facecolor=c_white, edgecolor=c_border, lw=2.0, zorder=3))
    ax.text(plate_x + plate_w/2, plate_y + plate_h/2, '30A - 123.45',
            ha='center', va='center', fontsize=15.0, fontweight='bold', color=c_black, zorder=4)

    # Status tag
    ax.text(b5_x + 39.2, r2_y + 4.5, 'Khớp chuẩn 100%\n(Định dạng VN)',
            ha='center', va='center', fontsize=10.0, fontweight='bold', color='#1E8449')

    # Output paths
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

    fig.savefig(str(out_png), dpi=300, facecolor=fig.get_facecolor(), edgecolor='none')
    fig.savefig(str(out_pdf), format='pdf')
    print("Generated pipeline mindmap diagram successfully (large format)!")

if __name__ == '__main__':
    render_diagram()
