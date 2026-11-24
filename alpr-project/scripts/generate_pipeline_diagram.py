import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import Rectangle
import os
from pathlib import Path

# Configure Times New Roman and large base typography
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 11
plt.rcParams['text.color'] = '#000000'

def create_large_font_diagram():
    # Compact figure size: 11 x 8 inches at 300 DPI
    # When scaled to A4 \textwidth (~6.3 in), downscaling is minimal, keeping fonts huge and readable!
    fig = plt.figure(figsize=(11, 7.8), dpi=300)
    ax = fig.add_subplot(111)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 72)
    ax.axis('off')
    fig.patch.set_facecolor('#FFFFFF')

    # Monochrome Palette (Pure Academic High-Contrast Black & White)
    c_white = '#FFFFFF'
    c_black = '#000000'
    c_gray_dark = '#222222'
    c_gray_border = '#000000'
    c_fill_light = '#F6F6F6'     # Very light gray
    c_fill_header = '#E5E5E5'    # Distinct header gray
    c_fill_accent = '#D4D4D4'    # High contrast accent gray

    # ==========================================
    # MAIN TITLE
    # ==========================================
    ax.text(50, 69.5, 'QUY TRÌNH KỸ THUẬT VÀ THỰC NGHIỆM HỆ THỐNG ALPR',
            ha='center', va='center', fontsize=14, fontweight='bold', color=c_black)
    ax.text(50, 67.2, 'Pipeline: Chuẩn bị dữ liệu chống rò rỉ  -->  Đánh giá đối đầu YOLOv8  -->  Nhận dạng ký tự OCR',
            ha='center', va='center', fontsize=10.5, fontstyle='italic', color=c_gray_dark)
    ax.plot([3, 97], [65.5, 65.5], color=c_black, lw=1.2)

    # ==========================================
    # ROW 1: DATA ENGINEERING (y = 36 to 63)
    # 3 Large Blocks: w = 28.5, h = 26
    # ==========================================
    row1_y = 37.0
    row1_h = 26.5
    w1 = 28.5
    x_b1 = 3.5
    x_b2 = 35.8
    x_b3 = 68.0

    # ------------------------------------------
    # BLOCK 1: DỮ LIỆU ĐẦU VÀO
    # ------------------------------------------
    ax.add_patch(Rectangle((x_b1, row1_y), w1, row1_h, facecolor=c_white, edgecolor=c_black, lw=1.2))
    ax.add_patch(Rectangle((x_b1, row1_y + row1_h - 4.2), w1, 4.2, facecolor=c_fill_header, edgecolor=c_black, lw=1.0))
    ax.text(x_b1 + w1/2, row1_y + row1_h - 2.1, 'BƯỚC 1: DỮ LIỆU GỐC VNLP',
            ha='center', va='center', fontsize=11.5, fontweight='bold')

    # Sub-item 1
    ax.add_patch(Rectangle((x_b1 + 1.2, row1_y + 16.0), w1 - 2.4, 5.0, facecolor=c_fill_light, edgecolor=c_gray_border, lw=0.8))
    ax.text(x_b1 + 2.2, row1_y + 19.3, '• Tổng số ảnh gốc:', fontsize=10.5, fontweight='bold')
    ax.text(x_b1 + w1 - 2.2, row1_y + 19.3, '37.297 ảnh', ha='right', fontsize=10.5, fontweight='bold')
    ax.text(x_b1 + 2.2, row1_y + 17.3, '  (Bao gồm cả xe máy và ô tô)', fontsize=9.5, fontstyle='italic')

    # Arrow down
    ax.annotate('', xy=(x_b1 + w1/2, row1_y + 13.5), xytext=(x_b1 + w1/2, row1_y + 16.0),
                arrowprops=dict(arrowstyle="-|>", color=c_black, lw=1.2, mutation_scale=10))

    # Sub-item 2: Filtered Cars
    ax.add_patch(Rectangle((x_b1 + 1.2, row1_y + 5.5), w1 - 2.4, 7.8, facecolor=c_white, edgecolor=c_black, lw=1.0))
    ax.text(x_b1 + w1/2, row1_y + 11.8, 'Lọc đối tượng xe ô tô:', ha='center', fontsize=10.5, fontweight='bold')
    ax.text(x_b1 + 2.2, row1_y + 9.8, '• Biển 1 dòng:', fontsize=10.0)
    ax.text(x_b1 + w1 - 2.2, row1_y + 9.8, '19.086 ảnh', ha='right', fontsize=10.0)
    ax.text(x_b1 + 2.2, row1_y + 8.0, '• Biển 2 dòng:', fontsize=10.0)
    ax.text(x_b1 + w1 - 2.2, row1_y + 8.0, '12.618 ảnh', ha='right', fontsize=10.0)
    ax.plot([x_b1 + 2.2, x_b1 + w1 - 2.2], [row1_y + 7.2, row1_y + 7.2], color=c_black, lw=0.6)
    ax.text(x_b1 + 2.2, row1_y + 6.3, 'Tổng ô tô hợp lệ:', fontsize=10.0, fontweight='bold')
    ax.text(x_b1 + w1 - 2.2, row1_y + 6.3, '31.704 ảnh', ha='right', fontsize=10.0, fontweight='bold')

    # Sub-item 3: Motorbikes note
    ax.text(x_b1 + w1/2, row1_y + 2.5, 'Tách bỏ 5.593 ảnh xe máy (15%)',
            ha='center', va='center', fontsize=9.5, fontstyle='italic')

    # Connect 1 -> 2
    ax.annotate('', xy=(x_b2, row1_y + row1_h/2), xytext=(x_b1 + w1, row1_y + row1_h/2),
                arrowprops=dict(arrowstyle="-|>", color=c_black, lw=1.6, mutation_scale=14))

    # ------------------------------------------
    # BLOCK 2: TIỀN XỬ LÝ & LÀM SẠCH
    # ------------------------------------------
    ax.add_patch(Rectangle((x_b2, row1_y), w1, row1_h, facecolor=c_white, edgecolor=c_black, lw=1.2))
    ax.add_patch(Rectangle((x_b2, row1_y + row1_h - 4.2), w1, 4.2, facecolor=c_fill_header, edgecolor=c_black, lw=1.0))
    ax.text(x_b2 + w1/2, row1_y + row1_h - 2.1, 'BƯỚC 2: TIỀN XỬ LÝ & LÀM SẠCH',
            ha='center', va='center', fontsize=11.5, fontweight='bold')

    # Item 1: Fix typos
    ax.add_patch(Rectangle((x_b2 + 1.2, row1_y + 15.0), w1 - 2.4, 6.2, facecolor=c_fill_light, edgecolor=c_gray_border, lw=0.8))
    ax.text(x_b2 + 2.2, row1_y + 19.3, '1. Sửa lỗi gán nhãn gốc:', fontsize=10.5, fontweight='bold')
    ax.text(x_b2 + 2.2, row1_y + 17.4, '• Phát hiện & sửa 37 nhãn sai chính tả', fontsize=10.0)
    ax.text(x_b2 + 2.2, row1_y + 15.8, '• Đối soát mắt với ảnh: label_fixes.csv', fontsize=9.0, fontstyle='italic')

    # Item 2: Remove outliers
    ax.add_patch(Rectangle((x_b2 + 1.2, row1_y + 7.5), w1 - 2.4, 6.2, facecolor=c_fill_light, edgecolor=c_gray_border, lw=0.8))
    ax.text(x_b2 + 2.2, row1_y + 11.8, '2. Loại bỏ ảnh dị biệt (Outliers):', fontsize=10.5, fontweight='bold')
    ax.text(x_b2 + 2.2, row1_y + 9.9, '• Chuẩn ngang: 640 x 480 px', fontsize=10.0)
    ax.text(x_b2 + 2.2, row1_y + 8.3, '• Loại bỏ triệt để 25 ảnh chụp dọc (480x640)', fontsize=9.5, fontweight='bold')

    # Item 3: Output Clean
    ax.add_patch(Rectangle((x_b2 + 1.2, row1_y + 1.2), w1 - 2.4, 5.0, facecolor=c_fill_accent, edgecolor=c_black, lw=1.0))
    ax.text(x_b2 + w1/2, row1_y + 4.3, 'DỮ LIỆU SẠCH HOÀN TOÀN:', ha='center', fontsize=10.0, fontweight='bold')
    ax.text(x_b2 + w1/2, row1_y + 2.3, '31.679 ảnh ô tô chuẩn (99,92%)', ha='center', fontsize=11.0, fontweight='bold')

    # Connect 2 -> 3
    ax.annotate('', xy=(x_b3, row1_y + row1_h/2), xytext=(x_b2 + w1, row1_y + row1_h/2),
                arrowprops=dict(arrowstyle="-|>", color=c_black, lw=1.6, mutation_scale=14))

    # ------------------------------------------
    # BLOCK 3: CHIA TẬP CHỐNG RÒ RỈ
    # ------------------------------------------
    ax.add_patch(Rectangle((x_b3, row1_y), w1, row1_h, facecolor=c_white, edgecolor=c_black, lw=1.2))
    ax.add_patch(Rectangle((x_b3, row1_y + row1_h - 4.2), w1, 4.2, facecolor=c_fill_header, edgecolor=c_black, lw=1.0))
    ax.text(x_b3 + w1/2, row1_y + row1_h - 2.1, 'BƯỚC 3: GROUP SPLIT CHỐNG RÒ RỈ',
            ha='center', va='center', fontsize=11.0, fontweight='bold')

    # Logic description
    ax.text(x_b3 + w1/2, row1_y + 19.8, 'Gom nhóm theo 17.708 biển số xe', ha='center', fontsize=10.5, fontweight='bold')
    ax.text(x_b3 + w1/2, row1_y + 18.0, '(Mỗi xe chỉ xuất hiện ở đúng 1 tập)', ha='center', fontsize=9.5, fontstyle='italic')

    # 3 Sub-splits side by side
    sp_w = 7.9
    sp_h = 7.0
    sp_y = row1_y + 9.5
    # Train
    ax.add_patch(Rectangle((x_b3 + 1.2, sp_y), sp_w, sp_h, facecolor=c_fill_light, edgecolor=c_black, lw=0.8))
    ax.text(x_b3 + 1.2 + sp_w/2, sp_y + 5.1, 'TRAIN', ha='center', fontsize=10.0, fontweight='bold')
    ax.text(x_b3 + 1.2 + sp_w/2, sp_y + 3.2, '25.332', ha='center', fontsize=10.5, fontweight='bold')
    ax.text(x_b3 + 1.2 + sp_w/2, sp_y + 1.4, '79,96%', ha='center', fontsize=9.5)

    # Val
    ax.add_patch(Rectangle((x_b3 + 10.3, sp_y), sp_w, sp_h, facecolor=c_fill_light, edgecolor=c_black, lw=0.8))
    ax.text(x_b3 + 10.3 + sp_w/2, sp_y + 5.1, 'VAL', ha='center', fontsize=10.0, fontweight='bold')
    ax.text(x_b3 + 10.3 + sp_w/2, sp_y + 3.2, '3.136', ha='center', fontsize=10.5, fontweight='bold')
    ax.text(x_b3 + 10.3 + sp_w/2, sp_y + 1.4, '9,90%', ha='center', fontsize=9.5)

    # Test
    ax.add_patch(Rectangle((x_b3 + 19.4, sp_y), sp_w, sp_h, facecolor=c_fill_accent, edgecolor=c_black, lw=1.0))
    ax.text(x_b3 + 19.4 + sp_w/2, sp_y + 5.1, 'TEST', ha='center', fontsize=10.0, fontweight='bold')
    ax.text(x_b3 + 19.4 + sp_w/2, sp_y + 3.2, '3.211', ha='center', fontsize=10.5, fontweight='bold')
    ax.text(x_b3 + 19.4 + sp_w/2, sp_y + 1.4, '10,14%', ha='center', fontsize=9.5)

    # Zero leakage guarantee
    ax.add_patch(Rectangle((x_b3 + 1.2, row1_y + 1.2), w1 - 2.4, 7.0, facecolor=c_white, edgecolor=c_black, lw=1.0))
    ax.text(x_b3 + w1/2, row1_y + 6.3, 'ĐỘ RÒ RỈ RANH GIỚI: 0,00%', ha='center', fontsize=11.0, fontweight='bold')
    ax.plot([x_b3 + 2.2, x_b3 + w1 - 2.2], [row1_y + 5.3, row1_y + 5.3], color=c_black, lw=0.6)
    ax.text(x_b3 + w1/2, row1_y + 3.8, '• Giao thoa Train - Test: 0 xe (0 ảnh)', ha='center', fontsize=9.5)
    ax.text(x_b3 + w1/2, row1_y + 2.1, '• Giao thoa Train - Val:  0 xe (0 ảnh)', ha='center', fontsize=9.5)

    # ==========================================
    # CONNECTOR: ROW 1 TO ROW 2
    # Connecting Step 3 Test set down to Step 4
    # ==========================================
    turn_x = x_b3 + w1/2
    turn_y1 = row1_y
    turn_y2 = 33.5
    ax.plot([turn_x, turn_x], [turn_y1, turn_y2], color=c_black, lw=1.5)
    ax.plot([turn_x, 26.0], [turn_y2, turn_y2], color=c_black, lw=1.5)
    ax.annotate('', xy=(26.0, 30.5), xytext=(26.0, turn_y2),
                arrowprops=dict(arrowstyle="-|>", color=c_black, lw=1.5, mutation_scale=12))
    ax.text(50, 34.6, 'Chuyển giao tập Test độc lập (3.211 ảnh) để đánh giá mô hình',
            ha='center', va='bottom', fontsize=10.0, fontweight='bold')

    # ==========================================
    # ROW 2: EVALUATION & RECOGNITION (y = 3 to 30)
    # 2 Extra-wide Blocks: w = 45.0, h = 27.5
    # ==========================================
    row2_y = 2.8
    row2_h = 27.7
    w2 = 45.0
    x_b4 = 3.5
    x_b5 = 51.5

    # ------------------------------------------
    # BLOCK 4: THỰC NGHIỆM ĐỐI ĐẦU YOLOV8
    # ------------------------------------------
    ax.add_patch(Rectangle((x_b4, row2_y), w2, row2_h, facecolor=c_white, edgecolor=c_black, lw=1.2))
    ax.add_patch(Rectangle((x_b4, row2_y + row2_h - 4.2), w2, 4.2, facecolor=c_fill_header, edgecolor=c_black, lw=1.0))
    ax.text(x_b4 + w2/2, row2_y + row2_h - 2.1, 'BƯỚC 4: THỰC NGHIỆM ĐỐI ĐẦU TRÊN 3.211 ẢNH TEST',
            ha='center', va='center', fontsize=11.5, fontweight='bold')

    # Table of comparison
    tbl_x = x_b4 + 1.5
    tbl_y = row2_y + 8.5
    tbl_w = w2 - 3.0
    tbl_h = 14.0
    ax.add_patch(Rectangle((tbl_x, tbl_y), tbl_w, tbl_h, facecolor=c_white, edgecolor=c_black, lw=1.0))
    # Table header
    ax.add_patch(Rectangle((tbl_x, tbl_y + tbl_h - 2.6), tbl_w, 2.6, facecolor=c_fill_light, edgecolor=c_black, lw=0.8))
    ax.text(tbl_x + 9.0, tbl_y + tbl_h - 1.3, 'Chỉ số đánh giá', ha='center', va='center', fontsize=10.5, fontweight='bold')
    ax.text(tbl_x + 23.0, tbl_y + tbl_h - 1.3, 'YOLOv8n (Nano)', ha='center', va='center', fontsize=10.5, fontweight='bold')
    ax.text(tbl_x + 35.5, tbl_y + tbl_h - 1.3, 'YOLOv8s (Small)', ha='center', va='center', fontsize=10.5, fontweight='bold')

    # Rows
    c_rows = [
        ('Độ chính xác phát hiện (mAP50)', '99,50%', '99,50%'),
        ('Độ khớp khung bao (mAP50-95)', '79,04%', '79,95%'),
        ('Thời gian suy luận (Inference)', '3,94 ms / ảnh (2,01x)', '7,93 ms / ảnh'),
        ('Số lượng tham số (Parameters)', '3,13 triệu tham số', '11,14 triệu tham số'),
        ('Dung lượng trọng số (Size)', '6,20 MB (nhẹ hơn 3,5x)', '21,47 MB')
    ]
    r_height = 2.28
    for r_i, (c_label, val_n, val_s) in enumerate(c_rows):
        cur_y = tbl_y + tbl_h - 2.6 - (r_i + 1) * r_height
        if r_i % 2 == 1:
            ax.add_patch(Rectangle((tbl_x, cur_y), tbl_w, r_height, facecolor='#FBFBFB', edgecolor='none'))
        ax.plot([tbl_x, tbl_x + tbl_w], [cur_y + r_height, cur_y + r_height], color='#CCCCCC', lw=0.5)
        ax.text(tbl_x + 1.2, cur_y + 1.1, c_label, va='center', fontsize=9.5)
        # Bold optimal metrics
        ax.text(tbl_x + 23.0, cur_y + 1.1, val_n, ha='center', va='center', fontsize=9.5,
                fontweight='bold' if r_i in [0, 2, 3, 4] else 'normal')
        ax.text(tbl_x + 35.5, cur_y + 1.1, val_s, ha='center', va='center', fontsize=9.5,
                fontweight='bold' if r_i == 1 else 'normal')

    # Selected Decision Box
    ax.add_patch(Rectangle((x_b4 + 1.5, row2_y + 1.2), w2 - 3.0, 6.2, facecolor=c_fill_accent, edgecolor=c_black, lw=1.1))
    ax.text(x_b4 + w2/2, row2_y + 5.4, 'QUYẾT ĐỊNH KỸ THUẬT: LỰA CHỌN YOLOV8N',
            ha='center', va='center', fontsize=11.5, fontweight='bold')
    ax.text(x_b4 + w2/2, row2_y + 3.4, '• Tốc độ nhanh gấp 2,01 lần (đạt 253 FPS), dung lượng chỉ 6,2 MB',
            ha='center', va='center', fontsize=10.0)
    ax.text(x_b4 + w2/2, row2_y + 1.8, '• mAP50 đạt 99,5% tương đương YOLOv8s, tối ưu thời gian thực cho OCR',
            ha='center', va='center', fontsize=10.0)

    # Connect 4 -> 5
    ax.annotate('', xy=(x_b5, row2_y + row2_h/2), xytext=(x_b4 + w2, row2_y + row2_h/2),
                arrowprops=dict(arrowstyle="-|>", color=c_black, lw=1.6, mutation_scale=14))

    # ------------------------------------------
    # BLOCK 5: NHẬN DẠNG KÝ TỰ & KẾT XUẤT
    # ------------------------------------------
    ax.add_patch(Rectangle((x_b5, row2_y), w2, row2_h, facecolor=c_white, edgecolor=c_black, lw=1.2))
    ax.add_patch(Rectangle((x_b5, row2_y + row2_h - 4.2), w2, 4.2, facecolor=c_fill_header, edgecolor=c_black, lw=1.0))
    ax.text(x_b5 + w2/2, row2_y + row2_h - 2.1, 'BƯỚC 5: NHẬN DẠNG KÝ TỰ & HẬU XỬ LÝ',
            ha='center', va='center', fontsize=11.5, fontweight='bold')

    # Sub-item 1: Crop
    ax.add_patch(Rectangle((x_b5 + 1.5, row2_y + 16.0), w2 - 3.0, 6.5, facecolor=c_fill_light, edgecolor=c_gray_border, lw=0.8))
    ax.text(x_b5 + 3.0, row2_y + 20.3, '1. Trích xuất vùng biển số (License Plate Cropping):', fontsize=10.5, fontweight='bold')
    ax.text(x_b5 + 3.0, row2_y + 18.5, '• Tọa độ BBox bounding box phát hiện từ YOLOv8n', fontsize=10.0)
    ax.text(x_b5 + 3.0, row2_y + 16.9, '• Mở rộng padding an toàn: 5% chiều rộng và chiều cao', fontsize=10.0)

    # Sub-item 2: OCR & Regex
    ax.add_patch(Rectangle((x_b5 + 1.5, row2_y + 8.5), w2 - 3.0, 6.5, facecolor=c_fill_light, edgecolor=c_gray_border, lw=0.8))
    ax.text(x_b5 + 3.0, row2_y + 12.8, '2. Nhận dạng ký tự & Quy tắc chuẩn hóa Regex:', fontsize=10.5, fontweight='bold')
    ax.text(x_b5 + 3.0, row2_y + 11.0, '• Công cụ nhận dạng: PaddleOCR / mạng nơ-ron CRNN-CTC', fontsize=10.0)
    ax.text(x_b5 + 3.0, row2_y + 9.3, '• Khử nhiễu ký tự theo ngữ cảnh Việt Nam (sửa 0/O, 1/I theo vị trí số/chữ)', fontsize=9.5, fontstyle='italic')

    # Sub-item 3: Final Output Box
    ax.add_patch(Rectangle((x_b5 + 1.5, row2_y + 1.2), w2 - 3.0, 6.2, facecolor=c_fill_accent, edgecolor=c_black, lw=1.1))
    ax.text(x_b5 + 3.0, row2_y + 4.8, 'KẾT QUẢ ĐẦU RA:', fontsize=11.0, fontweight='bold')
    # License plate plate simulation
    ax.add_patch(Rectangle((x_b5 + 19.5, row2_y + 2.0), 18.0, 4.4, facecolor=c_white, edgecolor=c_black, lw=1.4))
    ax.text(x_b5 + 28.5, row2_y + 4.2, '30A - 123.45', ha='center', va='center', fontsize=13.0, fontweight='bold')
    ax.text(x_b5 + 40.0, row2_y + 4.2, '(Biển số chuẩn)', va='center', fontsize=9.5, fontstyle='italic')

    plt.tight_layout()

    # Save paths
    current_dir = Path(__file__).resolve().parent
    repo_root = current_dir.parent if current_dir.name == "scripts" else current_dir
    output_png = repo_root / "bao_cao" / "images" / "dataset" / "alpr_pipeline_mindmap.png"
    output_pdf = repo_root / "bao_cao" / "images" / "dataset" / "alpr_pipeline_mindmap.pdf"

    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(output_png), dpi=300, bbox_inches='tight', facecolor=fig.get_facecolor(), edgecolor='none')
    fig.savefig(str(output_pdf), format='pdf', bbox_inches='tight')
    print(f"Successfully generated diagram at: {output_png}")

if __name__ == '__main__':
    create_large_font_diagram()
