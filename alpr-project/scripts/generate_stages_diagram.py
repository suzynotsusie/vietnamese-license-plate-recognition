import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import Rectangle
from pathlib import Path

# Configure Times New Roman typography for academic presentation
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['mathtext.fontset'] = 'stix'

def create_stages_diagram():
    # Vertical proportion: 9.2 x 13.0 inches at 300 DPI
    fig = plt.figure(figsize=(9.2, 13.0), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 146)
    ax.axis('off')
    fig.patch.set_facecolor('#FFFFFF')

    # Pure High-Contrast Monochrome Palette (Zero Gray Backgrounds - 100% White & Black)
    c_white = '#FFFFFF'
    c_black = '#000000'
    c_sub_text = '#1A1A1A'

    # ==========================================
    # MAIN HEADER
    # ==========================================
    ax.text(50, 142.5, 'SƠ ĐỒ QUY TRÌNH CHI TIẾT 5 GIAI ĐOẠN CỦA HỆ THỐNG ALPR',
            ha='center', va='center', fontsize=14.8, fontweight='bold', color=c_black)
    ax.text(50, 139.8, 'Quy trình kỹ thuật: Dữ liệu sạch  →  Phát hiện biển số  →  Nhận dạng OCR  →  Xử lý video  →  Tích hợp',
            ha='center', va='center', fontsize=11.2, fontstyle='italic', color=c_sub_text)
    ax.plot([3.5, 96.5], [137.8, 137.8], color=c_black, lw=1.6)

    # Coordinates - Recalibrated to guarantee zero text collision with bottom border
    stage_w = 93.0
    stage_x = 3.5
    stage_h = 23.2
    gap = 4.0
    header_h = 3.8

    stages_data = [
        # GIAI ĐOẠN 1
        {
            'badge': 'GIAI ĐOẠN 1',
            'title': 'DỮ LIỆU: THU THẬP, LÀM SẠCH VÀ CHIA TẬP CHỐNG RÒ RỈ',
            'proc_title': 'Quy trình xử lý dữ liệu ô tô chuẩn',
            'proc_lines': [
                ('• Sàng lọc dữ liệu ô tô VNLP: 31.679 ảnh chuẩn', '  (19.061 biển 1 dòng, 12.618 biển 2 dòng)'),
                ('• Sửa 37 nhãn gõ sai chính tả (label_fixes.csv)', '  Loại bỏ triệt để 25 ảnh chụp dọc (480×640) lỗi'),
                ('• Băm ảnh nhận thức dHash 64-bit:', '  Phát hiện và gom 317 cặp ảnh gần trùng về cùng tập')
            ],
            'tech_title': 'Thuật toán & Phân chia Zero-Leakage',
            'tech_lines': [
                ('• Group Split by Plate ID theo 17.704 nhóm xe', '  Mỗi xe duy nhất chỉ xuất hiện ở đúng một tập'),
                ('• Tỷ lệ chuẩn hóa: 80% Train (25.332 ảnh) -', '  10% Validation (3.136 ảnh) - 10% Test (3.211 ảnh)'),
                ('• Rò rỉ ranh giới đo đạc đạt 0,00% tuyệt đối', '  (Giao thoa giữa Train - Test - Val: 0 xe, 0 ảnh)')
            ]
        },
        # GIAI ĐOẠN 2
        {
            'badge': 'GIAI ĐOẠN 2',
            'title': 'PHÁT HIỆN BIỂN SỐ: THỰC NGHIỆM ĐA KIẾN TRÚC & LỰA CHỌN',
            'proc_title': 'Định vị vùng biển số (1 lớp license_plate)',
            'proc_lines': [
                ('• Nạp ảnh/khung hình, chuẩn hóa kích thước 640×640', '  Hỗ trợ ảnh tĩnh và tệp video'),
                ('• Suy luận mô hình phát hiện đối tượng (Detector):', '  Dự đoán BBox (xmin, ymin, xmax, ymax) và điểm conf'),
                ('• Huấn luyện trên tập 1 lớp (license_plate):', '  Bộ dữ liệu 2 lớp chuẩn bị sẵn cho hướng mở rộng')
            ],
            'tech_title': 'So sánh 5 mô hình & Mô hình tối ưu',
            'tech_lines': [
                ('• Đánh giá đối đầu 5 kiến trúc trên 3.211 ảnh Test:', '  YOLOv8n, YOLOv8s, RT-DETR, YOLO11s, YOLO26s'),
                ('• Cả 4 bản YOLO đạt Recall 100% và mAP50 99,50%', '  Đảm bảo không bỏ sót bất kỳ biển số xe nào'),
                ('• Chọn YOLOv8n làm cốt lõi: Suy luận 4,63 ms (~216 FPS)', '  3,14M tham số; tệp 18,24 MB (cả optimizer; ~6,2 MB infer)')
            ]
        },
        # GIAI ĐOẠN 3
        {
            'badge': 'GIAI ĐOẠN 3',
            'title': 'NHẬN DẠNG KÝ TỰ: CẮT BIỂN, TIỀN XỬ LÝ & PADDLEOCR',
            'proc_title': 'Trích xuất biển số & OCR chuỗi ký tự',
            'proc_lines': [
                ('• Cắt vùng biển theo BBox dự đoán từ YOLOv8n', '  Mở rộng lề an toàn 3–6% tránh cắt mất nét biên'),
                ('• Tiền xử lý thích ứng đa biến thể (Adaptive Filter):', '  Tổ hợp CLAHE, Bilateral Filter, Sharpen, ngưỡng Otsu'),
                ('• Nhận dạng chuỗi ký tự không cần tách dòng thủ công', '  Tự động sắp xếp tọa độ dòng cho cả biển 1 & 2 dòng')
            ],
            'tech_title': 'Mô hình nhận dạng & Hậu xử lý thích ứng',
            'tech_lines': [
                ('• Công cụ nhận dạng chính: PaddleOCR (lang="en")', '  (Môi trường PaddlePaddle 2.6.2, hỗ trợ API 2.x/3.x)'),
                ('• Cơ chế tiền xử lý thích ứng tự động:', '  Thử biến thể crop khi điểm OCR thấp hoặc sai định dạng'),
                ('• Hướng mở rộng tương lai: Huấn luyện CRNN-CTC', '  (Hoặc fast-plate-ocr trên bộ cắt vùng vnlp_ocr)')
            ]
        },
        # GIAI ĐOẠN 4
        {
            'badge': 'GIAI ĐOẠN 4',
            'title': 'XỬ LÝ VIDEO: THEO DÕI BYTETRACK & BỎ PHIẾU THÍCH ỨNG',
            'proc_title': 'Theo dõi phương tiện & Tổng hợp đa khung hình',
            'proc_lines': [
                ('• Theo dõi đa đối tượng liên khung hình bằng ByteTrack:', '  Bộ lọc Kalman + thuật toán Hungarian gán Track ID'),
                ('• Bỏ phiếu có trọng số theo Track ID (Weighted Voting):', '  Kết hợp điểm OCR, chất lượng crop và điểm YOLO'),
                ('• Tự động chẩn đoán hiện tượng đứt gãy Track ID:', '  Cảnh báo các trường hợp xe bị che khuất để đối soát')
            ],
            'tech_title': 'Cấu hình ByteTrack & Chuẩn hóa Regex',
            'tech_lines': [
                ('• Cấu hình ByteTrack tối ưu qua thực nghiệm video:', '  track_buffer = 75, match_thresh = 0,80, conf = 0,05'),
                ('• Tiêu chí xác nhận xe: multi_frame_min_votes = 3', '  Chỉ bỏ phiếu các kết quả có độ tin cậy OCR ≥ 0,60'),
                ('• Hậu xử lý Regex: Sửa lỗi ký tự theo quy chuẩn VN', '  Vị trí số: O,D,Q→0, I→1, B→8 | Vị trí chữ: 0→D, 8→B')
            ]
        },
        # GIAI ĐOẠN 5
        {
            'badge': 'GIAI ĐOẠN 5',
            'title': 'ĐÁNH GIÁ & ĐÓNG GÓI: ĐO LƯỜNG ĐỊNH LƯỢNG VÀ KỊCH BẢN THỰC THI',
            'proc_title': 'Đánh giá thực nghiệm toàn diện',
            'proc_lines': [
                ('• Đo đạc trên tập Test độc lập VNLP (3.211 ảnh):', '  Precision, Recall, mAP@0.50, mAP@0.50:0.95, FPS'),
                ('• Thử nghiệm video thực tế (1.182 frames):', '  13 xe CONFIRMED (OCR: 96-99,9%), phân tích 3 đứt gãy'),
                ('• Phân tích lỗi: Góc xiên, ban đêm, ngược sáng, biển bẩn', '  Đề xuất giải pháp khắc phục cho từng tình huống')
            ],
            'tech_title': 'Bộ công cụ thực thi & Kiểm chứng',
            'tech_lines': [
                ('• Bộ script CLI độc lập hoàn chỉnh:', '  prepare_dataset, demo_single_image, run_video_pipeline'),
                ('• Đánh giá & đối chiếu định lượng:', '  batch_analyze.py (IoU, CER, Accuracy), eval_detectors.py'),
                ('• Tối ưu hóa suy luận thời gian thực:', '  Hỗ trợ xuất định dạng ONNX Runtime và đánh giá GPU')
            ]
        }
    ]

    current_y = 135.0 - stage_h

    for idx, stg in enumerate(stages_data):
        y_box = current_y

        # Main stage container (Pure White Background, Crisp Black Border)
        ax.add_patch(Rectangle((stage_x, y_box), stage_w, stage_h, facecolor=c_white, edgecolor=c_black, lw=1.5))

        # Stage Header Box (Pure White Background, Crisp Dividing Line)
        ax.add_patch(Rectangle((stage_x, y_box + stage_h - header_h), stage_w, header_h,
                               facecolor=c_white, edgecolor=c_black, lw=1.2))
        
        # Stage Badge + Title (Black Font 12.5pt bold)
        full_title = f"{stg['badge']}: {stg['title']}"
        ax.text(stage_x + stage_w/2, y_box + stage_h - header_h/2, full_title,
                ha='center', va='center', fontsize=12.5, fontweight='bold', color=c_black)

        # Internal 2 Columns
        col_w = (stage_w - 3.6) / 2
        col_h = stage_h - header_h - 1.4
        col_y = y_box + 0.7

        # Column 1: Core Process (Pure White Background, Black Line)
        col1_x = stage_x + 1.2
        ax.add_patch(Rectangle((col1_x, col_y), col_w, col_h, facecolor=c_white, edgecolor=c_black, lw=0.9))
        # Column 1 header (Pure White, Black Line underneath)
        ax.add_patch(Rectangle((col1_x, col_y + col_h - 3.2), col_w, 3.2, facecolor=c_white, edgecolor=c_black, lw=0.8))
        ax.text(col1_x + col_w/2, col_y + col_h - 1.6, stg['proc_title'],
                ha='center', va='center', fontsize=11.2, fontweight='bold', color=c_black)

        # Column 1 items (Recalibrated coordinates to ensure 2.5+ units of margin from bottom border)
        for i_idx, (line1, line2) in enumerate(stg['proc_lines']):
            base_y = col_y + col_h - 4.6 - (i_idx * 4.2)
            ax.text(col1_x + 1.6, base_y, line1, fontsize=10.2, fontweight='bold', va='top', color=c_black)
            ax.text(col1_x + 1.6, base_y - 1.7, line2, fontsize=9.6, va='top', color=c_sub_text)

        # Column 2: Tech Specs & Algorithms (Pure White Background, Black Line)
        col2_x = col1_x + col_w + 1.2
        ax.add_patch(Rectangle((col2_x, col_y), col_w, col_h, facecolor=c_white, edgecolor=c_black, lw=0.9))
        # Column 2 header (Pure White, Black Line underneath)
        ax.add_patch(Rectangle((col2_x, col_y + col_h - 3.2), col_w, 3.2, facecolor=c_white, edgecolor=c_black, lw=0.8))
        ax.text(col2_x + col_w/2, col_y + col_h - 1.6, stg['tech_title'],
                ha='center', va='center', fontsize=11.2, fontweight='bold', color=c_black)

        # Column 2 items (Recalibrated coordinates)
        for i_idx, (line1, line2) in enumerate(stg['tech_lines']):
            base_y = col_y + col_h - 4.6 - (i_idx * 4.2)
            ax.text(col2_x + 1.6, base_y, line1, fontsize=10.2, fontweight='bold', va='top', color=c_black)
            ax.text(col2_x + 1.6, base_y - 1.7, line2, fontsize=9.6, va='top', color=c_sub_text)

        # Arrow down to next stage (Bold Solid Black Arrow)
        if idx < len(stages_data) - 1:
            arrow_start_y = y_box
            arrow_end_y = y_box - gap + 0.3
            ax.annotate('', xy=(50, arrow_end_y), xytext=(50, arrow_start_y),
                        arrowprops=dict(arrowstyle="-|>", color=c_black, lw=2.2, mutation_scale=15))

        current_y -= (stage_h + gap)

    # Save paths
    project_root = Path(__file__).resolve().parents[1]
    repo_root = project_root.parent
    target_dir = (
        repo_root / "bao_cao" / "images" / "dataset"
        if (repo_root / "bao_cao").is_dir()
        else project_root / "reports" / "figures"
    )
    target_dir.mkdir(parents=True, exist_ok=True)
    output_png = target_dir / "alpr_detailed_pipeline_stages.png"
    output_pdf = target_dir / "alpr_detailed_pipeline_stages.pdf"

    fig.savefig(str(output_png), dpi=300, facecolor=fig.get_facecolor(), edgecolor='none')
    fig.savefig(str(output_pdf), format='pdf')
    print(f"Successfully generated pure monochrome detailed stages diagram at: {output_png}")

if __name__ == '__main__':
    create_stages_diagram()
