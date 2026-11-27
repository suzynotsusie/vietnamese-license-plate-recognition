import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Configure Times New Roman typography for academic presentation
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 12.0
plt.rcParams['mathtext.fontset'] = 'stix'
plt.rcParams['hatch.color'] = '#1A1A1A'
plt.rcParams['hatch.linewidth'] = 0.85

def generate_visualizations():
    from matplotlib.patches import Patch
    project_root = Path(__file__).resolve().parents[1]
    repo_root = project_root.parent
    reports_dir = project_root / "reports"
    figures_dir = reports_dir / "figures"
    dataset_img_dir = (
        repo_root / "bao_cao" / "images" / "dataset"
        if (repo_root / "bao_cao").is_dir()
        else figures_dir
    )
    figures_dir.mkdir(parents=True, exist_ok=True)
    dataset_img_dir.mkdir(parents=True, exist_ok=True)

    # =========================================================================
    # 1. SO SÁNH 5 MÔ HÌNH: ĐÁNH ĐỔI TỐC ĐỘ (FPS) VS mAP50-95 (SỐ LIỆU ĐO ĐẠC 3.211 ẢNH TEST)
    # =========================================================================
    # Palette + luminance + marker + border linestyle so full color & grayscale print stay crisp
    models_data = {
        'Model': ['YOLOv8n', 'YOLOv8s', 'RT-DETR', 'YOLO11s', 'YOLO26s'],
        'mAP50_95': [78.79, 79.95, 75.57, 79.85, 79.87],
        'Inference_ms': [4.63, 8.93, 42.78, 9.42, 9.65],
        'FPS': [216.0, 112.0, 23.4, 106.1, 103.6],
        'Params_M': [3.14, 11.14, 32.81, 9.43, 9.95],
        'Size_MB': [18.24, 21.47, 63.15, 18.27, 57.42],
        'Marker': ['o', 's', 'v', 'D', '^'],
        'Color': ['#145A32', '#2E86C1', '#922B21', '#F5B041', '#D7BDE2'],
        'BoxBorder': ['#111111', '#1B4F72', '#78281F', '#B7950B', '#6C3483'],
        'LineStyle': ['-', '--', (0, (5, 2)), '-.', ':']
    }
    df_m = pd.DataFrame(models_data)

    # Large canvas: 10.5 x 7.2 inches at 300 DPI (Generous height & width)
    fig, ax = plt.subplots(figsize=(10.5, 7.2), dpi=300)
    fig.patch.set_facecolor('#FFFFFF')

    # Shaded optimal real-time zone (>200 FPS, <5 ms/ảnh) with light tint + hatch for B&W distinction
    ax.axvspan(1.5, 6.8, facecolor='#E8F8F5', edgecolor='#145A32', hatch='///', linestyle='--', linewidth=1.6, alpha=0.55,
               label='Vùng tối ưu thời gian thực (>200 FPS, <5 ms/ảnh)')

    # Offsets đặt ở tọa độ đo thật, bảo đảm hộp chú thích không đè nhau
    text_offsets = {
        'YOLOv8n': (-2.2, -2.55),
        'YOLOv8s': (3.8, 0.72),
        'YOLO11s': (10.8, -0.25),
        'YOLO26s': (6.8, -1.55),
        'RT-DETR': (-12.5, 1.25)
    }

    draw_order = [2, 1, 3, 4, 0] # RT-DETR, v8s, 11s, 26s, v8n
    for i in draw_order:
        row = df_m.iloc[i]
        m_name = row['Model']
        vx, vy = float(row['Inference_ms']), float(row['mAP50_95'])
        
        m_size = 230 if m_name == 'YOLOv8n' else (240 if m_name == 'RT-DETR' else 185)
        ax.scatter(vx, vy, s=m_size,
                   marker=row['Marker'], color=row['Color'], edgecolors='#000000', linewidth=1.8,
                   zorder=6+i, label=f"{row['Model']} ({row['Size_MB']} MB)")

        dx, dy = text_offsets[m_name]
        
        is_selected = (m_name == 'YOLOv8n')
        bbox_style = dict(boxstyle='round,pad=0.42',
                          facecolor='#FFFFFF' if not is_selected else '#FEF5E7',
                          edgecolor=row['BoxBorder'],
                          linestyle=row['LineStyle'],
                          lw=2.5 if is_selected else 1.5)
        
        prefix = "[ĐƯỢC CHỌN] " if is_selected else ""
        ax.annotate(f"{prefix}{m_name}\n({row['FPS']:.0f} FPS | {row['Size_MB']} MB)",
                    xy=(vx, vy),
                    xytext=(vx + dx, vy + dy),
                    fontsize=11.5, fontweight='bold', color='#000000',
                    bbox=bbox_style,
                    arrowprops=dict(arrowstyle="->", color=row['BoxBorder'], lw=2.0 if is_selected else 1.7, ls=row['LineStyle']),
                    zorder=12)

    ax.set_title('ĐÁNH ĐỔI HIỆU NĂNG 5 MÔ HÌNH PHÁT HIỆN BIỂN SỐ (3.211 ẢNH TEST)\n(Thời gian suy luận vs Độ khớp hộp bao mAP50-95)',
                 fontsize=14.5, fontweight='bold', pad=15, color='#000000')
    ax.set_xlabel('Thời gian suy luận trên GPU RTX 3050 Laptop (ms / ảnh, batch=4)  → Càng nhỏ càng nhanh',
                  fontsize=12.0, fontweight='bold')
    ax.set_ylabel('mAP@0.50:0.95 (%)  → Càng cao định vị hộp càng chuẩn xác',
                  fontsize=12.5, fontweight='bold')
    ax.tick_params(axis='both', which='major', labelsize=11.8)
    ax.grid(True, linestyle=':', color='#AAAAAA', alpha=0.7)
    ax.set_ylim(74.4, 81.6)
    ax.set_xlim(1.0, 47.0)

    for spine in ax.spines.values():
        spine.set_color('#000000')
        spine.set_linewidth(1.3)

    # Prominent Legend in upper-right
    ax.legend(loc='upper right', frameon=True, facecolor='#FFFFFF', edgecolor='#333333', fontsize=11.0)

    plt.tight_layout()
    scatter_path = figures_dir / "model_tradeoff_scatter_bw.png"
    scatter_pdf = dataset_img_dir / "model_tradeoff_scatter_bw.pdf"
    plt.savefig(str(scatter_path), dpi=300)
    plt.savefig(str(scatter_pdf), format='pdf')
    plt.close()
    print(f"Generated: {scatter_path} and {scatter_pdf}")

    # =========================================================================
    # 2. TIMELINE THEO DÕI VIDEO & ĐỨT GÃY TRACK ID (LARGE FORMAT GANTT)
    # =========================================================================
    plate_res_path = reports_dir / "plate_results.csv"
    frag_path = reports_dir / "track_fragmentation.csv"

    if plate_res_path.exists():
        df_p = pd.read_csv(plate_res_path)
        df_conf = df_p[df_p['status'] == 'CONFIRMED_MULTI_FRAME'].copy().reset_index(drop=True)

        # Large canvas: 12.0 x 7.8 inches at 300 DPI
        fig, ax = plt.subplots(figsize=(12.0, 7.8), dpi=300)
        fig.patch.set_facecolor('#FFFFFF')

        y_positions = range(len(df_conf))
        labels = [f"Track {row['track_id']} ({row['plate_text']})" for _, row in df_conf.iterrows()]

        # Distinct color + luminance + hatch per group so both color and B&W print are readable
        frag_track_styles = {
            17: ('#F5B041', '///', '#B7950B'),  # Bright Amber + /// (lum ~70%)
            19: ('#F5B041', '///', '#B7950B'),
            39: ('#C0392B', 'xxx', '#78281F'),  # Crimson Red + xxx (lum ~39%)
            44: ('#C0392B', 'xxx', '#78281F'),
            45: ('#A569BD', '...', '#5B2C6F'),  # Medium Purple + ... (lum ~50%)
            47: ('#A569BD', '...', '#5B2C6F'),
        }
        default_bar_style = ('#D6EAF8', '', '#1B4F72')  # Very pale sky blue + solid (lum ~89%)

        for idx, row in df_conf.iterrows():
            f_start = row['first_frame']
            f_end = row['last_frame']
            duration = max(2, f_end - f_start)
            tid = row['track_id']
            bar_color, bar_hatch, _ = frag_track_styles.get(tid, default_bar_style)

            # Thicker bars: height=0.68
            ax.barh(idx, duration, left=f_start, height=0.68,
                    color=bar_color, hatch=bar_hatch, edgecolor='#111111', linewidth=1.3, alpha=0.95, zorder=3)
            
            # Text annotation with generous font (11.2pt bold)
            ax.text(f_end + 16, idx, f"{row['observations']} frames (OCR: {row['ocr_average']*100:.1f}%)",
                    va='center', fontsize=11.2, fontweight='bold', color='#000000')

        # Highlight track fragmentation pairs from CSV
        if frag_path.exists():
            df_frag = pd.read_csv(frag_path)
            box_x_offsets = [-185, -200, -190]
            box_border_colors = ['#B7950B', '#922B21', '#5B2C6F']
            box_face_colors = ['#FEF9E7', '#FDEDEC', '#F4ECF7']
            arrow_linestyles = ['--', '-.', ':']

            for f_i, f_row in df_frag.iterrows():
                id_a = f_row['track_id_a']
                id_b = f_row['track_id_b']
                idx_a = df_conf[df_conf['track_id'] == id_a].index
                idx_b = df_conf[df_conf['track_id'] == id_b].index
                if len(idx_a) > 0 and len(idx_b) > 0:
                    y_a = idx_a[0]
                    y_b = idx_b[0]
                    f_gap_start = f_row['closest_frame_a']
                    f_gap_end = f_row['closest_frame_b']

                    b_color = box_border_colors[f_i % len(box_border_colors)]
                    f_color = box_face_colors[f_i % len(box_face_colors)]
                    ls_style = arrow_linestyles[f_i % len(arrow_linestyles)]

                    # Connect with distinct styled line
                    ax.annotate('', xy=(f_gap_end, y_b), xytext=(f_gap_start, y_a),
                                arrowprops=dict(arrowstyle="<->", color=b_color, lw=2.2, ls=ls_style), zorder=5)

                    box_x = min(f_gap_start, f_gap_end) + box_x_offsets[f_i]
                    box_y = (y_a + y_b) / 2
                    ax.text(box_x, box_y, f"Đứt gãy {f_row['frame_gap']} frames\n(cùng biển: {f_row['plate_text']})",
                            fontsize=10.8, fontweight='bold', color='#000000', ha='center', va='center',
                            bbox=dict(boxstyle='square,pad=0.38', facecolor=f_color, edgecolor=b_color, ls=ls_style, lw=1.6),
                            zorder=6)

        legend_items = [
            Patch(facecolor='#D6EAF8', edgecolor='#111111', hatch='', lw=1.2, label='Track liên tục (không đứt gãy)'),
            Patch(facecolor='#F5B041', edgecolor='#111111', hatch='///', lw=1.2, label='Cặp đứt gãy 1: Track 17 & 19 (30E-668.68)'),
            Patch(facecolor='#C0392B', edgecolor='#111111', hatch='xxx', lw=1.2, label='Cặp đứt gãy 2: Track 39 & 44 (30A-567.89)'),
            Patch(facecolor='#A569BD', edgecolor='#111111', hatch='...', lw=1.2, label='Cặp đứt gãy 3: Track 45 & 47 (51A-899.99)'),
        ]
        ax.legend(handles=legend_items, loc='lower left', frameon=True, facecolor='#FFFFFF',
                  edgecolor='#333333', fontsize=10.2, handlelength=2.2, handleheight=1.2)

        ax.set_yticks(y_positions)
        ax.set_yticklabels(labels, fontsize=12.2, fontweight='bold', color='#000000')
        ax.set_xlabel('Số thứ tự khung hình trong Video (0 đến 1.182 frames)', fontsize=12.5, fontweight='bold')
        ax.set_title('BIỂU ĐỒ THEO DÕI PHƯƠNG TIỆN LIÊN TỤC THEO THỜI GIAN (BYTE TRACKING TIMELINE)\nMinh họa vòng đời Track ID và 3 trường hợp đứt gãy do phương tiện bị che khuất tạm thời',
                     fontsize=13.8, fontweight='bold', pad=15, color='#000000')
        ax.tick_params(axis='x', which='major', labelsize=11.5)
        ax.set_xlim(0, 1460)
        ax.grid(True, axis='x', linestyle=':', color='#AAAAAA', alpha=0.7)
        ax.invert_yaxis()

        for spine in ax.spines.values():
            spine.set_color('#000000')
            spine.set_linewidth(1.3)

        plt.tight_layout()
        timeline_path = figures_dir / "video_tracking_timeline_bw.png"
        timeline_pdf = dataset_img_dir / "video_tracking_timeline_bw.pdf"
        plt.savefig(str(timeline_path), dpi=300)
        plt.savefig(str(timeline_pdf), format='pdf')
        plt.close()
        print(f"Generated: {timeline_path} and {timeline_pdf}")

    # =========================================================================
    # 3. PHÂN PHỐI TIỀN XỬ LÝ THÍCH ỨNG
    # =========================================================================
    preprocess_counts = [
        ('Bilateral Filter đơn thuần', 758, 64.1),
        ('CLAHE + Bilateral', 145, 12.3),
        ('Gamma + CLAHE + Bilateral', 86, 7.3),
        ('Bilateral + Sharpen', 60, 5.1),
        ('Gamma + CLAHE + Bilateral + Sharpen', 59, 5.0),
        ('Gamma + Bilateral', 44, 3.7),
        ('CLAHE + Bilateral + Sharpen', 25, 2.1),
        ('Gamma + Bilateral + Sharpen', 5, 0.4)
    ]
    p_labels = [p[0] for p in reversed(preprocess_counts)]
    p_frames = [p[1] for p in reversed(preprocess_counts)]
    p_pcts = [p[2] for p in reversed(preprocess_counts)]

    fig, ax = plt.subplots(figsize=(10.5, 5.4), dpi=300)
    fig.patch.set_facecolor('#FFFFFF')

    bar_colors = [
        '#D4E6F1',
        '#A9CCE3',
        '#7FB3D5',
        '#5499C7',
        '#2980B9',
        '#2471A3',
        '#1F618D',
        '#1B4F72'
    ]
    y_pos = np.arange(len(p_labels))

    bars = ax.barh(y_pos, p_frames, height=0.64, color=bar_colors, edgecolor='#000000', linewidth=1.3, zorder=3)

    for bar, frm, pct in zip(bars, p_frames, p_pcts):
        w = bar.get_width()
        ax.text(w + 15, bar.get_y() + bar.get_height()/2, f"{frm} frames ({pct:.1f}%)",
                va='center', fontsize=11.2, fontweight='bold', color='#000000')

    ax.set_yticks(y_pos)
    ax.set_yticklabels(p_labels, fontsize=11.2, fontweight='bold', color='#000000')
    ax.set_xlabel('Số lượng khung hình được áp dụng (trên tổng số 1.182 frames)', fontsize=12.0, fontweight='bold')
    ax.set_title('PHÂN PHỐI TỔ HỢP BỘ LỌC TIỀN XỬ LÝ THÍCH ỨNG (ADAPTIVE PREPROCESSING)\nĐược hệ thống tự động lựa chọn để tối ưu độ tin cậy nhận dạng OCR',
                 fontsize=13.5, fontweight='bold', pad=15, color='#000000')
    ax.tick_params(axis='x', which='major', labelsize=11.5)
    ax.set_xlim(0, 1030)
    ax.grid(True, axis='x', linestyle=':', color='#AAAAAA', alpha=0.7)

    for spine in ax.spines.values():
        spine.set_color('#000000')
        spine.set_linewidth(1.3)

    plt.tight_layout()
    bar_path = figures_dir / "adaptive_preprocess_bars_bw.png"
    bar_pdf = dataset_img_dir / "adaptive_preprocess_bars_bw.pdf"
    plt.savefig(str(bar_path), dpi=300)
    plt.savefig(str(bar_pdf), format='pdf')
    plt.close()
    print(f"Generated: {bar_path} and {bar_pdf}")

if __name__ == '__main__':
    generate_visualizations()
