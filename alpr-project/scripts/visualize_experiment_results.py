import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Configure Times New Roman typography for academic monochrome presentation
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 11
plt.rcParams['mathtext.fontset'] = 'stix'

def generate_monochrome_visualizations():
    reports_dir = Path("D:/vietnamese-license-plate-recognition/alpr-project/reports")
    figures_dir = reports_dir / "figures"
    dataset_img_dir = Path("D:/vietnamese-license-plate-recognition/bao_cao/images/dataset")
    figures_dir.mkdir(parents=True, exist_ok=True)
    dataset_img_dir.mkdir(parents=True, exist_ok=True)

    # =========================================================================
    # 1. SO SÁNH 5 MÔ HÌNH: ĐÁNH ĐỔI TỐC ĐỘ (FPS) VS mAP50-95 (MONOCHROME)
    # =========================================================================
    models_data = {
        'Model': ['YOLOv8n', 'YOLOv8s', 'RT-DETR', 'YOLO11s', 'YOLO26s'],
        'mAP50_95': [79.04, 79.95, 75.57, 79.84, 79.87],
        'Inference_ms': [3.82, 7.89, 35.32, 7.51, 7.73],
        'FPS': [261.8, 126.7, 28.3, 133.2, 129.3],
        'Params_M': [3.14, 11.14, 32.81, 9.43, 9.95],
        'Size_MB': [6.20, 21.47, 63.15, 18.27, 57.42],
        'Marker': ['o', 's', '^', 'D', 'v'],
        'Color': ['#111111', '#FFFFFF', '#000000', '#777777', '#CCCCCC']
    }
    df_m = pd.DataFrame(models_data)

    fig, ax = plt.subplots(figsize=(8.5, 5.2), dpi=300)
    fig.patch.set_facecolor('#FFFFFF')

    # Shaded optimal real-time zone
    ax.axvspan(1.5, 6.0, facecolor='#F2F2F2', edgecolor='#666666', linestyle='--', linewidth=1.1, alpha=0.9,
              label='Vùng tối ưu thời gian thực (>200 FPS)')

    text_offsets = {
        'YOLOv8n': (1.4, -0.65),
        'YOLOv8s': (2.0, 0.40),
        'YOLO11s': (-6.8, 0.45),
        'YOLO26s': (2.0, -0.75),
        'RT-DETR': (-8.2, 0.25)
    }

    # Plot models in specific zorder so all markers are distinctly visible
    draw_order = [0, 4, 3, 1, 2] # v8n, 26s, 11s, v8s, RT-DETR
    for i in draw_order:
        row = df_m.iloc[i]
        marker_size = row['Size_MB'] * 12 + 110
        ax.scatter(row['Inference_ms'], row['mAP50_95'], s=marker_size,
                   marker=row['Marker'], color=row['Color'], edgecolors='#000000', linewidth=1.8, zorder=5+i)
        m_name = row['Model']
        dx, dy = text_offsets[m_name]
        ax.annotate(f"{m_name}\n({row['FPS']:.0f} FPS | {row['Size_MB']} MB)",
                    xy=(row['Inference_ms'], row['mAP50_95']),
                    xytext=(row['Inference_ms'] + dx, row['mAP50_95'] + dy),
                    fontsize=9.2, fontweight='bold', color='#000000',
                    arrowprops=dict(arrowstyle="->", color='#000000', lw=1.2))

    ax.set_title('ĐÁNH ĐỔI HIỆU NĂNG 5 MÔ HÌNH PHÁT HIỆN BIỂN SỐ\n(Thời gian suy luận vs Độ khớp hộp bao mAP50-95)',
                 fontsize=11.5, fontweight='bold', pad=12, color='#000000')
    ax.set_xlabel('Thời gian suy luận trên GPU RTX 3050 Ti (ms / ảnh)  → Càng nhỏ suy luận càng nhanh',
                  fontsize=10.2, fontweight='bold')
    ax.set_ylabel('mAP@0.50:0.95 (%)  → Càng cao định vị hộp càng chuẩn xác',
                  fontsize=10.2, fontweight='bold')
    ax.grid(True, linestyle=':', color='#AAAAAA', alpha=0.7)
    ax.set_ylim(74.5, 81.0)
    ax.set_xlim(1.0, 38.5)

    for spine in ax.spines.values():
        spine.set_color('#000000')
        spine.set_linewidth(1.1)

    ax.legend(loc='lower right', frameon=True, facecolor='#FFFFFF', edgecolor='#000000', fontsize=9.5)

    plt.tight_layout()
    scatter_path = figures_dir / "model_tradeoff_scatter_bw.png"
    scatter_pdf = dataset_img_dir / "model_tradeoff_scatter_bw.pdf"
    plt.savefig(str(scatter_path), dpi=300)
    plt.savefig(str(scatter_pdf), format='pdf')
    plt.close()
    print(f"Generated: {scatter_path} and {scatter_pdf}")

    # =========================================================================
    # 2. TIMELINE THEO DÕI VIDEO & ĐỨT GÃY TRACK ID (MONOCHROME GANTT)
    # =========================================================================
    plate_res_path = reports_dir / "plate_results.csv"
    frag_path = reports_dir / "track_fragmentation.csv"

    if plate_res_path.exists():
        df_p = pd.read_csv(plate_res_path)
        df_conf = df_p[df_p['status'] == 'CONFIRMED_MULTI_FRAME'].copy().reset_index(drop=True)

        fig, ax = plt.subplots(figsize=(10.2, 5.8), dpi=300)
        fig.patch.set_facecolor('#FFFFFF')

        y_positions = range(len(df_conf))
        labels = [f"Track {row['track_id']} ({row['plate_text']})" for _, row in df_conf.iterrows()]

        # Plot horizontal spans
        for idx, row in df_conf.iterrows():
            f_start = row['first_frame']
            f_end = row['last_frame']
            duration = max(1, f_end - f_start)
            ax.barh(idx, duration, left=f_start, height=0.55,
                    color='#444444', edgecolor='#000000', linewidth=1.2, alpha=0.9, zorder=3)
            # Annotate observations count (placed at end of bar)
            ax.text(f_end + 12, idx, f"{row['observations']} frames (OCR: {row['ocr_average']*100:.1f}%)",
                    va='center', fontsize=8.8, fontweight='bold', color='#000000')

        # Highlight track fragmentation pairs from CSV (Clean placement without overlapping text)
        if frag_path.exists():
            df_frag = pd.read_csv(frag_path)
            box_x_offsets = [-150, -165, -155]  # shift boxes to clear whitespace
            box_y_offsets = [0.0, 0.0, 0.0]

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

                    # Connect with dashed line
                    ax.annotate('', xy=(f_gap_end, y_b), xytext=(f_gap_start, y_a),
                                arrowprops=dict(arrowstyle="<->", color='#000000', lw=1.6, ls='--'), zorder=5)

                    box_x = min(f_gap_start, f_gap_end) + box_x_offsets[f_i]
                    box_y = (y_a + y_b) / 2
                    ax.text(box_x, box_y, f"Đứt gãy {f_row['frame_gap']} frames\n(cùng biển: {f_row['plate_text']})",
                            fontsize=8.0, fontweight='bold', color='#000000', ha='center', va='center',
                            bbox=dict(boxstyle='square,pad=0.28', facecolor='#FFFFFF', edgecolor='#000000', lw=1.1),
                            zorder=6)

        ax.set_yticks(y_positions)
        ax.set_yticklabels(labels, fontsize=9.2, fontweight='bold', color='#000000')
        ax.set_xlabel('Số thứ tự khung hình trong Video (0 đến 1.182 frames)', fontsize=10.2, fontweight='bold')
        ax.set_title('BIỂU ĐỒ THEO DÕI PHƯƠNG TIỆN LIÊN TỤC THEO THỜI GIAN (BYTE TRACKING TIMELINE)\nMinh họa vòng đời Track ID và 3 trường hợp đứt gãy do phương tiện bị che khuất tạm thời',
                     fontsize=11.2, fontweight='bold', pad=12, color='#000000')
        ax.set_xlim(0, 1380)
        ax.grid(True, axis='x', linestyle=':', color='#AAAAAA', alpha=0.7)
        ax.invert_yaxis()

        for spine in ax.spines.values():
            spine.set_color('#000000')
            spine.set_linewidth(1.1)

        plt.tight_layout()
        timeline_path = figures_dir / "video_tracking_timeline_bw.png"
        timeline_pdf = dataset_img_dir / "video_tracking_timeline_bw.pdf"
        plt.savefig(str(timeline_path), dpi=300)
        plt.savefig(str(timeline_pdf), format='pdf')
        plt.close()
        print(f"Generated: {timeline_path} and {timeline_pdf}")

    # =========================================================================
    # 3. PHÂN PHỐI TIỀN XỬ LÝ THÍCH ỨNG (HORIZONTAL BAR CHART - MONOCHROME)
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

    fig, ax = plt.subplots(figsize=(8.8, 4.6), dpi=300)
    fig.patch.set_facecolor('#FFFFFF')

    bar_colors = ['#CCCCCC', '#BBBBBB', '#AAAAAA', '#999999', '#777777', '#555555', '#333333', '#111111']
    y_pos = np.arange(len(p_labels))

    bars = ax.barh(y_pos, p_frames, height=0.6, color=bar_colors, edgecolor='#000000', linewidth=1.1, zorder=3)

    for bar, frm, pct in zip(bars, p_frames, p_pcts):
        w = bar.get_width()
        ax.text(w + 12, bar.get_y() + bar.get_height()/2, f"{frm} frames ({pct:.1f}%)",
                va='center', fontsize=9.0, fontweight='bold', color='#000000')

    ax.set_yticks(y_pos)
    ax.set_yticklabels(p_labels, fontsize=9.2, fontweight='bold', color='#000000')
    ax.set_xlabel('Số lượng khung hình được áp dụng (trên tổng số 1.182 frames)', fontsize=10.0, fontweight='bold')
    ax.set_title('PHÂN PHỐI TỔ HỢP BỘ LỌC TIỀN XỬ LÝ THÍCH ỨNG (ADAPTIVE PREPROCESSING)\nĐược hệ thống tự động lựa chọn để tối ưu độ tin cậy nhận dạng OCR',
                 fontsize=11.2, fontweight='bold', pad=12, color='#000000')
    ax.set_xlim(0, 920)
    ax.grid(True, axis='x', linestyle=':', color='#AAAAAA', alpha=0.7)

    for spine in ax.spines.values():
        spine.set_color('#000000')
        spine.set_linewidth(1.1)

    plt.tight_layout()
    bar_path = figures_dir / "adaptive_preprocess_bars_bw.png"
    bar_pdf = dataset_img_dir / "adaptive_preprocess_bars_bw.pdf"
    plt.savefig(str(bar_path), dpi=300)
    plt.savefig(str(bar_pdf), format='pdf')
    plt.close()
    print(f"Generated: {bar_path} and {bar_pdf}")

if __name__ == '__main__':
    generate_monochrome_visualizations()
