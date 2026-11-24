import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Configure Times New Roman typography for academic presentation
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 11

def generate_alpr_visualizations():
    reports_dir = Path("D:/vietnamese-license-plate-recognition/alpr-project/reports")
    figures_dir = reports_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    # =========================================================================
    # 1. SO SÁNH 5 MÔ HÌNH: ĐÁNH ĐỔI TỐC ĐỘ (FPS) VS ĐỘ CHÍNH XÁC (mAP50-95)
    # =========================================================================
    models_data = {
        'Model': ['YOLOv8n', 'YOLOv8s', 'RT-DETR', 'YOLO11s', 'YOLO26s'],
        'mAP50_95': [79.04, 79.95, 75.57, 79.84, 79.87],
        'Inference_ms': [3.82, 7.89, 35.32, 7.51, 7.73],
        'FPS': [261.8, 126.7, 28.3, 133.2, 129.3],
        'Params_M': [3.14, 11.14, 32.81, 9.43, 9.95],
        'Size_MB': [6.20, 21.47, 63.15, 18.27, 57.42]
    }
    df_m = pd.DataFrame(models_data)

    fig, ax = plt.subplots(figsize=(8.0, 5.2), dpi=300)
    fig.patch.set_facecolor('#FFFFFF')

    # Scatter plot with bubble size proportional to model size
    colors = ['#2E7D32', '#1565C0', '#C62828', '#EF6C00', '#6A1B9A']
    text_offsets = {
        'YOLOv8n': (1.2, -0.6),
        'YOLOv8s': (1.8, 0.4),
        'YOLO11s': (-5.5, 0.5),
        'YOLO26s': (1.6, -0.75),
        'RT-DETR': (-7.5, 0.25)
    }

    for i, row in df_m.iterrows():
        size = row['Size_MB'] * 20 + 80
        ax.scatter(row['Inference_ms'], row['mAP50_95'], s=size, color=colors[i], alpha=0.75, edgecolors='black', linewidth=1.5)
        m_name = row['Model']
        dx, dy = text_offsets[m_name]
        ax.annotate(f"{m_name}\n({row['FPS']:.0f} FPS | {row['Size_MB']} MB)",
                    xy=(row['Inference_ms'], row['mAP50_95']),
                    xytext=(row['Inference_ms'] + dx, row['mAP50_95'] + dy),
                    fontsize=9.2, fontweight='bold',
                    arrowprops=dict(arrowstyle="->", color='#333333', lw=1.0))

    ax.set_title('ĐÁNH ĐỔI HIỆU NĂNG 5 MÔ HÌNH PHÁT HIỆN BIỂN SỐ\n(Thời gian suy luận vs Độ khớp hộp bao mAP50-95)',
                 fontsize=12, fontweight='bold', pad=12)
    ax.set_xlabel('Thời gian suy luận trên GPU RTX 3050 Ti (ms / ảnh)  → Càng nhỏ càng nhanh', fontsize=10.5, fontweight='bold')
    ax.set_ylabel('mAP@0.50:0.95 (%)  → Càng cao càng chính xác', fontsize=10.5, fontweight='bold')
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.set_ylim(74.5, 80.8)
    ax.set_xlim(1.0, 38.0)

    # Highlight Optimal Decision Box
    ax.axvspan(1.5, 6.0, color='#C8E6C9', alpha=0.3, label='Vùng tối ưu thời gian thực (>200 FPS)')
    ax.legend(loc='lower right', frameon=True, facecolor='#FFFFFF', edgecolor='#000000')

    plt.tight_layout()
    scatter_path = figures_dir / "model_tradeoff_scatter.png"
    plt.savefig(str(scatter_path), dpi=300)
    plt.close()
    print(f"Generated: {scatter_path}")

    # =========================================================================
    # 2. TIMELINE THEO DÕI VIDEO (TRACK ID GANTT) & HIỆN TƯỢNG ĐỨT GÃY TRACK
    # =========================================================================
    plate_res_path = reports_dir / "plate_results.csv"
    frag_path = reports_dir / "track_fragmentation.csv"

    if plate_res_path.exists():
        df_p = pd.read_csv(plate_res_path)
        # Filter confirmed vehicles
        df_conf = df_p[df_p['status'] == 'CONFIRMED_MULTI_FRAME'].copy().reset_index(drop=True)

        fig, ax = plt.subplots(figsize=(10.0, 5.5), dpi=300)
        fig.patch.set_facecolor('#FFFFFF')

        y_positions = range(len(df_conf))
        labels = [f"Track {row['track_id']} ({row['plate_text']})" for _, row in df_conf.iterrows()]

        # Plot horizontal spans for active frames of each vehicle
        for idx, row in df_conf.iterrows():
            f_start = row['first_frame']
            f_end = row['last_frame']
            duration = max(1, f_end - f_start)
            ax.barh(idx, duration, left=f_start, height=0.55, color='#283593', edgecolor='black', alpha=0.85)
            # Annotate observations count
            ax.text(f_end + 12, idx, f"{row['observations']} frames | OCR: {row['ocr_average']*100:.1f}%",
                    va='center', fontsize=8.8, fontweight='bold', color='#1A237E')

        # Highlight track fragmentation pairs from CSV
        if frag_path.exists():
            df_frag = pd.read_csv(frag_path)
            for _, f_row in df_frag.iterrows():
                id_a = f_row['track_id_a']
                id_b = f_row['track_id_b']
                # find idx in df_conf
                idx_a = df_conf[df_conf['track_id'] == id_a].index
                idx_b = df_conf[df_conf['track_id'] == id_b].index
                if len(idx_a) > 0 and len(idx_b) > 0:
                    y_a = idx_a[0]
                    y_b = idx_b[0]
                    f_gap_start = f_row['closest_frame_a']
                    f_gap_end = f_row['closest_frame_b']
                    # Draw connecting bracket indicating fragmentation
                    ax.annotate('', xy=(f_gap_end, y_b), xytext=(f_gap_start, y_a),
                                arrowprops=dict(arrowstyle="<->", color='#D50000', lw=1.5, ls='--'))
                    mid_x = (f_gap_start + f_gap_end) / 2
                    mid_y = (y_a + y_b) / 2
                    ax.text(mid_x - 35, mid_y, f"Đứt gãy {f_row['frame_gap']} frames\n(cùng biển: {f_row['plate_text']})",
                            fontsize=8.0, fontweight='bold', color='#B71C1C',
                            bbox=dict(boxstyle='round,pad=0.2', facecolor='#FFEBEE', edgecolor='#D32F2F', lw=0.6))

        ax.set_yticks(y_positions)
        ax.set_yticklabels(labels, fontsize=9.5, fontweight='bold')
        ax.set_xlabel('Số thứ tự khung hình trong Video (0 đến 1.182 frames)', fontsize=10.5, fontweight='bold')
        ax.set_title('BIỂU ĐỒ THEO DÕI PHƯƠNG TIỆN THEO THỜI GIAN (BYTE TRACKING TIMELINE)\nMinh họa vòng đời Track ID và 3 trường hợp đứt gãy do che khuất',
                     fontsize=11.5, fontweight='bold', pad=12)
        ax.set_xlim(0, 1350)
        ax.grid(True, axis='x', linestyle='--', alpha=0.6)
        ax.invert_yaxis()

        plt.tight_layout()
        timeline_path = figures_dir / "video_tracking_timeline.png"
        plt.savefig(str(timeline_path), dpi=300)
        plt.close()
        print(f"Generated: {timeline_path}")

    # =========================================================================
    # 3. PHÂN PHỐI TIỀN XỬ LÝ THÍCH ỨNG TRÊN 1.182 FRAMES (DONUT CHART)
    # =========================================================================
    preprocess_counts = {
        'Bilateral Filter đơn thuần': 758,
        'CLAHE + Bilateral': 145,
        'Gamma + CLAHE + Bilateral': 86,
        'Bilateral + Sharpen': 60,
        'Gamma + CLAHE + Bilateral + Sharpen': 59,
        'Gamma + Bilateral': 44,
        'CLAHE + Bilateral + Sharpen': 25,
        'Gamma + Bilateral + Sharpen': 5
    }
    labels = list(preprocess_counts.keys())
    sizes = list(preprocess_counts.values())
    colors_donut = ['#1565C0', '#1E88E5', '#42A5F5', '#90CAF9', '#FF8F00', '#FFA000', '#FFB300', '#FFE082']

    fig, ax = plt.subplots(figsize=(7.5, 6.0), dpi=300)
    fig.patch.set_facecolor('#FFFFFF')

    wedges, texts, autotexts = ax.pie(sizes, labels=None, autopct='%1.1f%%',
                                      startangle=140, pctdistance=0.82,
                                      colors=colors_donut,
                                      wedgeprops=dict(width=0.38, edgecolor='white', linewidth=1.5))

    for autotext in autotexts:
        autotext.set_fontsize(8.5)
        autotext.set_fontweight('bold')

    ax.legend(wedges, [f"{l}: {s} frames" for l, s in zip(labels, sizes)],
              title="Biến thể tiền xử lý thích ứng",
              loc="center left",
              bbox_to_anchor=(0.92, 0.5),
              fontsize=9.0)

    ax.set_title('PHÂN PHỐI TỔ HỢP BỘ LỌC TIỀN XỬ LÝ THÍCH ỨNG\n(Adaptive Preprocessing trên 1.182 frames video thực tế)',
                 fontsize=11.5, fontweight='bold', pad=14)

    plt.tight_layout()
    donut_path = figures_dir / "adaptive_preprocess_donut.png"
    plt.savefig(str(donut_path), dpi=300)
    plt.close()
    print(f"Generated: {donut_path}")

if __name__ == '__main__':
    generate_alpr_visualizations()
