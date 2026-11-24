import pandas as pd
import numpy as np
from pathlib import Path
import cv2
import matplotlib.pyplot as plt

# Configure Times New Roman typography for academic presentation
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['mathtext.fontset'] = 'stix'

def generate_super_legible_diagram():
    csv_path = Path("D:/vietnamese-license-plate-recognition/alpr-project/data/labels/label_fixes.csv")
    vnlp_root = Path("E:/vietnamese-license-plate-recognition/VNLP")
    output_png = Path("D:/vietnamese-license-plate-recognition/bao_cao/images/dataset/vnlp_label_fixes.png")
    output_pdf = Path("D:/vietnamese-license-plate-recognition/bao_cao/images/dataset/vnlp_label_fixes.pdf")

    df = pd.read_csv(csv_path)
    fixed_df = df[df['status'] == 'fixed'].copy().reset_index(drop=True)
    num_items = len(fixed_df)

    ncols = 6
    nrows = 7

    # Large Figure dimensions: width 16.0 inches, height 15.0 inches at 300 DPI
    fig, axes = plt.subplots(nrows, ncols, figsize=(16.0, 15.0), dpi=300)
    fig.patch.set_facecolor('#FFFFFF')

    # Balanced Spacing
    plt.subplots_adjust(left=0.015, right=0.985, top=0.975, bottom=0.015, wspace=0.14, hspace=0.48)

    c_border = '#2B5B84'        # Steel Blue Border (Consistent with Fig 3.1 & 4.1)
    c_fill_hdr = '#EBF3FA'      # Light Pastel Blue Header Box
    c_cell_bg = '#F8F9FA'       # Soft Off-white Background for empty margins

    for idx in range(nrows * ncols):
        r = idx // ncols
        c = idx % ncols
        ax = axes[r, c]

        if idx < num_items:
            row = fixed_df.iloc[idx]
            rp = row['rel_path'].lstrip('/\\')
            img_p = vnlp_root / rp
            if not img_p.exists():
                img_p = vnlp_root / 'detection' / rp

            ax.set_facecolor(c_cell_bg)

            img = cv2.imread(str(img_p))
            if img is not None:
                parts = img_p.stem.split('_')
                x1, y1, x2, y2 = map(int, parts[-4:])
                h, w = img.shape[:2]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                crop = img[y1:y2, x1:x2]
                crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                ax.imshow(crop_rgb)
            else:
                ax.text(0.5, 0.5, "Image Missing", ha='center', va='center')

            # Clean border around crop image
            for spine in ax.spines.values():
                spine.set_edgecolor(c_border)
                spine.set_linewidth(1.3)
            ax.set_xticks([])
            ax.set_yticks([])

            # Huge Bold Title (Font 17.0pt bold with pastel blue badge)
            raw_lbl = str(row['raw_label']).strip()
            fix_lbl = str(row['fixed_label']).strip()

            title_text = f"Gốc: {raw_lbl}\n→ Sửa: {fix_lbl}"
            ax.set_title(title_text, fontsize=17.0, fontweight='bold', pad=8.0, linespacing=1.25,
                         color='#0B2545',
                         bbox=dict(boxstyle='round,pad=0.32', facecolor=c_fill_hdr, edgecolor=c_border, lw=1.2))
        else:
            ax.axis('off')

    output_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(output_png), dpi=300, facecolor='#FFFFFF', edgecolor='none')
    plt.savefig(str(output_pdf), format='pdf')
    plt.close()
    print("Generated super legible fixes diagram successfully (17pt title)!")

if __name__ == '__main__':
    generate_super_legible_diagram()
