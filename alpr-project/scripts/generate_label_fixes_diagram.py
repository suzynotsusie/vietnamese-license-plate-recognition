import sys
import pandas as pd
import numpy as np
from pathlib import Path
import cv2
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_ROOT.parent
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from alpr.paths import load_paths, resolve_vnlp_detection_dir

# Configure Times New Roman typography for academic presentation
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['mathtext.fontset'] = 'stix'


def generate_super_legible_diagram():
    paths = load_paths(verbose=False)
    csv_path = PROJECT_ROOT / "data" / "labels" / "label_fixes.csv"
    vnlp_det_dir = resolve_vnlp_detection_dir(paths["vnlp_root"])
    report_img_dir = (
        REPO_ROOT / "bao_cao" / "images" / "dataset"
        if (REPO_ROOT / "bao_cao").is_dir()
        else PROJECT_ROOT / "reports" / "figures"
    )
    output_png = report_img_dir / "vnlp_label_fixes.png"
    output_pdf = report_img_dir / "vnlp_label_fixes.pdf"

    df = pd.read_csv(csv_path)
    fixed_df = df[df['status'] == 'fixed'].copy().reset_index(drop=True)
    num_items = len(fixed_df)

    ncols = 6
    nrows = 7

    # Large Figure dimensions: width 16.5 inches, height 15.5 inches at 300 DPI
    fig, axes = plt.subplots(nrows, ncols, figsize=(16.5, 15.5), dpi=300)
    fig.patch.set_facecolor('#FFFFFF')

    # Generous Spacing with safe top margin to prevent title clipping
    plt.subplots_adjust(left=0.015, right=0.985, top=0.955, bottom=0.020, wspace=0.10, hspace=0.44)

    for idx in range(nrows * ncols):
        r = idx // ncols
        c = idx % ncols
        ax = axes[r, c]

        if idx < num_items:
            row = fixed_df.iloc[idx]
            rp = row['rel_path'].lstrip('/\\')
            sub_rp = rp[len('detection/'):] if rp.startswith('detection/') else rp
            img_p = vnlp_det_dir / sub_rp
            if not img_p.exists():
                img_p = paths["vnlp_root"] / rp

            img = cv2.imread(str(img_p))
            if img is not None:
                parts = img_p.stem.split('_')
                x1, y1, x2, y2 = map(int, parts[-4:])
                h, w = img.shape[:2]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                crop = img[y1:y2, x1:x2]
                # Subtle 2px clean border directly around the crop image itself
                crop = cv2.copyMakeBorder(crop, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=[160, 160, 160])
                crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                ax.imshow(crop_rgb)
            else:
                ax.text(0.5, 0.5, "Image Missing", ha='center', va='center')

            # Completely remove outer bounding box and ticks
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.set_xticks([])
            ax.set_yticks([])

            # Extra Large Bold Title (21.0pt bold) WITHOUT ANY BOUNDING BOX FRAME
            raw_lbl = str(row['raw_label']).strip()
            fix_lbl = str(row['fixed_label']).strip()

            title_text = f"Gốc: {raw_lbl}\n→ Sửa: {fix_lbl}"
            ax.set_title(title_text, fontsize=21.0, fontweight='bold', pad=8.0, linespacing=1.22,
                         color='#000000')
        else:
            ax.axis('off')

    output_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(output_png), dpi=300, facecolor='#FFFFFF', edgecolor='none')
    plt.savefig(str(output_pdf), format='pdf')
    plt.close()
    print("Generated super legible fixes diagram without frames (21pt font) successfully!")

if __name__ == '__main__':
    generate_super_legible_diagram()
