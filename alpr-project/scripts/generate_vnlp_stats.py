"""Generate Figure 2.2 (VNLP dataset statistics) in color with B&W-safe luminance & hatching."""

from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["font.size"] = 11.5
plt.rcParams["hatch.color"] = "#1A1A1A"
plt.rcParams["hatch.linewidth"] = 0.85


# Color + luminance + hatch palette: clearly distinct in both full color and grayscale print
GROUP_META = [
    ("one_row", "Ô tô 1 dòng", "#1B4F72", ""),         # Dark Navy (lum ~31%, solid)
    ("two_rows", "Ô tô 2 dòng", "#F39C12", "///"),     # Bright Amber (lum ~61%, diagonal)
    ("two_rows_label_xe_may", "Xe máy 2 dòng", "#A3E4D7", "xxx"),  # Pale Mint (lum ~81%, cross)
]


def _style_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#333333")
    ax.spines["bottom"].set_color("#333333")
    ax.spines["left"].set_linewidth(1.0)
    ax.spines["bottom"].set_linewidth(1.0)


def generate_vnlp_stats() -> None:
    project_root = Path(__file__).resolve().parents[1]
    repo_root = project_root.parent
    manifest_path = project_root / "data" / "labels" / "vnlp_manifest.csv"
    figures_dir = project_root / "reports" / "figures"
    dataset_img_dir = (
        repo_root / "bao_cao" / "images" / "dataset"
        if (repo_root / "bao_cao").is_dir()
        else figures_dir
    )
    figures_dir.mkdir(parents=True, exist_ok=True)
    dataset_img_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(manifest_path, dtype={"province": str})
    ok = df[df["label"].fillna("") != ""].copy()
    ok["province_str"] = ok["province"].fillna("").astype(str).str.replace(".0", "", regex=False)
    ok["len"] = ok["label"].astype(str).str.len()
    ok["rel_w"] = (ok["x2"] - ok["x1"]) / 640.0 * 100.0

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.0), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")

    # ------------------------------------------------------------------
    # (a) Số ảnh theo nhóm biển (tổng 37.297)
    # ------------------------------------------------------------------
    ax_a = axes[0, 0]
    counts_a = df["subset"].value_counts()
    y_a = np.arange(len(GROUP_META))
    vals_a = [int(counts_a[key]) for key, _, _, _ in GROUP_META]
    labels_a = [label for _, label, _, _ in GROUP_META]

    for idx, (key, label, col, hat) in enumerate(GROUP_META):
        v = int(counts_a[key])
        ax_a.barh(
            idx,
            v,
            height=0.56,
            color=col,
            hatch=hat,
            edgecolor="#111111",
            linewidth=1.1,
            zorder=3,
        )
        ax_a.text(v + 380, idx, f"{v:,}".replace(",", "."), va="center", fontsize=11.0, fontweight="bold", color="#111111")

    ax_a.set_yticks(y_a)
    ax_a.set_yticklabels(labels_a, fontsize=11.2, color="#111111")
    ax_a.invert_yaxis()
    ax_a.set_xlim(0, 23200)
    ax_a.grid(True, axis="x", linestyle="-", color="#E2E2E2", alpha=0.8, zorder=0)
    ax_a.set_title("(a) Số ảnh theo nhóm biển (tổng 37.297)", loc="left", fontsize=12.5, fontweight="bold", pad=8)
    _style_axes(ax_a)

    # ------------------------------------------------------------------
    # (b) Phân bố mã tỉnh: 36 (Thanh Hóa) áp đảo
    # ------------------------------------------------------------------
    ax_b = axes[0, 1]
    prov_counts = ok["province_str"].value_counts()
    top7 = prov_counts.head(7)
    other_cnt = int(prov_counts.iloc[7:].sum())
    prov_items = [(f"Mã {k}", int(v)) for k, v in top7.items()] + [("Còn lại", other_cnt)]
    total_ok = len(ok)

    y_b = np.arange(len(prov_items))
    for idx, (pname, cnt) in enumerate(prov_items):
        is_top = idx == 0
        col = "#1B4F72" if is_top else "#AED6F1"
        hat = "" if is_top else "///"
        ax_b.barh(
            idx,
            cnt,
            height=0.64,
            color=col,
            hatch=hat,
            edgecolor="#111111",
            linewidth=1.0,
            zorder=3,
        )
        pct = cnt / total_ok * 100.0
        ax_b.text(cnt + 450, idx, f"{pct:.1f}%", va="center", fontsize=10.8, fontweight="bold" if is_top else "normal", color="#111111")

    ax_b.set_yticks(y_b)
    ax_b.set_yticklabels([p[0] for p in prov_items], fontsize=10.8, color="#111111")
    ax_b.invert_yaxis()
    ax_b.set_xlim(0, 33800)
    ax_b.grid(True, axis="x", linestyle="-", color="#E2E2E2", alpha=0.8, zorder=0)
    ax_b.set_title("(b) Phân bố mã tỉnh: 36 (Thanh Hóa) áp đảo", loc="left", fontsize=12.5, fontweight="bold", pad=8)
    _style_axes(ax_b)

    # ------------------------------------------------------------------
    # (c) Độ dài chuỗi nhãn theo nhóm
    # ------------------------------------------------------------------
    ax_c = axes[1, 0]
    ct = pd.crosstab(ok["len"], ok["subset"], normalize="columns") * 100.0
    len_vals = [6, 7, 8, 9, 10]
    x_c = np.arange(len(len_vals))
    bar_w = 0.25

    for g_idx, (key, label, col, hat) in enumerate(GROUP_META):
        heights = [float(ct.loc[lv, key]) if lv in ct.index else 0.0 for lv in len_vals]
        offset = (g_idx - 1) * (bar_w + 0.02)
        ax_c.bar(
            x_c + offset,
            heights,
            width=bar_w,
            color=col,
            hatch=hat,
            edgecolor="#111111",
            linewidth=1.0,
            label=label,
            zorder=3,
        )

    ax_c.set_xticks(x_c)
    ax_c.set_xticklabels([str(v) for v in len_vals], fontsize=11.0)
    ax_c.set_xlabel("Số ký tự trong nhãn", fontsize=11.2)
    ax_c.set_ylabel("% ảnh trong nhóm", fontsize=11.2)
    ax_c.set_ylim(0, 95)
    ax_c.grid(True, axis="y", linestyle="-", color="#E2E2E2", alpha=0.8, zorder=0)
    ax_c.set_title("(c) Độ dài chuỗi nhãn theo nhóm", loc="left", fontsize=12.5, fontweight="bold", pad=8)
    legend_patches = [
        Patch(facecolor=col, edgecolor="#111111", hatch=hat, linewidth=1.0, label=label)
        for _, label, col, hat in GROUP_META
    ]
    ax_c.legend(
        handles=legend_patches,
        loc="upper left",
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#CCCCCC",
        fontsize=10.5,
        handlelength=2.2,
        handleheight=1.15,
    )
    _style_axes(ax_c)

    # ------------------------------------------------------------------
    # (d) Kích thước biển trong khung hình
    # ------------------------------------------------------------------
    ax_d = axes[1, 1]
    box_data = [ok.loc[ok["subset"] == key, "rel_w"].values for key, _, _, _ in GROUP_META]
    bp = ax_d.boxplot(
        box_data,
        positions=[0, 1, 2],
        vert=False,
        showfliers=False,
        patch_artist=True,
        widths=0.52,
        medianprops=dict(color="#111111", linewidth=2.0),
        whiskerprops=dict(color="#444444", linewidth=1.2),
        capprops=dict(color="#444444", linewidth=1.2),
    )

    for patch, (_, _, col, hat), vals in zip(bp["boxes"], GROUP_META, box_data):
        patch.set_facecolor(col)
        patch.set_edgecolor("#111111")
        patch.set_linewidth(1.1)
        patch.set_hatch(hat)

    for idx, vals in enumerate(box_data):
        med = float(np.median(vals))
        ax_d.text(med, idx - 0.36, f"trung vị {med:.0f}%", ha="center", va="bottom", fontsize=10.5, color="#111111")

    ax_d.set_yticks([0, 1, 2])
    ax_d.set_yticklabels([label for _, label, _, _ in GROUP_META], fontsize=11.2, color="#111111")
    ax_d.invert_yaxis()
    ax_d.set_xlim(0, 102)
    ax_d.set_xlabel("Chiều rộng biển số / chiều rộng ảnh (%)", fontsize=11.2)
    ax_d.grid(True, axis="x", linestyle="-", color="#E2E2E2", alpha=0.8, zorder=0)
    ax_d.set_title("(d) Kích thước biển trong khung hình", loc="left", fontsize=12.5, fontweight="bold", pad=8)
    _style_axes(ax_d)

    plt.tight_layout(pad=1.6, w_pad=2.2, h_pad=2.0)

    png_out = figures_dir / "vnlp_stats.png"
    pdf_out = dataset_img_dir / "vnlp_stats.pdf"
    plt.savefig(str(png_out), dpi=300)
    plt.savefig(str(pdf_out), format="pdf")
    plt.close()
    print(f"Generated: {png_out} and {pdf_out}")


if __name__ == "__main__":
    generate_vnlp_stats()
