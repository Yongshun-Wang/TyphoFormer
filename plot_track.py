"""
plot_track.py
--------------------------------------------------
读取 predict_track.py 生成的 CSV, 仿照 assets/MILTON_Track_Prediction.png 风格绘制轨迹图。

运行环境: conda 的 `sci` 环境 (需要 matplotlib + cartopy)
    conda activate sci
    python plot_track.py --csv outputs/AL142024_MILTON_track.csv

可选:
    --mode pred       作者原始预测方式 (默认)
    --mode pred_fair  无标签泄露的预测方式
    --full_truth      真值画完整轨迹 (含前 12 个仅作为输入的历史点)
"""

import os
import argparse
import pandas as pd
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature

plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["mathtext.fontset"] = "stix"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="outputs/AL142024_MILTON_track.csv")
    ap.add_argument("--mode", default="pred", choices=["pred", "pred_fair"])
    ap.add_argument("--full_truth", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    plot_df = df if args.full_truth else df.dropna(subset=[f"{args.mode}_lat"])
    t_lat, t_lon = plot_df["true_lat"].values, plot_df["true_lon"].values
    p = df.dropna(subset=[f"{args.mode}_lat"])
    p_lat, p_lon = p[f"{args.mode}_lat"].values, p[f"{args.mode}_lon"].values

    # 地图范围: 包住全部点并留边
    lons = list(t_lon) + list(p_lon)
    lats = list(t_lat) + list(p_lat)
    pad = 2.5
    extent = [min(lons) - pad, max(lons) + pad, min(lats) - pad * 2.5, max(lats) + pad]

    fig = plt.figure(figsize=(9, 4.8), dpi=200)
    ax = plt.axes(projection=ccrs.PlateCarree())
    ax.set_extent(extent, crs=ccrs.PlateCarree())

    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#efefdb")
    ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="#97b6e1")
    ax.add_feature(cfeature.COASTLINE.with_scale("50m"), linewidth=0.8)
    ax.add_feature(cfeature.LAKES.with_scale("50m"), facecolor="#97b6e1", alpha=0.6)
    ax.add_feature(cfeature.RIVERS.with_scale("50m"), edgecolor="#97b6e1", linewidth=0.6)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), linestyle=":", linewidth=0.6, edgecolor="gray")

    tf = ccrs.PlateCarree()
    ax.plot(t_lon, t_lat, "-o", color="#3b7dbf", lw=2.2, ms=5, transform=tf,
            label=r"$\bf{Ground\ Truth}$", zorder=4)
    ax.plot(p_lon, p_lat, "-s", color="red", lw=2.0, ms=6, transform=tf,
            label=r"$\bf{TyphoFormer}$", zorder=5)
    ax.plot(t_lon[0], t_lat[0], "+", color="black", ms=14, mew=1.5, transform=tf,
            label="Start point", zorder=6)
    ax.plot(t_lon[-1], t_lat[-1], "x", color="black", ms=12, mew=1.5, transform=tf,
            label="End point", zorder=6)

    ax.legend(loc="lower center", ncol=2, fontsize=13, framealpha=0.8, fancybox=True)

    storm = os.path.basename(args.csv).replace("_track.csv", "")
    out = args.out or os.path.join(os.path.dirname(args.csv), f"{storm}_{args.mode}.png")
    plt.savefig(out, bbox_inches="tight")
    print(f"已保存: {out}")


if __name__ == "__main__":
    main()
