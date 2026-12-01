"""
predict_track.py
--------------------------------------------------
用训练好的 TyphoFormer (checkpoints/best_model.pt) 对某一场台风逐点预测路径，
结果保存为 CSV，供 plot_track.py 绘图。

运行环境: conda 的 `model` 环境 (需要 torch)
    conda activate model
    python predict_track.py --storm MILTON

输出: outputs/<typhoon_id>_track.csv
    列: idx, true_lat, true_lon, pred_lat, pred_lon, pred_fair_lat, pred_fair_lon

两种预测模式:
  pred_*      : 与作者 train/eval 代码完全一致, y_last = Y[:, 0, :]
                (注意: PRED_LEN=1 时 y_last 就是待预测的真实坐标本身, 存在标签泄露)
  pred_fair_* : y_last 改用"输入窗口最后一个时刻"的真实坐标 (无泄露的一步预测)
"""

import os
import glob
import argparse
import numpy as np
import pandas as pd
import torch

from model.TyphoFormer import TyphoFormer

D_NUM = 14
INPUT_LEN = 12
PRED_LEN = 1
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

CFG = {
    "model": {
        "input_dim": 14, "text_dim": 384, "embed_dim": 256, "output_dim": 2,
        "input_len": INPUT_LEN, "pred_len": PRED_LEN,
        "d_model": 256, "d_ff": 1024, "num_heads": 4, "num_layers": 3, "dropout": 0.1,
    }
}


def convert_latlon(val):
    val = str(val).strip()
    if val[-1] in "NE":
        return float(val[:-1])
    if val[-1] in "SW":
        return -float(val[:-1])
    return float(val)


def load_full_track(csv_path, typhoon_id):
    """从原始 CSV 读取该台风完整的真实轨迹 (按时间排序)"""
    df = pd.read_csv(csv_path, skipinitialspace=True, dtype=str)
    df.columns = [c.strip() for c in df.columns]
    df["typhoon_id"] = df["typhoon_id"].str.strip()
    g = df[df["typhoon_id"] == typhoon_id].copy()
    g = g.sort_values(by=["date", "time"]).reset_index(drop=True)
    lat = g["latitude"].apply(convert_latlon).to_numpy(np.float32)
    lon = g["longitude"].apply(convert_latlon).to_numpy(np.float32)
    return np.stack([lat, lon], axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--storm", default="MILTON", help="台风名或ID片段, 如 MILTON / AL142024")
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--csv", default="HURDAT_2new_3000.csv")
    ap.add_argument("--ckpt", default="checkpoints/best_model.pt")
    ap.add_argument("--out_dir", default="outputs")
    args = ap.parse_args()

    # 1. 在 train/val/test 中查找该台风的全部滑窗样本 (递归, 忽略 __MACOSX)
    files = [f for f in glob.glob(os.path.join(args.data_dir, "**", f"*{args.storm}*.npy"), recursive=True)
             if "__MACOSX" not in f and not os.path.basename(f).startswith("._")]
    if not files:
        raise FileNotFoundError(f"在 {args.data_dir} 中没有找到包含 '{args.storm}' 的 .npy 样本")
    files = sorted(files, key=lambda f: int(os.path.splitext(f)[0].rsplit("_", 1)[-1]))
    split = os.path.basename(os.path.dirname(files[0]))
    samples = [np.load(f, allow_pickle=True).item() for f in files]
    typhoon_id = samples[0]["id"]
    print(f"找到 {typhoon_id}: {len(samples)} 个样本 (所在目录: {split})")
    if split == "train":
        print("⚠ 注意: 该台风属于训练集, 预测结果不能代表泛化能力 (作者论文图中 MILTON 为测试样本)")

    # 2. 完整真实轨迹 (样本 i 的 target = track[i + INPUT_LEN])
    track = load_full_track(args.csv, typhoon_id)
    assert len(track) == len(samples) + INPUT_LEN + PRED_LEN - 1, \
        f"CSV 轨迹长度 {len(track)} 与样本数 {len(samples)} 不匹配"

    # 3. 加载模型
    model = TyphoFormer(CFG, debug=False).to(DEVICE)
    model.load_state_dict(torch.load(args.ckpt, map_location=DEVICE))
    model.eval()

    X = torch.tensor(np.stack([s["input"] for s in samples]), dtype=torch.float32, device=DEVICE)
    Y = torch.tensor(np.stack([s["target"] for s in samples]), dtype=torch.float32, device=DEVICE)
    X_num, X_text = X[..., :D_NUM], X[..., D_NUM:]

    idx = np.arange(len(samples))
    y_prev_true = torch.tensor(track[idx + INPUT_LEN - 1], dtype=torch.float32, device=DEVICE)

    with torch.no_grad():
        pred, _ = model(X_num, X_text, Y[:, 0, :], pred_steps=PRED_LEN)          # 作者原始方式
        pred_fair, _ = model(X_num, X_text, y_prev_true, pred_steps=PRED_LEN)  # 无泄露方式

    pred = pred[:, 0, :].cpu().numpy()
    pred_fair = pred_fair[:, 0, :].cpu().numpy()
    true = Y[:, 0, :].cpu().numpy()

    def hav(a, b):
        R = 6371.0
        la1, lo1, la2, lo2 = map(np.deg2rad, [a[:, 0], a[:, 1], b[:, 0], b[:, 1]])
        h = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
        return 2 * R * np.arcsin(np.sqrt(h))

    print(f"作者方式 平均误差: {hav(pred, true).mean():.2f} km")
    print(f"无泄露方式 平均误差: {hav(pred_fair, true).mean():.2f} km")

    # 4. 保存: 前 INPUT_LEN 个点只有真值 (作为历史观测), 之后是逐点预测
    os.makedirs(args.out_dir, exist_ok=True)
    n = len(track)
    out = pd.DataFrame({"idx": np.arange(n), "true_lat": track[:, 0], "true_lon": track[:, 1]})
    for name, arr in [("pred", pred), ("pred_fair", pred_fair)]:
        full = np.full((n, 2), np.nan, dtype=np.float32)
        full[INPUT_LEN:INPUT_LEN + len(arr)] = arr
        out[f"{name}_lat"], out[f"{name}_lon"] = full[:, 0], full[:, 1]
    out_path = os.path.join(args.out_dir, f"{typhoon_id}_track.csv")
    out.to_csv(out_path, index=False)
    print(f"已保存: {out_path}")


if __name__ == "__main__":
    main()
