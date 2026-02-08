import os
import math
import pandas as pd
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns

# Use TkAgg if needed
try:
    matplotlib.use("TkAgg")
except:
    pass

# === PARAMETERS ===
base_dir = r"E:\LittlePaperProject\Fishes\obbpose_filtered\track_performance_data\video_results"
prefix_2 = "2fishes_1"
prefix_12 = "12fishes_1"
fps = 30


# ==========================================
# 1. LOGIC FUNCTIONS
# ==========================================
def _movavg(x, k):
    if k <= 1: return x
    ker = np.ones(int(k), float) / int(k)
    return np.convolve(x, ker, mode='same')


def detect_still_by_curvature(curvature, fps, win_sec=1.0,
                              hp_sec=1.8, frac=0.5, amp_floor=0.02,
                              std_floor=0.01, use_slope=True,
                              slope_floor=0.002, min_run_sec=2):
    curv = np.asarray(curvature, float)
    W = max(1, int(round(win_sec * fps)))
    H = max(1, int(round(hp_sec * fps)))
    curv_hp = curv - _movavg(curv, H)
    nsec = len(curv_hp) // W
    A, S, B = [], [], []
    t = np.arange(W) / float(fps)
    for s in range(nsec):
        seg = curv_hp[s * W:(s + 1) * W]
        A.append(float(np.ptp(seg)))
        S.append(float(np.std(seg)))
        if use_slope and len(seg) >= 2:
            k = np.polyfit(t, seg, 1)[0]
            B.append(abs(float(k)))
        else:
            B.append(0.0)
    A = np.asarray(A);
    S = np.asarray(S);
    B = np.asarray(B)
    A_thr = max(amp_floor, np.median(A) * frac)
    S_thr = max(std_floor, np.median(S) * frac)
    B_thr = max(slope_floor, np.median(B) * frac) if use_slope else np.inf
    votes = (A < A_thr).astype(int) + (S < S_thr).astype(int) + (B < B_thr).astype(int)
    still = votes >= 2
    min_len = int(round(min_run_sec / win_sec))
    if min_len > 1:
        m = still.astype(int)
        i = 0
        while i < len(m):
            if m[i] == 1:
                j = i
                while j < len(m) and m[j] == 1:
                    j += 1
                if j - i < min_len:
                    m[i:j] = 0
                i = j
            else:
                i += 1
        still = m.astype(bool)
    feats = dict(ptp=A, std=S, slope=B)
    return still, feats


# ==========================================
# 2. DATA LOADING
# ==========================================
def load_summary(prefix):
    path = os.path.join(base_dir, f"{prefix}_summary.csv")
    if not os.path.exists(path): return pd.DataFrame()
    return pd.read_csv(path)


def load_timeseries(prefix):
    path = os.path.join(base_dir, f"{prefix}_timeseries.csv")
    if not os.path.exists(path): return pd.DataFrame()
    return pd.read_csv(path)


def load_tbf_seconds(prefix):
    path = os.path.join(base_dir, f"{prefix}_tbf_seconds.csv")
    if not os.path.exists(path): return pd.DataFrame()
    return pd.read_csv(path)


# ==========================================
# 3. MAIN PLOTTING ROUTINE
# ==========================================
if __name__ == '__main__':

    # --- Load Data ---
    df2 = load_summary(prefix_2)
    df12 = load_summary(prefix_12)

    dfs_to_concat = []
    if not df2.empty:
        df2['Group'] = '2-Fish Trial'
        dfs_to_concat.append(df2)
    if not df12.empty:
        df12['Group'] = '12-Fish Trial'
        dfs_to_concat.append(df12)

    if dfs_to_concat:
        df_all = pd.concat(dfs_to_concat, ignore_index=True)
    else:
        print("Error: No summary data found.")
        exit()

    ts_df = load_timeseries(prefix_2)
    tbf_df = load_tbf_seconds(prefix_2)

    # =======================================================
    # PLOT 1: SAI (Violin Plot)
    # =======================================================
    plt.figure(figsize=(8, 6))
    ax_sai = plt.gca()

    sns.violinplot(data=df_all, x='Group', y='SAI', ax=ax_sai,
                   inner=None, color='skyblue', linewidth=0, alpha=0.4)
    sns.stripplot(data=df_all, x='Group', y='SAI', ax=ax_sai,
                  hue='Group', palette='dark:blue', size=8, jitter=True, legend=False)

    ax_sai.set_title('SAI Distribution (Population)', fontsize=14, fontweight='bold')
    ax_sai.set_ylabel('Swimming Ability Index (SAI)', fontsize=12)
    ax_sai.set_xlabel('')
    ax_sai.grid(axis='y', linestyle='--', alpha=0.5)

    plt.tight_layout()
    plt.savefig(os.path.join(base_dir, "SAI.png"), dpi=300)
    print("Saved SAI.png")
    plt.close()

    # =======================================================
    # PLOT 2: Strouhal (Scatter)
    # =======================================================
    plt.figure(figsize=(8, 6))
    ax_st = plt.gca()

    # Band
    ax_st.axhspan(0.2, 0.4, color='green', alpha=0.15, label='Optimal (0.2-0.4)')
    ax_st.axhline(0.2, color='green', linestyle='--', linewidth=0.8)
    ax_st.axhline(0.4, color='green', linestyle='--', linewidth=0.8)

    # Scatter
    sns.scatterplot(data=df_all, x='avg_speed', y='Strouhal', hue='Group',
                    style='Group', s=120, ax=ax_st, palette='deep', alpha=0.9, zorder=10)

    ax_st.set_title('Hydrodynamic Efficiency (St)', fontsize=14, fontweight='bold')
    ax_st.set_ylabel('Strouhal Number (St)', fontsize=12)
    ax_st.set_xlabel('Average Speed (cm/s)', fontsize=12)

    # --- ADJUSTMENT: Legend Top Right + Y-Limit Increase ---
    # We increase the Y-axis upper limit by 15% so the legend has empty space to sit in
    y_max = df_all['Strouhal'].max()
    ax_st.set_ylim(bottom=0.15, top=y_max * 1.15)

    ax_st.legend(loc='upper right', frameon=True, framealpha=0.9)
    ax_st.grid(True, linestyle=':', alpha=0.6)

    plt.tight_layout()
    plt.savefig(os.path.join(base_dir, "St.png"), dpi=300)
    print("Saved St.png")
    plt.close()

    # =======================================================
    # PLOT 3: TBF (Time Series)
    # =======================================================
    plt.figure(figsize=(10, 5))
    ax_tbf = plt.gca()

    fish_ids = tbf_df['fish_id'].unique()
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c']

    for i, fid in enumerate(fish_ids):
        subset = tbf_df[tbf_df['fish_id'] == fid].sort_values('second')
        color = colors[i % len(colors)]
        ax_tbf.plot(subset['second'], subset['TBF_sec'],
                    label=f'Fish {int(fid)}', color=color, linewidth=2, alpha=0.8)

    ax_tbf.set_title('Tail Beat Frequency (TBF) over Time', fontsize=14, fontweight='bold')
    ax_tbf.set_ylabel('Frequency (Hz)', fontsize=12)
    ax_tbf.set_xlabel('Time (s)', fontsize=12)
    ax_tbf.legend(loc='upper right')
    ax_tbf.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(base_dir, "TBF.png"), dpi=300)
    print("Saved TBF.png")
    plt.close()

    # =======================================================
    # PLOT 4: QSS (Validation)
    # =======================================================
    plt.figure(figsize=(10, 5))
    ax_qss = plt.gca()

    # Use Fish 2 (Index 1) if available
    if len(fish_ids) >= 2:
        target_fish_id = fish_ids[1]
    else:
        target_fish_id = fish_ids[0]

    fish_ts = ts_df[ts_df['fish_id'] == target_fish_id].sort_values('frame_id')

    if not fish_ts.empty:
        curvature_data = fish_ts['curvature'].values
        still_mask, _ = detect_still_by_curvature(
            curvature_data, fps,
            hp_sec=1.8, frac=0.5, amp_floor=0.02,
            std_floor=0.01, min_run_sec=2
        )
        time_array = fish_ts['frame_id'] / fps

        ax_qss.plot(time_array, curvature_data, color='#333333', linewidth=1, label='Body Curvature')

        for sec_idx, is_still in enumerate(still_mask):
            if is_still:
                ax_qss.axvspan(sec_idx, sec_idx + 1, color='red', alpha=0.15, lw=0)

        from matplotlib.patches import Patch

        legend_elements = [
            plt.Line2D([0], [0], color='#333333', lw=1, label='Curvature'),
            Patch(facecolor='red', alpha=0.15, label='QSS: Stationary')
        ]

        ax_qss.set_title(f'QSS Validation (Fish {int(target_fish_id)})', fontsize=14, fontweight='bold')
        ax_qss.set_ylabel('Curvature (rad/cm)', fontsize=12)
        ax_qss.set_xlabel('Time (s)', fontsize=12)
        ax_qss.legend(handles=legend_elements, loc='upper right')
        ax_qss.grid(True, alpha=0.2)

        ymax = np.percentile(curvature_data, 99) * 1.5
        ax_qss.set_ylim(0, ymax)

    plt.tight_layout()
    plt.savefig(os.path.join(base_dir, "QSS.png"), dpi=300)
    print("Saved QSS.png")
    plt.close()