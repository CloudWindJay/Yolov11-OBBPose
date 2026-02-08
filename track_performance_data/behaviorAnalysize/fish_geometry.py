import numpy as np
from scipy.signal import find_peaks  # 可保留（未直接使用），方便以后切换峰检测


# --- 保持不变 ---
def get_flow_speed(frame_count, fps, mode="schedule", v_flow_value=0.0):
    if mode == "fixed":
        return v_flow_value
    elif mode == "schedule":
        minute = 60
        idx = frame_count / (fps * minute)
        if idx < 2:
            return 11
        elif idx < 4:
            return 18
        elif idx < 6:
            return 25
        elif idx < 8:
            return 32
        elif idx < 10:
            return 39
        elif idx < 12:
            return 46
        elif idx < 14:
            return 53
        elif idx < 16:
            return 60
        elif idx < 18:
            return 67
        elif idx < 20:
            return 74
        else:
            return 0
    else:
        raise ValueError(f"Unknown flow mode: {mode}")


# --- 保持不变 ---
def calculate_speed_with_flow(positions, fps, ratio=1.0, v_flow=0.0):
    if len(positions) < 2 or fps <= 0:
        return [], 0.0
    inst_speeds = []
    for i in range(1, len(positions)):
        dx = positions[i][0] - positions[i - 1][0]
        dy = positions[i][1] - positions[i - 1][1]
        vx = dx * ratio * fps + v_flow
        vy = dy * ratio * fps
        v = np.sqrt(vx ** 2 + vy ** 2)
        inst_speeds.append(v)
    avg_speed = float(np.mean(inst_speeds)) if inst_speeds else 0.0
    return inst_speeds, avg_speed


# --- 保持不变（用于可视化和计算平均曲率） ---
def calculate_curvature(keypoints, ratio=1.0, return_curve=False):
    if hasattr(keypoints, "data"): keypoints = keypoints.data
    if hasattr(keypoints, "cpu"): keypoints = keypoints.detach().cpu().numpy()
    if keypoints.ndim == 3: keypoints = keypoints[0]
    visible = keypoints[keypoints[:, 2] > 0.1][:, :2]
    if len(visible) < 3:
        return (0.0, (None, None)) if return_curve else 0.0
    pts_fit = np.polyfit(visible[:, 0], visible[:, 1], 2)
    x_min, x_max = np.min(visible[:, 0]), np.max(visible[:, 0])
    if x_max - x_min < 2:
        return (0.0, (None, None)) if return_curve else 0.0
    plotx = np.linspace(x_min, x_max, int(x_max - x_min))
    ploty = pts_fit[0] * plotx ** 2 + pts_fit[1] * plotx + pts_fit[2]
    curve_length = 0.0
    for i in range(1, len(plotx)):
        dx = (plotx[i] - plotx[i - 1]) * ratio
        dy = (ploty[i] - ploty[i - 1]) * ratio
        curve_length += np.sqrt(dx ** 2 + dy ** 2)
    if curve_length < 1e-6:
        return (0.0, (None, None)) if return_curve else 0.0
    angle_change = 0.0
    for i in range(1, len(plotx) - 1):
        dx1, dy1 = (plotx[i] - plotx[i - 1]), (ploty[i] - ploty[i - 1])
        dx2, dy2 = (plotx[i + 1] - plotx[i]), (ploty[i + 1] - ploty[i])
        angle1 = np.arctan2(dy1, dx1)
        angle2 = np.arctan2(dy2, dx2)
        angle_change += (angle2 - angle1)
    curvature = abs(angle_change / curve_length)
    return (curvature, (plotx, ploty)) if return_curve else curvature


# --- 保持不变 ---
def calculate_SAI(positions, fps, ratio=1.0, v_flow=0.0, scale=1e-2):
    if len(positions) < 2 or fps <= 0: return 0.0
    dt = 1.0 / fps
    total_area = 0.0
    for i in range(1, len(positions)):
        dx = positions[i][0] - positions[i - 1][0]
        dy = positions[i][1] - positions[i - 1][1]
        L = np.sqrt(dx ** 2 + dy ** 2)
        v = ratio * (L / dt) + v_flow
        total_area += v * dt
    return total_area * scale


# --- 改动1：St 用峰–峰振幅，TBA 继续返回半振幅 ---
def calculate_TBA_and_St(keypoints_series, speed, tbf, ratio=0.0384):
    """
    返回:
      TBA_cm: 半振幅（cm）
      St:     用峰–峰振幅 A_pp 计算的 Strouhal 数
    """
    if not keypoints_series or speed <= 0 or tbf <= 0:
        return 0.0, 0.0

    tail_offsets = []
    for kps in keypoints_series:
        if kps is None or len(kps) < 6:
            continue
        head, body2, tail = kps[1, :2], kps[3, :2], kps[4, :2]
        if np.all(head == 0) or np.all(body2 == 0) or np.all(tail == 0):
            continue
        axis_vec = body2 - head
        axis_vec /= (np.linalg.norm(axis_vec) + 1e-6)
        perp_vec = np.array([-axis_vec[1], axis_vec[0]])
        tail_vec = tail - head
        offset = np.dot(tail_vec, perp_vec)
        tail_offsets.append(offset * ratio)  # cm

    if len(tail_offsets) < 2:
        return 0.0, 0.0

    # 峰–峰振幅（cm）
    A_pp_cm = float(np.max(tail_offsets) - np.min(tail_offsets))
    TBA_cm  = A_pp_cm / 2.0  # 半振幅，保持对外字段含义
    # St 用峰–峰振幅，速度/振幅统一换算到 m
    St = (tbf * (A_pp_cm / 100.0)) / ((speed / 100.0) + 1e-6)
    return TBA_cm, St


# --- 改动2：TBF 计算分母对齐整秒；其余逻辑保持简单 ---
def calculate_TBF_from_keypoints(keypoints_series, fps, ratio=0.0384, amp_thresh_cm=0.1):
    """
    计算 TBF（尾摆频率）：
      - 信号：尾尖相对躯干轴线的带符号横向偏移（单位 cm）
      - 逐秒窗口：若该秒峰–峰振幅 < amp_thresh_cm ⇒ 视为静止，TBF_sec=0
      - 否则用零交叉计周期：TBF_sec = (零交叉数/2)/1s
      - 全局 TBF = 总周期数 / 整秒数
    返回:
      avg_TBF (Hz), TBT(总周期数), tbf_per_sec (list)
    """
    win = int(round(fps)) if fps > 0 else 0
    if not keypoints_series or win <= 0 or len(keypoints_series) < win:
        return 0.0, 0.0, []

    # 1) 带符号尾部偏移（cm）
    signed_offsets = []
    for kps in keypoints_series:
        if kps is None or len(kps) < 6:
            signed_offsets.append(0.0)
            continue
        head, body2, tail = kps[1, :2], kps[3, :2], kps[4, :2]
        if np.all(head == 0) or np.all(body2 == 0) or np.all(tail == 0):
            signed_offsets.append(0.0)
            continue
        axis_vec = body2 - head
        axis_vec /= (np.linalg.norm(axis_vec) + 1e-6)
        perp_vec = np.array([-axis_vec[1], axis_vec[0]])
        tail_vec = tail - head
        offset = np.dot(tail_vec, perp_vec)
        signed_offsets.append(float(offset * ratio))

    # 2) 逐秒统计
    n_frames = len(signed_offsets)
    n_seconds = n_frames // win
    if n_seconds <= 0:
        return 0.0, 0.0, []

    tbf_per_sec = []
    total_cycles = 0.0

    for sec in range(n_seconds):
        start = sec * win
        end = (sec + 1) * win
        segment = np.asarray(signed_offsets[start:end], dtype=float)

        # 幅度过滤：静止秒
        amp_pp = float(np.max(segment) - np.min(segment))
        if amp_pp < amp_thresh_cm:
            tbf_per_sec.append(0.0)
            continue

        # 零交叉计数 -> 周期数
        zero_crossings = np.where(np.diff(np.sign(segment)) != 0)[0]
        num_cycles = len(zero_crossings) / 2.0
        total_cycles += num_cycles
        tbf_per_sec.append(num_cycles)  # 1秒窗，直接是 Hz

    # 3) 全局 TBF：用整秒数作为分母，更严谨
    total_time_sec = float(n_seconds)
    avg_TBF = (total_cycles / total_time_sec) if total_time_sec > 0 else 0.0
    TBT = total_cycles

    return avg_TBF, TBT, tbf_per_sec


# --- 汇总：保持接口不变，仅调用更新后的函数 ---
def summarize_metrics(positions, curvatures, keypoints_series, fps, ratio=0.0384, v_flow=0.0):
    metrics = {}

    # 1. 速度和 SAI
    inst_speeds, avg_speed = calculate_speed_with_flow(positions, fps, ratio=ratio, v_flow=v_flow)
    metrics["avg_speed"] = avg_speed
    metrics["inst_speeds"] = inst_speeds
    metrics["SAI"] = calculate_SAI(positions, fps, ratio=ratio, v_flow=v_flow)

    # 2. TBF & TBT
    avg_TBF, TBT, tbf_per_sec = calculate_TBF_from_keypoints(keypoints_series, fps, ratio)
    metrics["TBF"] = avg_TBF
    metrics["TBT"] = TBT
    metrics["TBF_per_sec"] = tbf_per_sec

    # 3. 平均曲率
    metrics["mean_curv"] = float(np.mean(curvatures)) if curvatures else 0.0

    # 4. TBA & Strouhal（St 使用峰–峰振幅）
    if avg_speed > 0 and avg_TBF > 0:
        tba_cm, St = calculate_TBA_and_St(keypoints_series, avg_speed, avg_TBF, ratio=ratio)
    else:
        tba_cm, St = 0.0, 0.0
    metrics["TBA"] = tba_cm
    metrics["Strouhal"] = St

    return metrics