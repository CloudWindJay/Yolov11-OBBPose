# 文件名: auto_tracker.py
# (请用下面的代码完整替换这个文件)

import os
import argparse
import time
import cv2
import numpy as np
import pandas as pd
import torch
from types import SimpleNamespace
from pathlib import Path

# ⚡️ 注意这里的导入，已经没有旧的 calculate_TBF
from track_performance_data.behaviorAnalysize.fish_geometry import (
    calculate_curvature, calculate_SAI,
    calculate_TBA_and_St,
    summarize_metrics, get_flow_speed, calculate_speed_with_flow
)

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from ultralytics import YOLO
from OBBPoseProcess.obbPoseBytetrack.FIXOBBTracker_detele_length import BYTETracker

# --- [这部分代码保持不变] ---
KP_COL = {0: (0, 0, 255), 1: (255, 0, 0), 2: (0, 255, 255), 3: (255, 255, 0), 4: (255, 0, 255), 5: (0, 128, 255)}
LINE_COL = (255, 255, 255)
isUseFlow = True
ID_LIMIT = 2
TEST_VIDEO = "videos/2fishes_1.mp4"
TEST_MODEL = "newioumodel/newIOURESULT/TADDH_s0/weights/best.pt"


def normalize_rotated_boxes(b):
    out = b.copy()
    for i, (cx, cy, w, h, a, _, _) in enumerate(out):
        if h > w:
            out[i, 2], out[i, 3], a = h, w, (a - np.pi / 2)
            if a < 0: a += np.pi
            out[i, 4] = a
    return out


def draw_rotated_box(img, obb, color, tid=None, score=None, thick=3):
    cx, cy, w, h, ang = obb
    rect = ((cx, cy), (w, h), np.degrees(ang))
    pts = cv2.boxPoints(rect).astype(int)
    cv2.drawContours(img, [pts], 0, color, thick)
    if tid is not None:
        top = pts[np.argmin(pts[:, 1])]
        txt = f"ID:{tid}" + (f" {score:.2f}" if score is not None else "")
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)
        tx, ty = int(top[0] - tw / 2), int(top[1] - 10)
        tx = max(5, min(img.shape[1] - tw - 5, tx))
        ty = max(th + 5, ty)
        cv2.rectangle(img, (tx - 3, ty - th - 3), (tx + tw + 3, ty + 3), (0, 0, 0), -1)
        cv2.putText(img, txt, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)


def draw_skeleton(img, kp, conf=0.5, pt_thick=6, ln_thick=2):
    if kp is None: return img
    arr = kp.data if hasattr(kp, 'data') else kp
    if isinstance(arr, torch.Tensor): arr = arr.cpu().numpy()
    if arr.ndim == 3: arr = arr[0]
    if arr.shape[0] < 6: return img
    conns = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)]
    for s, e in conns:
        if arr[s, 2] > conf and arr[e, 2] > conf:
            cv2.line(img, tuple(arr[s, :2].astype(int)), tuple(arr[e, :2].astype(int)), LINE_COL, ln_thick)
    for i, p in enumerate(arr):
        if p[2] > conf:
            cv2.circle(img, tuple(p[:2].astype(int)), pt_thick, KP_COL[i], -1)
    return img


class MyByteTracker:
    def __init__(self):
        self.tracker = BYTETracker(track_thresh=0.3, track_buffer=30, match_thresh=0.5, id_limit=ID_LIMIT)

    def update(self, dets, kp_obj):
        return self.tracker.update(dets, keypoints=kp_obj)


def yolo_to_dets_and_kp(res, conf_th=0.25):
    if res.obb is None: return np.empty((0, 7), np.float32), None
    obb = res.obb.data.cpu().numpy()
    keep = obb[:, 5] >= conf_th
    obb = obb[keep]
    kp_obj = None
    if res.keypoints is not None and keep.any():
        kpt = res.keypoints.data[keep].clone()
        kpt[(kpt[:, :, 0] == 0) & (kpt[:, :, 1] == 0)] = 0
        kp_obj = SimpleNamespace(data=kpt)
    dets = normalize_rotated_boxes(obb).astype(np.float32)
    return dets, kp_obj


# --- [主函数 MAIN] ---
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default=TEST_VIDEO)
    ap.add_argument("--weights", default=TEST_MODEL)
    ap.add_argument("--save_dir", default="video_results")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--v_flow_mode", type=str, default="schedule", choices=["fixed", "schedule"])
    ap.add_argument("--v_flow_value", type=float, default=0.0)
    ap.add_argument("--use_flow", action="store_true", default=isUseFlow)
    args = ap.parse_args()

    model = YOLO(args.weights).to(args.device)
    tracker = MyByteTracker()
    video_path = Path(args.video)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened(): return

    w, h, fps, total_frames = (int(cap.get(p)) for p in
                               [cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FPS,
                                cv2.CAP_PROP_FRAME_COUNT])
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    out_path = save_dir / f"{video_path.stem}_tracked.mp4"
    video_writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))

    track_colors = {}
    fish_curvatures, fish_positions, fish_keypoints = {}, {}, {}

    start_time = time.time()
    for frame_count in range(1, total_frames + 1):
        ret, frame = cap.read()
        if not ret: break

        results = model(frame, conf=0.35, iou=0.60, max_det=100, verbose=False)[0]
        dets, kp_obj = yolo_to_dets_and_kp(results)
        live_tracks = tracker.update(dets, kp_obj)

        display_frame = frame.copy()
        for track in live_tracks:
            if track.track_id is None:
                continue
            tid = int(track.track_id)
            if tid not in track_colors:
                track_colors[tid] = tuple(np.random.randint(50, 255, 3).tolist())

            cx, cy, w_box, h_box, angle = *track.cxywh, track.angle
            obb_data = [cx, cy, w_box, h_box, angle]

            # --- 初始化存储 ---
            if tid not in fish_keypoints:
                fish_keypoints[tid] = []
            if tid not in fish_curvatures:
                fish_curvatures[tid] = []
            if tid not in fish_positions:
                fish_positions[tid] = []

            # 更新位置
            fish_positions[tid].append((cx, cy))

            # 计算曲率
            current_curv = 0.0
            if hasattr(track, 'keypoints') and track.keypoints is not None:
                fish_keypoints[tid].append(track.keypoints.data.cpu().numpy()[0])
                current_curv, _ = calculate_curvature(track.keypoints, ratio=0.0384, return_curve=True)
                fish_curvatures[tid].append(current_curv)
            else:
                fish_keypoints[tid].append(None)
                fish_curvatures[tid].append(0.0)

            # 计算瞬时速度 (基于中心点相邻两帧位移差)
            current_speed = 0.0
            if len(fish_positions[tid]) >= 2:
                (x0, y0), (x1, y1) = fish_positions[tid][-2], fish_positions[tid][-1]
                dist = np.sqrt((x1 - x0) ** 2 + (y1 - y0) ** 2)
                current_speed = dist * 0.0384 * fps  # ratio=0.0384 pixels→cm

            # --- 绘制 OBB、Skeleton ---
            draw_rotated_box(display_frame, obb_data, track_colors[tid], tid, track.score)
            if hasattr(track, 'keypoints') and track.keypoints is not None:
                draw_skeleton(display_frame, track.keypoints)

            # --- 在视频帧下方叠加 Speed & Curvature ---
            info_text = f"v={current_speed:.1f} cm/s | curv={current_curv:.3f}"
            (tw, th), _ = cv2.getTextSize(info_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
            tx, ty = int(cx - tw / 2), int(cy + h_box / 2 + th + 10)  # 放在矩形框底部外一点

            # 黑底矩形背景
            cv2.rectangle(display_frame,
                          (tx - 2, ty - th - 2),
                          (tx + tw + 2, ty + 2),
                          (0, 0, 0), -1)

            # 白色文字，或用对应轨迹颜色
            cv2.putText(display_frame, info_text, (tx, ty),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, track_colors[tid], 1)





        cv2.imshow("Tracker", display_frame)
        video_writer.write(display_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'): break

    cap.release();
    video_writer.release();
    cv2.destroyAllWindows()
    elapsed = time.time() - start_time
    avg_fps = frame_count / elapsed if elapsed > 0 else 0
    print(
        f"\n==== 性能统计 ====\n视频 {video_path.name}: {frame_count} 帧, 总耗时 {elapsed:.2f}s, 平均 FPS={avg_fps:.2f}")

    # ⚡️ ==================================================================
    # ⚡️               这是最终的、正确的保存逻辑
    # ⚡️ ==================================================================
    print("\n==== 摘要指标统计 ====")
    results_dict = {}
    summary_results, timeseries_results, tbf_results = [], [], []

    for tid in fish_positions.keys():
        v_flow = get_flow_speed(len(fish_positions[tid]), fps, mode=args.v_flow_mode,
                                v_flow_value=args.v_flow_value) if args.use_flow else 0.0

        metrics = summarize_metrics(
            positions=fish_positions[tid],
            curvatures=fish_curvatures.get(tid, []),
            keypoints_series=fish_keypoints.get(tid, []),
            fps=fps, ratio=0.0384, v_flow=v_flow
        )
        results_dict[tid] = metrics

        summary_results.append({
            "fish_id": tid,
            "avg_speed": metrics["avg_speed"], "SAI": metrics["SAI"],
            "TBF": metrics["TBF"], "TBT": metrics["TBT"],
            "TBA": metrics["TBA"], "Strouhal": metrics["Strouhal"]
        })

        speed_series = metrics["inst_speeds"]
        curv_series = fish_curvatures.get(tid, [])
        for f in range(len(speed_series)):
            timeseries_results.append({
                "fish_id": tid, "frame_id": f,
                "speed": speed_series[f],
                "curvature": curv_series[f] if f < len(curv_series) else None
            })

        tbf_series = metrics.get("TBF_per_sec", [])
        for sec, tbf in enumerate(tbf_series):
            tbf_results.append({"fish_id": tid, "second": sec, "TBF_sec": tbf})

    # 在所有循环结束后，统一保存
    save_summary = save_dir / f"{video_path.stem}_summary.csv"
    save_timeseries = save_dir / f"{video_path.stem}_timeseries.csv"
    save_tbf = save_dir / f"{video_path.stem}_tbf_seconds.csv"

    pd.DataFrame(summary_results).to_csv(save_summary, index=False)
    pd.DataFrame(timeseries_results).to_csv(save_timeseries, index=False)
    pd.DataFrame(tbf_results).to_csv(save_tbf, index=False)

    print(f"\n✅ 已保存: {save_summary}\n✅ 已保存: {save_timeseries}\n✅ 已保存: {save_tbf}")


if __name__ == "__main__":
    main()