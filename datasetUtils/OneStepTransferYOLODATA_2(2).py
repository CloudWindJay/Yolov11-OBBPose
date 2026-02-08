import os
import pandas as pd
import xml.etree.ElementTree as ET
from tqdm import tqdm
import math
import numpy as np
import cv2

# --- Global Constants ---
KEYPOINT_BASE_NAMES = ['mouth', 'head', 'body1', 'body2', 'fin', 'tail']  # From your script
CLASS_MAP = {'fish': 0}  # From your script
FOLDER_PATH = r"E:\10fishesScene_2\10fishesScene_2\10fishesScene"  # Images and XMLs here
CSV_PATH = r"E:\10fishesScene_2\10fishesScene_2\10fishesScene\CollectedData_shouw.csv"  # Pose CSV
LABELS_OUTPUT_PATH = os.path.join(FOLDER_PATH, 'labels')  # Where to save YOLO labels
os.makedirs(LABELS_OUTPUT_PATH, exist_ok=True)  # Create if needed

MIN_FRAME = 157 # Start from 151
MAX_FRAME = 291  # Up to 291
DISPLAY_WIDTH = 1720
DISPLAY_HEIGHT = 900
BBOX_THICKNESS = 2
FONT_SCALE = 2.0
FONT_THICKNESS = 7
KEYPOINT_RADIUS = 7  # Radius of keypoint circles (increase for bigger size)
KEYPOINT_LINE_THICKNESS = 2  # Thickness of lines connecting keypoints (increase for bolder lines)
DEBUG_MODE = False  # Set to True for more prints (e.g., sequence matching)

# NEW: Predefined list of 12 distinct colors (BGR format) for better distinction
# You can edit this list if needed (e.g., swap colors)
DISTINCT_COLORS = [
    (255, 0, 0),    # Red
    (0, 255, 0),    # Green
    (0, 0, 255),    # Blue
    (255, 255, 0),  # Yellow
    (128, 0, 128),  # Purple
    (255, 165, 0),  # Orange
    (0, 255, 255),  # Cyan
    (255, 0, 255),  # Magenta
    (0, 128, 0),    # Dark Green
    (0, 128, 128),  # Teal
    (255, 192, 203),# Pink
    (165, 42, 42)   # Brown
]

# Multi-screen setup (Screen 2 on left)
SCREEN2_X_OFFSET = 0  # Adjust based on your resolution
SCREEN2_Y_OFFSET = 0
WINDOW_PADDING = 100

def get_rotated_box_points(cx, cy, w, h, angle_rad):
    """From your script: Calculate rotated box corners (now counter-clockwise to reverse direction)"""
    cos_a, sin_a = math.cos(angle_rad), math.sin(angle_rad)
    rot_matrix = np.array([[cos_a, -sin_a], [sin_a, cos_a]])  # Counter-clockwise (reversed from previous)
    w_half, h_half = w / 2, h / 2
    corners = np.array([[-w_half, -h_half], [w_half, -h_half], [w_half, h_half], [-w_half, h_half]])
    return (corners @ rot_matrix.T) + np.array([cx, cy])

def load_pose_data():
    """Load and return the pose CSV dataframe"""
    if not os.path.isfile(CSV_PATH):
        raise ValueError(f"CSV not found at {CSV_PATH}")
    return pd.read_csv(CSV_PATH, header=[0, 1, 2, 3], index_col=[0, 1, 2])

def process_and_display_frame(frame_num, pose_df):
    """Process one frame: Load image/XML/pose, match by sequence, display with colors"""
    all_pngs = sorted([f for f in os.listdir(FOLDER_PATH) if f.lower().endswith('.png')])

    if frame_num >= len(all_pngs):
        print("No more frames available.")
        return None, None, None, None

    image_name = all_pngs[frame_num]
    image_path = os.path.join(FOLDER_PATH, image_name)
    xml_path = os.path.splitext(image_path)[0] + '.xml'

    # Load image
    img = cv2.imread(image_path)
    if img is None:
        print(f"Warning: Image {image_path} not found.")
        return None, None, None, None

    # Get image dimensions
    img_height, img_width = img.shape[:2]

    # Parse XML for OBBs (in sequence order)
    if not os.path.exists(xml_path):
        print(f"Warning: XML {xml_path} not found.")
        return img, [], img_width, img_height  # Return plain image if no XML
    tree = ET.parse(xml_path)
    root = tree.getroot()
    xml_objects = root.findall('object')
    obbs = []
    for obj in xml_objects:  # Keep in XML order
        robndbox = obj.find('robndbox')
        if robndbox:
            cx = float(robndbox.find('cx').text)
            cy = float(robndbox.find('cy').text)
            w = float(robndbox.find('w').text)
            h = float(robndbox.find('h').text)
            angle = float(robndbox.find('angle').text)
            obbs.append({'cx': cx, 'cy': cy, 'w': w, 'h': h, 'angle': angle})

    # 用真实图片名在 CSV 里查找（忽略目录，只要文件名相同就行）
    image_name = all_pngs[frame_num]
    csv_image_name = image_name  # 直接用真实文件名
    possible_keys = [idx for idx in pose_df.index if idx[-1] == csv_image_name]

    if not possible_keys:
        print(f"Warning: No pose data for {csv_image_name} in CSV.")
        return img, [], img_width, img_height

    # 一般只会匹配一条，取第一条
    csv_row = pose_df.loc[possible_keys[0]]

    # 1️⃣ 自动识别当前CSV中存在的 fish 名称
    all_inds = list(set(csv_row.index.get_level_values('individuals')))
    fish_inds = [ind for ind in all_inds if ind.lower().startswith('fish')]
    fish_inds_sorted = sorted(fish_inds, key=lambda x: int(''.join(filter(str.isdigit, x)) or 0))

    if DEBUG_MODE:
        print(f"[DEBUG] Found individuals: {fish_inds_sorted}")
        print(f"[DEBUG] OBB count: {len(obbs)}")

    # 2️⃣ 为每只鱼提取关键点
    poses = []
    for ind in fish_inds_sorted:
        kpts = []
        for base in KEYPOINT_BASE_NAMES:
            try:
                x = csv_row.loc[pd.IndexSlice[:, ind, base, 'x']].values[0]
                y = csv_row.loc[pd.IndexSlice[:, ind, base, 'y']].values[0]
            except Exception:
                x, y = np.nan, np.nan
            if not pd.isna(x) and not pd.isna(y):
                kpts.append((float(x), float(y), 2))
            else:
                kpts.append((0.0, 0.0, 0))
        poses.append({'kpts': kpts})

    # 3️⃣ 自动匹配数量 —— 取 OBB 和 Pose 中的最小数量
    pairs_count = min(len(obbs), len(poses))
    matches = []
    for i in range(pairs_count):
        matches.append({'obb': obbs[i], 'pose': poses[i]['kpts']})

    if DEBUG_MODE:
        print(f"[DEBUG] Matched {pairs_count} pairs.")


    if len(obbs) != len(poses):
        print(f"Warning: Mismatch in counts for {image_name} (OBBs: {len(obbs)}, Poses: {len(poses)})")

    if DEBUG_MODE:
        print(f"DEBUG: Matched {len(matches)} pairs for {image_name}")

    # Use predefined distinct colors (instead of dynamic HSV)
    num_matches = len(matches)
    colors = DISTINCT_COLORS[:num_matches]  # Take first N from the list

    # Draw matches
    for idx, match in enumerate(matches):
        color = colors[idx]
        obb = match['obb']
        corners = get_rotated_box_points(obb['cx'], obb['cy'], obb['w'], obb['h'], obb['angle']).astype(np.int32)
        cv2.polylines(img, [corners], True, color, BBOX_THICKNESS)

        # Draw keypoints and lines (with larger size and thicker lines)
        prev_pt = None
        for kpt in match['pose']:
            x, y, vis = kpt
            if vis == 2:
                pt = (int(x), int(y))
                cv2.circle(img, pt, KEYPOINT_RADIUS, color, -1)  # Larger circle for keypoint
                if prev_pt:
                    cv2.line(img, prev_pt, pt, color, KEYPOINT_LINE_THICKNESS)  # Thicker line connecting keypoints
                prev_pt = pt

        # Label number
        cv2.putText(img, str(idx + 1), (int(obb['cx']), int(obb['cy'])), cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, color, FONT_THICKNESS, cv2.LINE_AA)

    return img, matches, img_width, img_height  # Return img and matches for saving

def save_yolo_label(frame_num, matches, img_width, img_height):
    """Save YOLOv11 label file (class + OBB corners norm + keypoints norm with vis)"""
    # 🔹 用真实图片名保存标签
    all_pngs = sorted([f for f in os.listdir(FOLDER_PATH) if f.lower().endswith('.png')])
    image_base = os.path.splitext(all_pngs[frame_num])[0]  # 去掉 .png 后缀
    label_path = os.path.join(LABELS_OUTPUT_PATH, f"{image_base}.txt")

    yolo_lines = []
    for match in matches:
        obb = match['obb']
        class_id = 0  # Assuming 'fish'
        corners_abs = get_rotated_box_points(obb['cx'], obb['cy'], obb['w'], obb['h'], obb['angle']).flatten()
        norm_corners = [val / (img_width if i % 2 == 0 else img_height) for i, val in enumerate(corners_abs)]
        obb_str = ' '.join(f'{c:.6f}' for c in norm_corners)

        kpt_str = []
        for kpt in match['pose']:
            x, y, vis = kpt
            norm_x = x / img_width if vis else 0.0
            norm_y = y / img_height if vis else 0.0
            kpt_str.extend([f'{norm_x:.6f}', f'{norm_y:.6f}', str(vis)])

        yolo_lines.append(f"{class_id} {obb_str} {' '.join(kpt_str)}")

    with open(label_path, 'w') as f:
        f.write('\n'.join(yolo_lines))
    print(f"Saved YOLO label to {label_path}")

if __name__ == "__main__":
    pose_df = load_pose_data()  # Load CSV once

    # 🔹1. 直接拿所有 PNG，并按名字排序
    all_pngs = sorted([f for f in os.listdir(FOLDER_PATH) if f.lower().endswith('.png')])
    total = len(all_pngs)
    if total == 0:
        print("No PNG images found in the folder.")
        exit()

    current_idx = 0  # 从第一张开始

    # --- 初始化窗口（只创建一次） ---
    window_title = "Fish Viewer"

    cv2.namedWindow(window_title, cv2.WINDOW_NORMAL)
    cv2.moveWindow(window_title,
                   SCREEN2_X_OFFSET + WINDOW_PADDING,
                   SCREEN2_Y_OFFSET + WINDOW_PADDING)
    # --------------------------------
    import re
    def natural_key(name):
        """支持数字的真正自然排序，例如 ..._1_2.png < ..._1_10.png"""
        return [int(t) if t.isdigit() else t.lower() for t in re.split(r'(\d+)', name)]


    all_pngs = sorted([f for f in os.listdir(FOLDER_PATH) if f.lower().endswith('.png')],
                      key=natural_key)

    total = len(all_pngs)
    if total == 0:
        print("No PNG images found in the folder.")
        exit()

    current_idx = 0  # 从第一张开始

    while True:
        img, matches, img_width, img_height = process_and_display_frame(current_idx, pose_df)
        if img is None:
            break

        display_img = cv2.resize(img, (DISPLAY_WIDTH, DISPLAY_HEIGHT))

        # 🔹2. 更新窗口标题为当前文件名
        window_title = f"Viewing: {all_pngs[current_idx]} ({current_idx + 1}/{total})"
        cv2.setWindowTitle("Fish Viewer", window_title)

        # 🔹3. 显示图片（不重建窗口）
        cv2.imshow("Fish Viewer", display_img)

        key = cv2.waitKey(0) & 0xFF

        # 🔹4. 键盘交互
        if key in [ord('n'), ord('N')]:  # 下一张
            current_idx = (current_idx + 1) % total
        elif key in [ord('p'), ord('P')]:  # 上一张
            current_idx = (current_idx - 1 + total) % total
        elif key in [ord('y'), ord('Y')]:  # 保存 -> 下一张
            save_yolo_label(current_idx, matches, img_width, img_height)
            current_idx = (current_idx + 1) % total
        elif key in [ord('q'), ord('Q')]:  # 退出
            print("Quitting.")
            break
        # 其他按键 -> 保持当前帧

    cv2.destroyAllWindows()