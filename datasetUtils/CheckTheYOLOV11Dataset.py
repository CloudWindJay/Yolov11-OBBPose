import os
import cv2
import numpy as np

# --- CONFIGURATION ---
GROUP_COLORS = [
    (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255),
    (0, 255, 255), (255, 255, 255), (128, 0, 128), (0, 128, 255),
    (0, 100, 0), (128, 128, 0), (0, 0, 128)
]

IGNORE_COLOR = (0, 0, 0)      # 黑色，用于 cls = -1
DRAW_KPTS_FOR_IGNORE = False   # True 则照样画关键点
def parse_and_draw_yolo_line(image, yolo_line, color, is_ignore=False):
    """
    解析一行 YOLO-OBB+Pose 并绘制。
    is_ignore=True 表示 cls=-1（忽略框）。
    """
    try:
        parts = yolo_line.strip().split()
        if len(parts) < 9:
            return  # 非法行

        img_h, img_w = image.shape[:2]

        # ---------- 1. 反归一化 OBB ----------
        obb_norm = [float(p) for p in parts[1:9]]
        obb_abs  = np.array(
            [(obb_norm[i] * img_w, obb_norm[i + 1] * img_h)
             for i in range(0, 8, 2)],
            dtype=np.int32)

        # 画 OBB
        cv2.polylines(image, [obb_abs], True, color, 3)

        # 如是 ignore，在左上角标 IGN
        if is_ignore:
            lx, ly = obb_abs[0]
            cv2.putText(image, 'IGN', (int(lx), int(ly) - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        # ---------- 2. 关键点 ----------
        draw_kpts = (not is_ignore) or DRAW_KPTS_FOR_IGNORE
        if draw_kpts and len(parts) > 9:
            kpts_norm = [float(p) for p in parts[9:]]
            for i in range(0, len(kpts_norm), 3):
                vis = int(kpts_norm[i + 2])
                if vis == 2:                        # 只绘可见点
                    kx, ky = kpts_norm[i], kpts_norm[i + 1]
                    px, py = int(kx * img_w), int(ky * img_h)
                    cv2.circle(image, (px, py), 10, color, -1)

    except (ValueError, IndexError) as e:
        print(f"[Warn] bad line: '{yolo_line.strip()}' -> {e}")


def visualize_yolo_labels(images_dir, labels_dir):
    """
    Interactively visualizes all matching image/label pairs in the given folders.
    """
    print("Scanning for matching image and label files...")

    # --- NEW, ROBUST FILE FINDING LOGIC ---
    label_files = {os.path.splitext(f)[0] for f in os.listdir(labels_dir) if f.endswith('.txt')}
    image_files = {os.path.splitext(f)[0] for f in os.listdir(images_dir) if
                   f.lower().endswith(('.png', '.jpg', '.jpeg'))}

    # Find the intersection of base names
    matching_basenames = sorted(list(label_files.intersection(image_files)))

    if not matching_basenames:
        print(f"Error: No matching .txt label files and .png/.jpg image files found.")
        print(f"Checked in '{labels_dir}' and '{images_dir}'")
        return

    print(f"Found {len(matching_basenames)} matching pairs to visualize.")
    # --- END OF NEW LOGIC ---

    current_index = 0

    print("\n--- YOLO Label Visualizer ---")
    print("Press 'n' for NEXT image")
    print("Press 'p' for PREVIOUS image")
    print("Press 'q' to QUIT")
    print("-----------------------------")

    while True:
        base_name = matching_basenames[current_index]

        # Construct full paths
        label_path = os.path.join(labels_dir, base_name + '.txt')

        # Find the correct image extension
        image_path = None
        for ext in ['.png', '.jpg', '.jpeg']:
            potential_path = os.path.join(images_dir, base_name + ext)
            if os.path.exists(potential_path):
                image_path = potential_path
                break

        if image_path is None:
            print(f"Error: Could not find image for label '{base_name}.txt'. This should not happen.")
            current_index = (current_index + 1) % len(matching_basenames)
            continue

        image = cv2.imread(image_path)
        if image is None:
            print(f"Warning: Could not read image {image_path}. Skipping.")
            current_index = (current_index + 1) % len(matching_basenames)
            continue

        display_image = image.copy()
        image_name = os.path.basename(image_path)
        print(f"\nDisplaying [{current_index + 1}/{len(matching_basenames)}]: {image_name}")
        window_title = f"Viewing YOLO Label: {image_name}"

        with open(label_path, 'r') as f:
            lines = f.readlines()

        normal_idx = 0
        for line in lines:
            if not line.strip():
                continue
            cls_val = int(float(line.split()[0]))

            if cls_val < 0:  # ── ignore 框 ──
                parse_and_draw_yolo_line(
                    display_image, line,
                    IGNORE_COLOR,
                    is_ignore=not DRAW_KPTS_FOR_IGNORE  # False→画kpt，True→不画
                )
            else:  # ── 正常框 ──
                color = GROUP_COLORS[normal_idx % len(GROUP_COLORS)]
                parse_and_draw_yolo_line(
                    display_image, line,
                    color,
                    is_ignore=False
                )
                normal_idx += 1

        # --- RESIZING LOGIC FOR DISPLAY ---
        MAX_WIDTH = 1600
        MAX_HEIGHT = 900
        orig_h, orig_w = display_image.shape[:2]
        ratio = min(MAX_WIDTH / orig_w, MAX_HEIGHT / orig_h) if orig_w > 0 and orig_h > 0 else 1

        if ratio < 1:
            new_w, new_h = int(orig_w * ratio), int(orig_h * ratio)
            resized_display_image = cv2.resize(display_image, (new_w, new_h), interpolation=cv2.INTER_AREA)
        else:
            resized_display_image = display_image

        cv2.imshow(window_title, resized_display_image)
        # --- END OF RESIZING LOGIC ---

        key = cv2.waitKey(0) & 0xFF
        cv2.destroyWindow(window_title)

        if key == ord('n'):
            current_index = (current_index + 1) % len(matching_basenames)
        elif key == ord('p'):
            current_index = (current_index - 1 + len(matching_basenames)) % len(matching_basenames)
        elif key == ord('q'):
            break

    cv2.destroyAllWindows()


if __name__ == '__main__':
    # --- CONFIGURE THIS SECTION ---

    # 1. Directory containing your .txt label files
    LABELS_DIR = r'E:\LittlePaperProject\Fishes\obbpose_filtered\zhuanli\trainDataset_2\labels\train'

    # 2. Directory containing your corresponding .png image files
    IMAGES_DIR = r'E:\LittlePaperProject\Fishes\obbpose_filtered\zhuanli\trainDataset_2\images\train'

    # NO MORE FILE RANGE NEEDED!

    # --- DO NOT CHANGE BELOW THIS LINE ---

    visualize_yolo_labels(IMAGES_DIR, LABELS_DIR)