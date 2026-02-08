import os
import cv2
import glob
import math
import xml.etree.ElementTree as ET

# 🎨 Exactly 12 distinct colors (BGR format for OpenCV)
COLORS = [
    (0, 0, 255),     # Red
    (0, 128, 0),     # Dark Green
    (255, 0, 0),     # Blue
    (0, 255, 255),   # Yellow
    (255, 0, 255),   # Magenta
    (255, 255, 0),   # Cyan
    (128, 0, 255),   # Purple
    (0, 165, 255),   # Orange
    (128, 128, 0),   # Olive
    (128, 0, 0),     # Maroon
    (0, 128, 128),   # Teal
    (128, 128, 128), # Gray
]

def parse_annotation(xml_path):
    """Parse the VOC-style rotated bbox .xml file and return list of objects."""
    objects = []
    tree = ET.parse(xml_path)
    root = tree.getroot()
    for i, obj in enumerate(root.findall("object")):
        diff = obj.find("difficult").text.strip()
        cx = float(obj.find("robndbox/cx").text)
        cy = float(obj.find("robndbox/cy").text)
        w  = float(obj.find("robndbox/w").text)
        h  = float(obj.find("robndbox/h").text)
        angle = float(obj.find("robndbox/angle").text)
        objects.append({
            "index": i + 1,
            "cx": cx,
            "cy": cy,
            "w": w,
            "h": h,
            "angle": angle,
            "difficult": diff == "1"
        })
    return objects

def draw_robndbox(img, obj):
    """Draw oriented bbox with label number."""
    cx, cy, w, h, angle = obj["cx"], obj["cy"], obj["w"], obj["h"], obj["angle"]

    # Convert radians → degrees for OpenCV
    rect = ((cx, cy), (w, h), angle * 180 / math.pi)
    box = cv2.boxPoints(rect).astype(int)

    # Color: difficult → always black, otherwise pick from COLORS
    if obj["difficult"]:
        color = (0, 0, 0)
    else:
        color = COLORS[(obj["index"] - 1) % len(COLORS)]

    # Draw rotated rectangle
    cv2.drawContours(img, [box], 0, color, 2)
    # Label number at the bbox center
    cv2.putText(img, str(obj["index"]), (int(cx), int(cy)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

def viewer(data_dir):
    """Dataset viewer with N/P navigation."""
    images = sorted(glob.glob(os.path.join(data_dir, "*.png")))
    idx = 0

    while 0 <= idx < len(images):
        img_path = images[idx]
        xml_path = os.path.splitext(img_path)[0] + ".xml"
        img = cv2.imread(img_path)

        if img is None:
            print(f"⚠️ Cannot read {img_path}")
            idx += 1
            continue

        if not os.path.exists(xml_path):
            print(f"⚠️ Missing XML for {img_path}")
        else:
            objects = parse_annotation(xml_path)
            for obj in objects:
                draw_robndbox(img, obj)

        # 🧾 Display the image name on top-left
        image_name = os.path.basename(img_path)
        # black shadow for readability
        cv2.putText(img, image_name, (12, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 4, cv2.LINE_AA)
        # white foreground text
        cv2.putText(img, image_name, (12, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)

        # Show window
        cv2.imshow("OBB Viewer", img)
        key = cv2.waitKey(0) & 0xFF

        if key in [ord('n'), ord('N')]:  # Next
            idx += 1
        elif key in [ord('p'), ord('P')]:  # Previous
            idx = max(0, idx - 1)
        elif key in [ord('q'), ord('Q')]:  # Quit
            break

    cv2.destroyAllWindows()

if __name__ == "__main__":
    # 👉 Change to your dataset folder path
    data_path = r"E:\newfishesVideo\extracted_images\6fishesScene"
    viewer(data_path)