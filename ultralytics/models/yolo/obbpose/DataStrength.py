import cv2
import numpy as np
import random
import torch
from ultralytics.data.augment import BaseTransform


class AquacultureAugmentation(BaseTransform):
    """水产养殖专用数据增强 - 支持 PyTorch Tensor"""

    def __init__(self,
                 water_turbidity_prob=0.3,
                 bubble_prob=0.2,
                 lighting_prob=0.4,
                 occlusion_prob=0.3,
                 motion_blur_prob=0.2):
        self.water_turbidity_prob = water_turbidity_prob
        self.bubble_prob = bubble_prob
        self.lighting_prob = lighting_prob
        self.occlusion_prob = occlusion_prob
        self.motion_blur_prob = motion_blur_prob

    def tensor_to_numpy(self, tensor_img):
        """将 PyTorch Tensor 转换为 NumPy 数组"""
        if isinstance(tensor_img, torch.Tensor):
            # 从 (C, H, W) 转换为 (H, W, C)
            numpy_img = tensor_img.permute(1, 2, 0).cpu().numpy()
            return numpy_img.astype(np.uint8)
        return tensor_img

    def numpy_to_tensor(self, numpy_img, original_tensor):
        """将 NumPy 数组转换回 PyTorch Tensor"""
        if isinstance(original_tensor, torch.Tensor):
            # 从 (H, W, C) 转换为 (C, H, W)
            tensor_img = torch.from_numpy(numpy_img).permute(2, 0, 1)
            # 保持原始的设备和数据类型
            tensor_img = tensor_img.to(original_tensor.device, dtype=original_tensor.dtype)
            return tensor_img
        return numpy_img

    def apply_water_turbidity(self, image):
        """模拟水体浑浊"""
        if random.random() < self.water_turbidity_prob:
            h, w, c = image.shape

            # 创建蓝绿色覆盖层
            overlay = np.zeros_like(image, dtype=np.uint8)
            overlay[:, :, 0] = 120  # B
            overlay[:, :, 1] = 180  # G
            overlay[:, :, 2] = 100  # R

            alpha = random.uniform(0.1, 0.3)
            image = cv2.addWeighted(image, 1 - alpha, overlay, alpha, 0)

            # 添加噪声
            noise = np.random.normal(0, 15, image.shape).astype(np.uint8)
            image = cv2.add(image, noise)
        return image

    def add_bubbles(self, image):
        """添加气泡遮挡"""
        if random.random() < self.bubble_prob:
            h, w = image.shape[:2]
            num_bubbles = random.randint(3, 8)

            for _ in range(num_bubbles):
                center = (random.randint(0, w - 1), random.randint(0, h - 1))
                radius = random.randint(10, 30)

                overlay = image.copy()
                cv2.circle(overlay, center, radius, (255, 255, 255), -1)
                alpha = random.uniform(0.3, 0.7)
                image = cv2.addWeighted(image, 1 - alpha, overlay, alpha, 0)
        return image

    def simulate_lighting_changes(self, image):
        """模拟光照变化"""
        if random.random() < self.lighting_prob:
            lighting_type = random.choice(['dim', 'bright'])

            if lighting_type == 'dim':
                image = cv2.convertScaleAbs(image, alpha=0.6, beta=-20)
            elif lighting_type == 'bright':
                image = cv2.convertScaleAbs(image, alpha=1.3, beta=20)
        return image

    def apply_motion_blur(self, image):
        """添加运动模糊"""
        if random.random() < self.motion_blur_prob:
            angle = random.uniform(0, 360)
            length = random.randint(5, 15)

            kernel = np.zeros((length, length))
            kernel[length // 2, :] = 1
            kernel = kernel / length

            M = cv2.getRotationMatrix2D((length // 2, length // 2), angle, 1)
            kernel = cv2.warpAffine(kernel, M, (length, length))

            image = cv2.filter2D(image, -1, kernel)
        return image

    def __call__(self, labels):
        """应用所有增强 - 处理 PyTorch Tensor"""
        try:
            original_img = labels['img']

            # 🔥 检查图像类型并转换
            if isinstance(original_img, torch.Tensor):
                # 转换为 NumPy 数组进行处理
                image = self.tensor_to_numpy(original_img)
                is_tensor = True
            else:
                image = original_img
                is_tensor = False

            # 🔥 移除大量调试信息，只保留关键信息
            if random.random() < 0.01:  # 只有1%的概率打印
                print(f"🔥 应用数据增强，图像形状: {image.shape}")

            # 应用增强
            if random.random() < self.water_turbidity_prob:
                image = self.apply_water_turbidity(image)

            if random.random() < self.bubble_prob:
                image = self.add_bubbles(image)

            if random.random() < self.lighting_prob:
                image = self.simulate_lighting_changes(image)

            if random.random() < self.motion_blur_prob:
                image = self.apply_motion_blur(image)

            # 确保图像值在有效范围内
            image = np.clip(image, 0, 255).astype(np.uint8)

            # 🔥 转换回原始格式
            if is_tensor:
                labels['img'] = self.numpy_to_tensor(image, original_img)
            else:
                labels['img'] = image

        except Exception as e:
            print(f"❌ 数据增强出错: {e}")
            # 出错时保持原始图像不变

        return labels