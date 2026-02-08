# Ultralytics YOLO 🚀, AGPL-3.0 license
import os
from copy import copy
from multiprocessing.pool import ThreadPool

import cv2
import numpy as np

from ultralytics.data import YOLODataset
from itertools import repeat
from ultralytics.models import yolo
from ultralytics.models.yolo.obbpose.DataStrength import AquacultureAugmentation
from ultralytics.nn.tasks import PoseModel, OBBPoseModel
from ultralytics.utils import DEFAULT_CFG, LOGGER
from ultralytics.utils.plotting import plot_images, plot_results
from ultralytics.utils.torch_utils import de_parallel
from pathlib import Path
from ultralytics.utils import LOGGER, TQDM, colorstr, NUM_THREADS
from ultralytics.data.utils import IMG_FORMATS, FORMATS_HELP_MSG, exif_size, get_hash, save_dataset_cache_file
from PIL import Image, ImageOps

class OBBPoseTrainer(yolo.pose.PoseTrainer):
    """
    A trainer class for OBBPose models that combines pose estimation with oriented bounding boxes.
    """

    def __init__(self, cfg=DEFAULT_CFG, overrides=None, _callbacks=None):
        """Initialize an OBBPoseTrainer with specified configurations and overrides."""
        if overrides is None:
            overrides = {}
        overrides["task"] = "pose"  # 仍然使用pose任务
        super().__init__(cfg, overrides, _callbacks)

        if isinstance(self.args.device, str) and self.args.device.lower() == "mps":
            LOGGER.warning(
                "WARNING ⚠️ Apple MPS known Pose bug. Recommend 'device=cpu' for Pose models. "
                "See https://github.com/ultralytics/ultralytics/issues/4031."
            )

    def get_model(self, cfg=None, weights=None, verbose=True):
        """Get OBBPose model with specified configuration and weights."""
        # 使用OBBPoseModel而不是PoseModel，如果你有自定义的OBBPoseModel类
        # 否则使用PoseModel但确保它能处理OBB数据
        model = OBBPoseModel(cfg, ch=3, nc=self.data["nc"], data_kpt_shape=self.data["kpt_shape"], verbose=verbose)
        if weights:
            model.load(weights)

        return model

    def set_model_attributes(self):
        """Sets model attributes including keypoints shape and OBB parameters."""
        super().set_model_attributes()
        self.model.kpt_shape = self.data["kpt_shape"]
        # 如果你的数据集有特定的OBB参数，可以在这里设置
        # 例如：self.model.obb_format = self.data.get("obb_format", "xywhr")

    def get_validator(self):
        """Returns an instance of the OBBPoseValidator class for validation."""
        self.loss_names = "box_loss", "pose_loss", "kobj_loss", "cls_loss", "dfl_loss"
        return yolo.obbpose.OBBPoseValidator(
            self.test_loader, save_dir=self.save_dir, args=copy(self.args), _callbacks=self.callbacks
        )

    def plot_training_samples(self, batch, ni):
        """Plot training samples with class labels, oriented bounding boxes, and keypoints."""
        images = batch["img"]
        kpts = batch["keypoints"]
        cls = batch["cls"].squeeze(-1)
        bboxes = batch["bboxes"]  # 已经是xywhr格式
        paths = batch["im_file"]
        batch_idx = batch["batch_idx"]

        # 直接使用现有的plot_images函数，它已经支持xywhr格式
        plot_images(
            images,
            batch_idx,
            cls,
            bboxes,
            kpts=kpts,
            paths=paths,
            fname=self.save_dir / f"train_batch{ni}.jpg",
            on_plot=self.on_plot,
        )

    def plot_metrics(self):
        """Plots training/val metrics."""
        plot_results(file=self.csv, pose=True,  on_plot=self.on_plot)


    def build_dataset(self, img_path, mode="train", batch=None):
        """
        构建YOLO OBB-Pose数据集

        Args:
            img_path: 包含图像的文件夹路径
            mode: 'train'或'val'模式
            batch: 批次大小，用于'rect'模式
        """
        gs = max(int(de_parallel(self.model).stride.max() if self.model else 0), 32)
        return self.build_yolo_obbpose_dataset(
            self.args, img_path, batch, self.data,
            mode=mode, rect=mode == "val", stride=gs
        )

    def build_yolo_obbpose_dataset(self, cfg, img_path, batch, data, mode="train", rect=False, stride=32):
        """构建YOLO OBB-Pose数据集"""
        return OBBPoseDataset(
            img_path=img_path,
            imgsz=cfg.imgsz,
            batch_size=batch,
            augment=mode == "train",
            hyp=cfg,
            rect=cfg.rect or rect,
            cache=cfg.cache or None,
            single_cls=cfg.single_cls or False,
            stride=int(stride),
            pad=0.0 if mode == "train" else 0.5,
            prefix=colorstr(f"{mode}: "),
            data=data,
            fraction=cfg.fraction if mode == "train" else 1.0,
        )



DATASET_CACHE_VERSION = "1.0"
HELP_URL = "See https://docs.ultralytics.com/datasets/"


def verify_image_label_obbpose(args):
    """Verify one image-label pair for OBB + Pose tasks."""
    im_file, lb_file, prefix, num_cls, nkpt, ndim = args
    # Number (missing, found, empty, corrupt), message, keypoints
    nm, nf, ne, nc, msg, keypoints = 0, 0, 0, 0, "", None
    try:
        # Verify images
        im = Image.open(im_file)
        im.verify()  # PIL verify
        shape = exif_size(im)  # image size
        shape = (shape[1], shape[0])  # hw
        assert (shape[0] > 9) & (shape[1] > 9), f"image size {shape} <10 pixels"
        assert im.format.lower() in IMG_FORMATS, f"invalid image format {im.format}"
        if im.format.lower() in {"jpg", "jpeg"}:
            with open(im_file, "rb") as f:
                f.seek(-2, 2)
                if f.read() != b"\xff\xd9":  # corrupt JPEG
                    ImageOps.exif_transpose(Image.open(im_file)).save(im_file, "JPEG", subsampling=0, quality=100)
                    msg = f"{prefix}WARNING ⚠️ {im_file}: corrupt JPEG restored and saved"

        # Verify labels
        if os.path.isfile(lb_file):
            nf = 1  # label found
            with open(lb_file) as f:
                lb = [x.split() for x in f.read().strip().splitlines() if len(x)]
                lb = np.array(lb, dtype=np.float32)
            nl = len(lb)
            if nl:
                # OBB格式应该有 1(类别) + 8(4个点) + nkpt*ndim 列
                expected_cols = 9 + nkpt * ndim
                assert lb.shape[1] == expected_cols, f"标签需要 {expected_cols} 列，但发现 {lb.shape[1]} 列"

                # 类别
                cls = lb[:, 0:1]
                # OBB坐标 (8个值: x1,y1,x2,y2,x3,y3,x4,y4)
                obb_points = lb[:, 1:9]
                # 关键点
                if nkpt > 0:
                    points = lb[:, 9:].reshape(-1, nkpt, ndim)

                # 检查坐标范围
                assert obb_points.max() <= 1, f"非归一化或超出范围的坐标 {obb_points[obb_points > 1]}"
                assert lb.min() >= 0, f"负标签值 {lb[lb < 0]}"

                # 检查类别
                max_cls = lb[:, 0].max()  # 最大类别数
                assert max_cls < num_cls, f"标签类别 {int(max_cls)} 超过数据集类别数 {num_cls}"

                # 去除重复
                _, i = np.unique(lb, axis=0, return_index=True)
                if len(i) < nl:  # 重复行检查
                    lb = lb[i]  # 移除重复
                    msg = f"{prefix}WARNING ⚠️ {im_file}: {nl - len(i)} 个重复标签已移除"
            else:
                ne = 1  # 标签为空
                lb = np.zeros((0, 9 + nkpt * ndim), dtype=np.float32)
        else:
            nm = 1  # 标签缺失
            lb = np.zeros((0, 9 + nkpt * ndim), dtype=np.float32)

        # 处理关键点
        if nkpt > 0:
            keypoints = lb[:, 9:].reshape(-1, nkpt, ndim)
            if ndim == 2:
                # 添加可见性标志
                kpt_mask = np.where((keypoints[..., 0] < 0) | (keypoints[..., 1] < 0), 0.0, 1.0).astype(np.float32)
                keypoints = np.concatenate([keypoints, kpt_mask[..., None]], axis=-1)  # (nl, nkpt, 3)

        # 提取类别和OBB角点
        cls = lb[:, 0:1]
        obb = lb[:, 1:9]  # 4个点的8个值

        return im_file, cls, obb, shape, keypoints, nm, nf, ne, nc, msg
    except Exception as e:
        nc = 1
        msg = f"{prefix}WARNING ⚠️ {im_file}: 忽略损坏的图像/标签: {e}"
        return [None, None, None, None, None, nm, nf, ne, nc, msg]

def parse_image_label_obbpose(args):
    """
    宽松解析一对图像/标签（OBB+Pose）。
    不做严格验证；允许 cls=-1；缺列自动补零，超列截断。
    返回:
      im_file, cls(n,1), obb(n,8), shape(h,w), keypoints(n,nkpt,ndim), nm,nf,ne,nc,msg
    """
    im_file, lb_file, prefix, num_cls, nkpt, ndim = args
    nm, nf, ne, nc, msg = 0, 0, 0, 0, ""
    keypoints = None
    try:
        # 读图像尺寸（不做格式校验）
        im = cv2.imread(im_file)
        if im is None:
            nc = 1
            msg = f"{prefix}WARNING: cannot read image {im_file}"
            return [None, None, None, None, None, nm, nf, ne, nc, msg]
        h, w = im.shape[:2]
        shape = (h, w)

        # 读标签（不做校验）
        expected_cols = 9 + nkpt * ndim  # 1(cls)+8(obb)+kpt
        if os.path.isfile(lb_file):
            nf = 1
            rows = []
            with open(lb_file, "r", encoding="utf-8") as f:
                for ln in f:
                    ln = ln.strip()
                    if not ln:
                        continue
                    parts = ln.split()
                    if len(parts) < 9:
                        # 连 OBB 都不完整就跳过这一行
                        continue
                    vals = [float(x) for x in parts[:expected_cols]]
                    if len(vals) < expected_cols:
                        vals += [0.0] * (expected_cols - len(vals))  # 补零
                    rows.append(vals)

            if rows:
                lb = np.asarray(rows, dtype=np.float32)
            else:
                ne = 1
                lb = np.zeros((0, expected_cols), dtype=np.float32)
        else:
            nm = 1
            lb = np.zeros((0, expected_cols), dtype=np.float32)

        # 拆出字段
        if lb.shape[0] > 0:
            cls = lb[:, 0:1]           # 允许有 -1（ignore）
            obb = lb[:, 1:9]           # 8 个点
            if nkpt > 0:
                keypoints = lb[:, 9: 9 + nkpt * ndim].reshape(-1, nkpt, ndim)
        else:
            cls = np.zeros((0, 1), dtype=np.float32)
            obb = np.zeros((0, 8), dtype=np.float32)
            if nkpt > 0:
                keypoints = np.zeros((0, nkpt, ndim), dtype=np.float32)

        return im_file, cls, obb, shape, keypoints, nm, nf, ne, nc, msg

    except Exception as e:
        nc = 1
        msg = f"{prefix}WARNING: skip {im_file} due to error: {e}"
        return [None, None, None, None, None, nm, nf, ne, nc, msg]
class OBBPoseDataset(YOLODataset):
    def __init__(self, *args, data=None, **kwargs):
        """
        初始化OBBPoseDataset - 同时处理OBB(有向边界框)和Pose(关键点)任务。
        """
        super().__init__(*args,data=data,task="obbPose",**kwargs)
        self.use_obb = True

        if self.augment:  # augment=True 表示训练模式
            self._add_aquaculture_augmentation()

    def _add_aquaculture_augmentation(self):
        """添加水产养殖专用数据增强"""
        try:
            print("🔥 正在添加水产养殖专用数据增强...")

            # 创建自定义增强实例
            custom_aug = AquacultureAugmentation(
                water_turbidity_prob=0.1,  # 🔥 降低概率用于调试
                bubble_prob=0.1,
                lighting_prob=0.1,
                occlusion_prob=0.0,  # 🔥 暂时禁用遮挡
                motion_blur_prob=0.1
            )

            # 添加到transforms
            if hasattr(self, 'transforms') and self.transforms:
                print(" 添加到transforms")
                if hasattr(self.transforms, 'transforms'):
                    # 如果是Compose对象
                    print(" 如果是Compose对象")
                    self.transforms.transforms.append(custom_aug)
                    print(f"✅ 增强已添加，总transforms数: {len(self.transforms.transforms)}")
                else:
                    # 如果不是Compose对象，创建新的
                    from ultralytics.data.augment import Compose
                    print("  如果不是Compose对象，创建新的")
                    self.transforms = Compose([self.transforms, custom_aug])
                    print("✅ 创建新Compose并添加增强")
            else:
                # 如果没有transforms，创建新的
                print(" 如果没有transforms，创建新的")
                from ultralytics.data.augment import Compose
                self.transforms = Compose([custom_aug])
                print("✅ 创建全新transforms")

        except Exception as e:
            print(f"⚠️ 添加自定义增强失败: {e}")


    def cache_labels(self, path=Path("./labels.cache")):
        """
        缓存OBBPose格式的数据集标签，检查图像并读取形状。
        """
        x = {"labels": []}
        nm, nf, ne, nc, msgs = 0, 0, 0, 0, []  # 缺失、找到、空、损坏、消息的数量
        desc = f"{self.prefix}扫描 {path.parent / path.stem}..."
        total = len(self.im_files)
        nkpt, ndim = self.data.get("kpt_shape", (0, 0))
        if nkpt <= 0 or ndim not in {2, 3}:
            raise ValueError(
                "data.yaml中的'kpt_shape'缺失或不正确。应该是一个包含[关键点数量, "
                "维度数(2表示x,y或3表示x,y,可见性)]的列表，例如'kpt_shape: [17, 3]'"
            )
        with ThreadPool(NUM_THREADS) as pool:
            results = pool.imap(
                func=parse_image_label_obbpose,  # 使用我们自定义的验证函数
                iterable=zip(
                    self.im_files,
                    self.label_files,
                    repeat(self.prefix),
                    repeat(len(self.data["names"])),
                    repeat(nkpt),
                    repeat(ndim),
                ),
            )
            pbar = TQDM(results, desc=desc, total=total)
            for im_file, cls, obb, shape, keypoint, nm_f, nf_f, ne_f, nc_f, msg in pbar:
                nm += nm_f
                nf += nf_f
                ne += ne_f
                nc += nc_f
                if im_file:
                    # 将OBB转换为标准bbox格式以兼容现有代码
                    x_min = np.min(obb[:, [0, 2, 4, 6]], axis=1, keepdims=True)
                    y_min = np.min(obb[:, [1, 3, 5, 7]], axis=1, keepdims=True)
                    x_max = np.max(obb[:, [0, 2, 4, 6]], axis=1, keepdims=True)
                    y_max = np.max(obb[:, [1, 3, 5, 7]], axis=1, keepdims=True)

                    # 转换为xywh格式
                    w = x_max - x_min
                    h = y_max - y_min
                    cx = x_min + w / 2
                    cy = y_min + h / 2
                    bboxes = np.concatenate([cx, cy, w, h], axis=1)

                    segments = []
                    for i in range(len(obb)):
                        # 将[x1,y1,x2,y2,x3,y3,x4,y4]重组为形状为(4,2)的数组
                        # 每行是一个点坐标(x,y)
                        points = obb[i].reshape(4, 2)  # 这种方式更简洁
                        segments.append(points)


                    x["labels"].append(
                        {
                            "im_file": im_file,
                            "shape": shape,
                            "cls": cls,  # n, 1
                            "bboxes": bboxes,  # n, 4 (XYWH格式)
                            "obbPose": obb,  # n, 8 (4个角点)
                            "segments": segments,
                            "keypoints": keypoint,
                            "normalized": True,
                            "bbox_format": "xywh",
                        }
                    )
                if msg:
                    msgs.append(msg)
                pbar.desc = f"{desc} {nf} 图像, {nm + ne} 背景, {nc} 损坏"
            pbar.close()

        if msgs:
            LOGGER.info("\n".join(msgs))
        if nf == 0:
            LOGGER.warning(f"{self.prefix}WARNING ⚠️ 在 {path} 中没有找到标签。{HELP_URL}")
        x["hash"] = get_hash(self.label_files + self.im_files)
        x["results"] = nf, nm, ne, nc, len(self.im_files)
        x["msgs"] = msgs  # 警告
        save_dataset_cache_file(self.prefix, path, x, DATASET_CACHE_VERSION)
        return x