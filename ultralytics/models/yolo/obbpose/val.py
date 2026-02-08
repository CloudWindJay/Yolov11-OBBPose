# Ultralytics YOLO 🚀, AGPL-3.0 license

from pathlib import Path

import numpy as np
import torch
from ultralytics.models.yolo.obb import OBBValidator

from ultralytics.models.yolo.detect import DetectionValidator
from ultralytics.utils import LOGGER, ops
from ultralytics.utils.checks import check_requirements
from ultralytics.utils.metrics import OKS_SIGMA, PoseMetrics, box_iou, kpt_iou, batch_probiou
from ultralytics.utils.plotting import output_to_target, plot_images, output_to_rotated_target, output_to_obbpose_target


class OBBPoseValidator(OBBValidator):
    """
    A class extending the DetectionValidator class for validation based on a pose model.

    Example:
        ```python
        from ultralytics.models.yolo.pose import PoseValidator

        args = dict(model="yolov8n-pose.pt", data="coco8-pose.yaml")
        validator = PoseValidator(args=args)
        validator()
        ```
    """

    def __init__(self, dataloader=None, save_dir=None, pbar=None, args=None, _callbacks=None):
        """Initialize a 'PoseValidator' object with custom parameters and assigned attributes."""
        super().__init__(dataloader, save_dir, pbar, args, _callbacks)
        self.sigma = None
        self.kpt_shape = None
        self.args.task = "pose"
        self.metrics = PoseMetrics(save_dir=self.save_dir, on_plot=self.on_plot)
        if isinstance(self.args.device, str) and self.args.device.lower() == "mps":
            LOGGER.warning(
                "WARNING ⚠️ Apple MPS known Pose bug. Recommend 'device=cpu' for Pose models. "
                "See https://github.com/ultralytics/ultralytics/issues/4031."
            )

    def preprocess(self, batch):
        """Preprocesses the batch by converting the 'keypoints' data into a float and moving it to the device."""
        batch = super().preprocess(batch)
        batch["keypoints"] = batch["keypoints"].to(self.device).float()
        return batch

    def get_desc(self):
        """Returns description of evaluation metrics in string format."""
        return ("%22s" + "%11s" * 10) % (
            "Class",
            "Images",
            "Instances",
            "Box(P",
            "R",
            "mAP50",
            "mAP50-95)",
            "Pose(P",
            "R",
            "mAP50",
            "mAP50-95)",
        )

    def postprocess(self, preds):
        """Apply non-maximum suppression and return detections with high confidence scores."""

        return ops.non_max_suppression(
            preds,
            self.args.conf,
            self.args.iou,
            labels=self.lb,
            nc=self.nc,
            multi_label=True,
            agnostic=self.args.single_cls or self.args.agnostic_nms,
            max_det=self.args.max_det,
            rotated=True,
            obbPose=True,
        )


    def init_metrics(self, model):
        """Initiate pose estimation metrics for YOLO model."""
        super().init_metrics(model)
        self.kpt_shape = self.data["kpt_shape"]
        is_pose = self.kpt_shape == [17, 3]
        nkpt = self.kpt_shape[0]
        self.sigma = OKS_SIGMA if is_pose else np.ones(nkpt) / nkpt
        self.stats = dict(tp_p=[], tp=[], conf=[], pred_cls=[], target_cls=[], target_img=[])

    def _prepare_batch(self, si, batch):
        """Prepares a batch for processing by converting keypoints to float and moving to device."""
        pbatch = super()._prepare_batch(si, batch)
        kpts = batch["keypoints"][batch["batch_idx"] == si]
        h, w = pbatch["imgsz"]
        kpts = kpts.clone()
        kpts[..., 0] *= w
        kpts[..., 1] *= h
        kpts = ops.scale_coords(pbatch["imgsz"], kpts, pbatch["ori_shape"], ratio_pad=pbatch["ratio_pad"])
        pbatch["kpts"] = kpts
        return pbatch

    def _prepare_pred(self, pred, pbatch):
        """Prepares and scales keypoints in a batch for pose processing."""
        predn = super()._prepare_pred(pred, pbatch)
        nk = pbatch["kpts"].shape[1]
        pred_kpts = predn[:, 7:].view(len(predn), nk, -1)  # 从索引7开始而不是6
        ops.scale_coords(pbatch["imgsz"], pred_kpts, pbatch["ori_shape"], ratio_pad=pbatch["ratio_pad"])
        return predn, pred_kpts

    def update_metrics(self, preds, batch):
        """Metrics."""
        for si, pred in enumerate(preds):
            self.seen += 1
            npr = len(pred)
            stat = dict(
                conf=torch.zeros(0, device=self.device),
                pred_cls=torch.zeros(0, device=self.device),
                tp=torch.zeros(npr, self.niou, dtype=torch.bool, device=self.device),
                tp_p=torch.zeros(npr, self.niou, dtype=torch.bool, device=self.device),
            )

            # 取 GT
            pbatch = self._prepare_batch(si, batch)
            cls, bbox = pbatch.pop("cls"), pbatch.pop("bbox")
            cls = cls.view(-1).to(self.device)  # 展平成一维

            # 1) 源头过滤 cls < 0
            valid = cls >= 0
            cls = cls[valid]
            bbox = bbox[valid]
            if "kpts" in pbatch and pbatch["kpts"] is not None:
                pbatch["kpts"] = pbatch["kpts"][valid]

            nl = len(cls)
            stat["target_cls"] = cls
            stat["target_img"] = cls.unique()

            # 若无预测
            if npr == 0:
                if nl:
                    for k in self.stats.keys():
                        self.stats[k].append(stat[k])
                    if self.args.plots:
                        self.confusion_matrix.process_batch(detections=None, gt_bboxes=bbox, gt_cls=cls)
                continue

            # 预测
            if self.args.single_cls:
                pred[:, 5] = 0
            predn, pred_kpts = self._prepare_pred(pred, pbatch)  # 归一化/尺度对齐后的预测
            stat["conf"] = predn[:, 4]
            stat["pred_cls"] = predn[:, 5]

            # 评估匹配
            if nl:
                stat["tp"] = self._process_batch(predn, bbox, cls)
                stat["tp_p"] = self._process_batch(predn, bbox, cls, pred_kpts, pbatch.get("kpts", None))
            if self.args.plots:
                self.confusion_matrix.process_batch(predn, bbox, cls)

            # 保存统计
            for k in self.stats.keys():
                self.stats[k].append(stat[k])

            # 导出
            if self.args.save_json:
                self.pred_to_json(predn, batch["im_file"][si])
            if self.args.save_txt:
                self.save_one_txt(
                    predn,
                    pred_kpts,
                    self.args.save_conf,
                    pbatch["ori_shape"],
                    self.save_dir / "labels" / f'{Path(batch["im_file"][si]).stem}.txt',
                )

    def _process_batch(self, detections, gt_bboxes, gt_cls, pred_kpts=None, gt_kpts=None):
        """
        detections: (npr, 7?) 其中 [:,5] 是预测类别，[:,:4] + [:,6:7] 组成 OBB (cx,cy,w,h,angle)
        gt_bboxes: (ngt, 5)  OBB (cx,cy,w,h,angle)
        gt_cls:    (ngt,) or (ngt,1)  可能包含 -1
        gt_kpts:   (ngt, nkpt, ndim)  可选
        """

        # 1) 过滤掉 cls < 0 的 GT
        gt_cls = gt_cls.view(-1).to(detections.device)
        valid = gt_cls >= 0
        gt_cls = gt_cls[valid]
        gt_bboxes = gt_bboxes[valid]
        if (gt_kpts is not None) and (gt_kpts.numel() > 0):
            gt_kpts = gt_kpts[valid]

        # 2) 若没有有效 GT，返回全 False 的匹配矩阵
        npr = detections.shape[0]
        niou = self.niou if hasattr(self, "niou") else (self.iouv.numel() if hasattr(self, "iouv") else 1)
        if gt_cls.numel() == 0:
            return torch.zeros((npr, niou), dtype=torch.bool, device=detections.device)

        # 3) 正常匹配
        if (pred_kpts is not None) and (gt_kpts is not None):
            iou = self.obb_kpt_iou(gt_kpts, pred_kpts, gt_bboxes, sigma=self.sigma)  # 形状 (npr, ngt)
            return self.match_predictions(detections[:, 5], gt_cls, iou)
        else:
            # 预测 OBB = (cx,cy,w,h,angle)
            pred_obb = torch.cat([detections[:, :4], detections[:, 6:7]], dim=-1)
            iou = batch_probiou(gt_bboxes, pred_obb)  # 形状 (npr, ngt)
            return self.match_predictions(detections[:, 5], gt_cls, iou)

    def obb_kpt_iou(self, kpt1, kpt2, obb_boxes, sigma, eps=1e-7):
        """
        kpt1: [N, K, 3] GT关键点
        kpt2: [M, K, 3] 预测关键点
        obb_boxes: [N, 5] GT边框
        """

        # 1. 从GT边框获取参数
        area = obb_boxes[:, 2] * obb_boxes[:, 3]  # [N]
        cx, cy = obb_boxes[:, 0], obb_boxes[:, 1]  # [N], [N]
        angle = obb_boxes[:, 4]  # [N]
        cos_a, sin_a = torch.cos(-angle), torch.sin(-angle)  # [N], [N]

        # 2. 处理GT关键点（简单，1对1）
        kpt1_centered = kpt1[..., :2] - torch.stack([cx, cy], dim=1)[:, None, :]  # [N, K, 2]
        kpt1_rot_x = kpt1_centered[..., 0] * cos_a[:, None] - kpt1_centered[..., 1] * sin_a[:, None]  # [N, K]
        kpt1_rot_y = kpt1_centered[..., 0] * sin_a[:, None] + kpt1_centered[..., 1] * cos_a[:, None]  # [N, K]

        # 3. 处理预测关键点（复杂，需要广播）
        # 每个预测都要和每个GT的坐标系比较
        centers = torch.stack([cx, cy], dim=1)  # [N, 2]

        # 广播：每个预测关键点都相对于每个GT中心
        kpt2_expanded = kpt2[..., :2][:, None, :, :]  # [M, 1, K, 2]
        centers_expanded = centers[None, :, None, :]  # [1, N, 1, 2]
        kpt2_centered = kpt2_expanded - centers_expanded  # [M, N, K, 2]

        # 广播旋转：每个预测都用每个GT的角度旋转
        cos_a_exp = cos_a[None, :, None]  # [1, N, 1]
        sin_a_exp = sin_a[None, :, None]  # [1, N, 1]

        kpt2_rot_x = kpt2_centered[..., 0] * cos_a_exp - kpt2_centered[..., 1] * sin_a_exp  # [M, N, K]
        kpt2_rot_y = kpt2_centered[..., 0] * sin_a_exp + kpt2_centered[..., 1] * cos_a_exp  # [M, N, K]

        # 4. 计算距离（模仿原版的广播方式）
        d = (kpt1_rot_x[:, None, :] - kpt2_rot_x.transpose(0, 1)).pow(2) + \
            (kpt1_rot_y[:, None, :] - kpt2_rot_y.transpose(0, 1)).pow(2)  # [N, M, K]

        # 5. 后续处理和原版完全一样
        sigma = torch.tensor(sigma, device=kpt1.device, dtype=kpt1.dtype)
        kpt_mask = kpt1[..., 2] != 0  # [N, K]
        e = d / ((2 * sigma).pow(2) * (area[:, None, None] + eps) * 2)

        return ((-e).exp() * kpt_mask[:, None]).sum(-1) / (kpt_mask.sum(-1)[:, None] + eps)

    def plot_val_samples(self, batch, ni):
        """Plots and saves validation set samples with predicted bounding boxes and keypoints."""
        plot_images(
            batch["img"],
            batch["batch_idx"],
            batch["cls"].squeeze(-1),
            batch["bboxes"],
            kpts=batch["keypoints"],
            paths=batch["im_file"],
            fname=self.save_dir / f"val_batch{ni}_labels.jpg",
            names=self.names,
            on_plot=self.on_plot,
        )

    def plot_predictions(self, batch, preds, ni):
        """Plots predictions for YOLO model."""
        pred_kpts = torch.cat([p[:, 7:].view(-1, *self.kpt_shape) for p in preds], 0)
        plot_images(
            batch["img"],
            *output_to_obbpose_target(preds, max_det=self.args.max_det),
            kpts=pred_kpts,
            paths=batch["im_file"],
            fname=self.save_dir / f"val_batch{ni}_pred.jpg",
            names=self.names,
            on_plot=self.on_plot,
        )  # pred

    def save_one_txt(self, predn, pred_kpts, save_conf, shape, file):
        """Save YOLO detections to a txt file in normalized coordinates in a specific format."""
        from ultralytics.engine.results import Results

        Results(
            np.zeros((shape[0], shape[1]), dtype=np.uint8),
            path=None,
            names=self.names,
            boxes=predn[:, :6],
            keypoints=pred_kpts,
        ).save_txt(file, save_conf=save_conf)

    def pred_to_json(self, predn, filename):
        """Converts YOLO OBBpose predictions to COCO JSON format."""
        stem = Path(filename).stem
        image_id = int(stem) if stem.isnumeric() else stem

        # 从predn中提取角度信息(最后一个值)
        rbox = predn[:, :5]  # 前5个值已经是xywha格式
        poly = ops.xywhr2xyxyxyxy(rbox).view(-1, 8)

        for i, (r, p) in enumerate(zip(rbox.tolist(), poly.tolist())):
            self.jdict.append(
                {
                    "image_id": image_id,
                    "category_id": self.class_map[int(predn[i, 5].item())],
                    "score": round(predn[i, 4].item(), 5),
                    "rbox": [round(x, 3) for x in r],  # xywha格式
                    "poly": [round(x, 3) for x in p],  # 四边形表示
                    "keypoints": predn[i, 6:].tolist(),  # 从索引6开始的所有关键点
                }
            )



    def eval_json(self, stats):
        """Evaluates object detection model using COCO JSON format."""
        if self.args.save_json and self.is_coco and len(self.jdict):
            anno_json = self.data["path"] / "annotations/person_keypoints_val2017.json"  # annotations
            pred_json = self.save_dir / "predictions.json"  # predictions
            LOGGER.info(f"\nEvaluating pycocotools mAP using {pred_json} and {anno_json}...")
            try:  # https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocoEvalDemo.ipynb
                check_requirements("pycocotools>=2.0.6")
                from pycocotools.coco import COCO  # noqa
                from pycocotools.cocoeval import COCOeval  # noqa

                for x in anno_json, pred_json:
                    assert x.is_file(), f"{x} file not found"
                anno = COCO(str(anno_json))  # init annotations api
                pred = anno.loadRes(str(pred_json))  # init predictions api (must pass string, not Path)
                for i, eval in enumerate([COCOeval(anno, pred, "bbox"), COCOeval(anno, pred, "keypoints")]):
                    if self.is_coco:
                        eval.params.imgIds = [int(Path(x).stem) for x in self.dataloader.dataset.im_files]  # im to eval
                    eval.evaluate()
                    eval.accumulate()
                    eval.summarize()
                    idx = i * 4 + 2
                    stats[self.metrics.keys[idx + 1]], stats[self.metrics.keys[idx]] = eval.stats[
                        :2
                    ]  # update mAP50-95 and mAP50
            except Exception as e:
                LOGGER.warning(f"pycocotools unable to run: {e}")
        return stats
