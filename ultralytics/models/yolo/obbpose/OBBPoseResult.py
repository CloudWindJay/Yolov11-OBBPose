import torch

from ultralytics.engine.results import Results, OBB


class OBBPoseResult(Results):
    """
    A class for storing and manipulating OBB pose detection results.

    This class extends the standard Results class to handle both oriented bounding boxes (OBB)
    and pose keypoints in a unified way.
    """

    def __init__(
            self, orig_img, path, names, boxes=None, masks=None, probs=None, keypoints=None, obb=None, rotation=None,
            speed=None
    ) -> None:
        """
        Initialize OBBPoseResult with detection results.

        Args:
            orig_img (numpy.ndarray): Original image as a numpy array.
            path (str): Path to the image file.
            names (Dict[int, str]): Dictionary mapping class IDs to class names.
            boxes (torch.Tensor | None): Standard bounding boxes in format [x, y, x, y, conf, cls].
            masks (torch.Tensor | None): Segmentation masks.
            probs (torch.Tensor | None): Classification probabilities.
            keypoints (torch.Tensor | None): Pose keypoints.
            obb (torch.Tensor | None): Oriented bounding boxes.
            rotation (torch.Tensor | None): Rotation angles for boxes when not included in obbPose.
            speed (Dict[str, float | None]): Dictionary of processing speeds.
        """
        # Call the parent class initialization to set up standard attributes
        super().__init__(orig_img, path=path, names=names, obb=obb,keypoints=keypoints)

        # Handle rotation data if provided separately (not within obbPose)
        self.rotation = rotation

        # If we have boxes and rotation but no OBB, create OBB from them
        if self.boxes is not None and self.rotation is not None and self.obb is None:
            self._create_obb_from_boxes_rotation()

    def _create_obb_from_boxes_rotation(self):
        """Create OBB data from boxes and rotation when OBB is not directly provided."""
        if isinstance(self.boxes.data, torch.Tensor) and isinstance(self.rotation, torch.Tensor):
            # Extract center points and dimensions from boxes
            x1, y1, x2, y2 = self.boxes.xyxy.chunk(4, dim=-1)
            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2
            w = x2 - x1
            h = y2 - y1

            # Create xywhr format for OBB
            xywhr = torch.cat([cx, cy, w, h, self.rotation], dim=-1)

            # Create full OBB data with confidence and class
            obb_data = torch.cat([xywhr, self.boxes.conf.unsqueeze(-1), self.boxes.cls.unsqueeze(-1)], dim=-1)

            # Initialize OBB with this data
            self.obb = OBB(obb_data, self.orig_shape)

    def update(self, boxes=None, masks=None, probs=None, obb=None, rotation=None):
        """
        Update the OBBPoseResult with new detection data.

        Args:
            boxes (torch.Tensor | None): Standard bounding boxes.
            masks (torch.Tensor | None): Segmentation masks.
            probs (torch.Tensor | None): Classification probabilities.
            obb (torch.Tensor | None): Oriented bounding boxes.
            rotation (torch.Tensor | None): Rotation angles for boxes.
        """
        # Call parent update to handle standard elements
        super().update(boxes, masks, probs, obb)

        # Update rotation if provided
        if rotation is not None:
            self.rotation = rotation

        # If we updated boxes and rotation but not OBB, recreate OBB
        if boxes is not None and rotation is not None and obb is None:
            self._create_obb_from_boxes_rotation()

    def plot(
            self,
            conf=True,
            line_width=None,
            font_size=None,
            font="Arial.ttf",
            pil=False,
            img=None,
            im_gpu=None,
            kpt_radius=5,
            kpt_line=True,
            labels=True,
            boxes=True,
            masks=True,
            probs=True,
            show=False,
            save=False,
            filename=None,
            color_mode="class",
    ):
        """
        Plot detection results on the image.

        This method extends the standard Results.plot method to ensure proper visualization
        of both oriented bounding boxes and pose keypoints.
        """
        # Force the is_obb flag to True if rotation data is available
        is_obb = True if self.rotation is not None else self.obb is not None

        # Call the parent class plot method with these parameters
        return super().plot(
            conf=conf,
            line_width=line_width,
            font_size=font_size,
            font=font,
            pil=pil,
            img=img,
            im_gpu=im_gpu,
            kpt_radius=kpt_radius,
            kpt_line=kpt_line,
            labels=labels,
            boxes=boxes,
            masks=masks,
            probs=probs,
            show=show,
            save=save,
            filename=filename,
            color_mode=color_mode,
        )

    def summary(self, normalize=False, decimals=5):
        """
        Create a summary of the detection results as a list of dictionaries.

        This method extends the standard summary method to include rotation information
        in the output dictionaries.

        Args:
            normalize (bool): Whether to normalize coordinates by image dimensions.
            decimals (int): Number of decimal places for rounding.

        Returns:
            list: List of detection dictionaries with added rotation information.
        """
        # Get standard summary from parent class
        results = super().summary(normalize, decimals)

        # Add rotation information if available and not already in the summary
        if self.rotation is not None and results and 'rotation' not in results[0]:
            for i, result in enumerate(results):
                if i < len(self.rotation):
                    result['rotation'] = float(round(self.rotation[i].item(), decimals))

        return results