import copy
import math
import os
import time

import numpy as np
from scipy.optimize import linear_sum_assignment
import cv2
from filterpy.kalman import UnscentedKalmanFilter, MerweScaledSigmaPoints
from filterpy.common import Q_discrete_white_noise



class TrackState:
    NEW = 0
    TRACKED = 1
    LOST = 2
    REMOVED = 3



class RotationUKF:
    """
    x = [cx, cy, w, h, cos2θ, sin2θ, vx, vy, ω]
    z = [cx, cy, w, h, cos2θ, sin2θ]
    """

    def __init__(self, dt=1.0):
        dim_x, dim_z = 9, 6
        sigmas = MerweScaledSigmaPoints(dim_x, alpha=0.1, beta=2.0, kappa=0.0)

        # --------------- 此处传递未绑定方法 ------------------
        self.ukf = UnscentedKalmanFilter(dim_x, dim_z, dt,
                                         fx=RotationUKF._fx,  # <- 过程模型
                                         hx=RotationUKF._hx,  # <- 测量模
                                         points=sigmas)
        # ------------------------------------------------------------

        # ---------- 过程噪声 -----------------------------------
        self.ukf.Q = np.zeros((9, 9), dtype=float)
        q = Q_discrete_white_noise(dim=2, dt=dt, var=0.1)  # 2x2 for [pos, vel]

        # 对应状态索引: cx=0, cy=1, w=2, h=3, c2=4, s2=5, vx=6, vy=7, ω=8
        # x 轴 [cx, vx]
        self.ukf.Q[np.ix_([0, 6], [0, 6])] = q
        # y 轴 [cy, vy]
        self.ukf.Q[np.ix_([1, 7], [1, 7])] = q

        # 尺寸噪声（w, h）
        self.ukf.Q[2, 2] = 0.05
        self.ukf.Q[3, 3] = 0.05

        # 方向余弦噪声（c2, s2）
        self.ukf.Q[4, 4] = 0.05
        self.ukf.Q[5, 5] = 0.05

        # 角速度噪声
        self.ukf.Q[8, 8] = 1e-4

        # ---------- 测量噪声 --------------------------------
        self.ukf.R = np.diag([5.0, 5.0, 5.0, 5.0, 0.4, 0.4])

        self.initialised = False

    # -------- 运动模型 ------------------------------------------
    @staticmethod
    def _fx(x, dt):
        cx, cy, w, h, c2, s2, vx, vy, omega = x
        cx += vx * dt
        cy += vy * dt

        ang = omega * dt
        ca, sa = np.cos(2*ang), np.sin(2*ang)
        c2, s2 = c2*ca - s2*sa, c2*sa + s2*ca

        vx *= 0.9; vy *= 0.9; omega *= 0.9
        return np.array([cx, cy, w, h, c2, s2, vx, vy, omega])

    # -------- 测量模型 -------------------------------------
    @staticmethod
    def _hx(x):
        return x[[0, 1, 2, 3, 4, 5]]

    # -------- 辅助方法 -------------------------------------------------
    def _renorm(self):
        n = np.hypot(self.ukf.x[4], self.ukf.x[5])
        if n:                    # 避免除零
            self.ukf.x[4] /= n
            self.ukf.x[5] /= n

    # -------- 公共接口 --------------------------------------------
    def initialize(self, meas):
        cx, cy, w, h, theta = meas
        self.ukf.x = np.array([cx, cy, w, h,
                               np.cos(2*theta), np.sin(2*theta),
                               0., 0., 0.])
        self.ukf.P = np.diag([100,100, 25,25, 0.1,0.1, 100,100, 0.05])
        self.initialised = True
        return self.ukf.x, self.ukf.P

    def predict(self):
        if not self.initialised:
            raise RuntimeError("UKF 尚未初始化")
        self.ukf.predict()
        self._renorm()
        return self.ukf.x, self.ukf.P

    def update(self, meas):
        if not self.initialised:
            return self.initialize(meas)
        cx, cy, w, h, theta = meas
        z = np.array([cx, cy, w, h,
                      np.cos(2*theta), np.sin(2*theta)])
        self.ukf.update(z)
        self._renorm()
        return self.ukf.x, self.ukf.P

    def get_state(self):
        x = self.ukf.x
        theta = 0.5 * np.arctan2(x[5], x[4])
        return np.array([x[0], x[1], x[2], x[3], theta])

class STrack:
    """单个目标轨迹类"""
    _count = 0

    def __init__(self, cxywh, angle, score, class_id, length=None, keypoints=None):
        """
        初始化一个轨迹
        Args:
            cxywh: np.array [cx, cy, w, h] - 中心点坐标和宽高
            angle: 旋转角度（弧度）
            score: 置信度
            class_id: 类别ID
        """
        self.cxywh = np.asarray(cxywh, dtype=np.float32)  # [cx, cy, w, h]
        self.angle = angle  # 旋转角度（弧度）
        self.score = score  # 置信度
        self.class_id = class_id  # 类别ID
        self.track_history = []

        self.ukf = RotationUKF()  # 使用UKF代替KF
        self.mean = None  # 状态向量
        self.covariance = None  # 协方差矩阵

        self.track_id = None  # 轨迹ID
        self.state = TrackState.NEW  # 轨迹状态
        self.is_activated = False  # 轨迹是否已激活
        self.keypoints = keypoints
        self.keypoints_history = []
        self.is_occluded = False  # 是否被遮挡
        self.occluded_by = None  # 被哪个ID遮挡
        self.valid_keypoints_count = self._count_valid_keypoints()  # 有效关键点数量
        if keypoints is not None:
            self.keypoints_history.append(keypoints)

        self.count_hit = 0

        self.score_history = []  # 历史置信度
        self.frame_id = 0  # 当前帧ID
        self.start_frame = 0  # 轨迹开始帧
        self.end_frame = 0  # 轨迹结束帧

        # 修改长度相关属性
        self.reference_length = None  # 参考长度（固定值，一旦设置不再更改）
        self.current_calculated_length = length  # 当前计算的长度（用于姿态判断）
        self.is_reference_length_set = False  # 是否已设置参考长度
        self.length_history = []  # 长度历史记录（用于分析和校准）
        self.pose_quality_score = 1.0  # 姿态质量评分（0-1，1为最佳）

        # 长度稳定性评分（用于设置参考长度的判断）
        self.length_stability_score = 1.0

        if length is not None:
            self.length_history.append(length)

        # 卡尔曼滤波测量用数据

        # 添加：角度历史记录，用于检测异常变化
        self.angle_history = [angle]
        self.id_limit = 0

    def calculate_length_stability(self):
        """
        计算长度稳定性评分（独立于参考长度）
        返回值：0-1，1表示最稳定
        """
        if len(self.length_history) < 2:
            return 0.5  # 数据不足，给中等评分

        # 取最近几帧的长度数据
        recent_lengths = self.length_history[-min(5, len(self.length_history)):]

        if len(recent_lengths) < 2:
            return 0.5

        mean_length = np.mean(recent_lengths)
        std_length = np.std(recent_lengths)

        if mean_length <= 0:
            return 0.0

        # 计算变异系数（标准差/均值）
        coefficient_of_variation = std_length / mean_length

        # 转换为稳定性评分：变异系数越小，稳定性越高
        # CV < 0.05: 非常稳定 (score > 0.95)
        # CV < 0.1: 很稳定 (score > 0.9)
        # CV < 0.2: 稳定 (score > 0.8)
        # CV < 0.3: 较稳定 (score > 0.7)
        if coefficient_of_variation < 0.05:
            stability_score = 0.95 + (0.05 - coefficient_of_variation) * 1.0
        elif coefficient_of_variation < 0.1:
            stability_score = 0.9 + (0.1 - coefficient_of_variation) * 1.0
        elif coefficient_of_variation < 0.2:
            stability_score = 0.8 + (0.2 - coefficient_of_variation) * 0.5
        elif coefficient_of_variation < 0.3:
            stability_score = 0.7 + (0.3 - coefficient_of_variation) * 0.5
        else:
            stability_score = max(0.0, 0.7 - coefficient_of_variation)

        self.length_stability_score = min(1.0, max(0.0, stability_score))
        return self.length_stability_score

    def _count_valid_keypoints(self, conf_threshold=0.5):
        """计算有效关键点数量"""
        if self.keypoints is None:
            return 0

        # 处理不同格式的关键点数据
        if hasattr(self.keypoints, 'data'):
            kpt_data = self.keypoints.data.cpu().numpy() if hasattr(self.keypoints.data, 'cpu') else np.array(
                self.keypoints.data)
            if len(kpt_data.shape) == 3 and kpt_data.shape[1] == 6:
                return sum(1 for kp in kpt_data[0] if kp[2] > conf_threshold)
        elif isinstance(self.keypoints, np.ndarray):
            if len(self.keypoints.shape) == 3 and self.keypoints.shape[1] == 6:
                return sum(1 for kp in self.keypoints[0] if kp[2] > conf_threshold)
            elif len(self.keypoints.shape) == 2 and self.keypoints.shape[0] == 6:
                return sum(1 for kp in self.keypoints if kp[2] > conf_threshold)

        return 0

    def set_reference_length(self, length):
        """
        设置参考长度（固定值）
        Args:
            length: 参考长度值
        """
        if length is not None and length > 0:
            self.reference_length = length
            self.is_reference_length_set = True
            # print(f"轨迹ID {self.track_id}: 设置参考长度 {length:.2f}")

    def update_pose_quality(self, calculated_length):
        """
        更新姿态质量评分（仅在有参考长度后使用）
        Args:
            calculated_length: 当前计算的长度
        """
        if self.reference_length is not None and calculated_length is not None and calculated_length > 0:
            # 有参考长度时，计算姿态质量
            length_ratio = min(calculated_length, self.reference_length) / max(calculated_length, self.reference_length)
            self.pose_quality_score = length_ratio

            # if length_ratio < 0.7:
            #     print(f"轨迹ID {self.track_id}: 检测到姿态异常，长度比值: {length_ratio:.3f}")
        else:
            # 没有参考长度时，姿态质量评分不参与判断
            self.pose_quality_score = 1.0  # 设为中性值

    def should_set_reference_length(self):
        """
        判断是否应该设置参考长度（基于长度稳定性，不依赖姿态质量）
        """
        # 基本条件检查
        if self.is_reference_length_set:
            return False

        if len(self.length_history) < 2:
            return False

        if self.valid_keypoints_count < 6:
            return False

        # 计算当前长度稳定性
        stability_score = self.calculate_length_stability()

        # 基于数据量和稳定性的分级判断
        data_frames = len(self.length_history)

        if data_frames >= 5:
            # 数据充足，要求稳定性较高
            return stability_score > 0.85
        elif data_frames >= 3:
            # 数据较充足，稍微放宽要求
            return stability_score > 0.8
        elif data_frames >= 2:
            # 数据较少，要求极高稳定性
            return stability_score > 0.95
        else:
            return False

    def get_length_for_matching(self):
        """
        获取用于匹配的长度
        Returns:
            返回参考长度（如果已设置），否则返回当前计算长度
        """
        return self.reference_length if self.is_reference_length_set else self.current_calculated_length

    def _try_auto_set_reference_length(self):
        """尝试自动设置参考长度（基于长度稳定性）"""
        if self.should_set_reference_length():
            mean_length = np.mean(self.length_history)
            self.set_reference_length(mean_length)
            # print(f"轨迹ID {self.track_id}: 基于稳定性自动设置参考长度 {mean_length:.2f}, "
            #       f"稳定性评分: {self.length_stability_score:.3f}, "
            #       f"数据帧数: {len(self.length_history)}")
            return True
        return False

    def predict(self):
        """使用UKF预测轨迹位置"""
        if self.mean is None:
            # 初始化滤波器
            measure = np.array([self.cxywh[0], self.cxywh[1],
                                self.cxywh[2], self.cxywh[3], self.angle])
            self.mean, self.covariance = self.ukf.initialize(measure)
            # 首次初始化后，直接使用初始值
            state = self.ukf.get_state()
            self.cxywh = state[:4]
            self.angle = state[4]

        else:
            # 如果是 LOST 状态，执行一个特殊的、只更新位置的预测
            if self.state == TrackState.LOST:
                # 1. 保存当前的角度状态 (c2, s2) 和角速度 (omega)
                current_c2 = self.ukf.ukf.x[4]
                current_s2 = self.ukf.ukf.x[5]
                current_omega = self.ukf.ukf.x[8]

                # 2. 预测前，强制冻结角速度
                self.ukf.ukf.x[8] = 0.0

                # 3. 执行完整的 UKF 预测（现在 omega=0，角度旋转部分在 _fx 中无效）
                self.mean, self.covariance = self.ukf.predict()

                # 4. 预测后，强制恢复角度状态为预测前的值
                #    这可以抵消掉 sigma 点传播带来的微小角度变化
                self.ukf.ukf.x[4] = current_c2
                self.ukf.ukf.x[5] = current_s2

                # 5. 恢复角速度状态，以防万一
                self.ukf.ukf.x[8] = current_omega

            else:  # 如果是 TRACKED 状态，执行正常的预测
                self.mean, self.covariance = self.ukf.predict()

            # 更新 STrack 自己的 cxywh 和 angle 属性
            state = self.ukf.get_state()
            self.cxywh = state[:4]
            self.angle = state[4]

    def activate(self, frame_id, id_limit=0):
        self.id_limit = id_limit
        """激活轨迹（首次创建）"""

        # 检查是否已达ID上限，如果是则直接返回
        if STrack._count >= id_limit and id_limit > 0:
            # print(f"ID数量已达上限({id_limit})，不创建新轨迹")
            return

        # 以下是正常的激活逻辑
        self.count_hit += 1

        if self.count_hit == 3 and STrack._count < self.id_limit:
            STrack._count += 1
            self.track_id = STrack._count
            self.is_activated = True

        # 初始化UKF状态
        measure = np.array([self.cxywh[0], self.cxywh[1],
                            self.cxywh[2], self.cxywh[3], self.angle])
        self.mean, self.covariance = self.ukf.initialize(measure)

        self.state = TrackState.TRACKED
        self.frame_id = frame_id
        self.start_frame = frame_id
        self.end_frame = frame_id

    def update(self, new_track, frame_id):
        self.count_hit += 1

        # TODO 2025/4/5 NEWest
        if self.count_hit == 3 and STrack._count < self.id_limit:
            STrack._count += 1
            self.track_id = STrack._count
            self.is_activated = True

        # # TODO 2025/4/5 NEWest
        # if STrack._count > self.id_limit:
        #     # print("test")
        #     return

        """使用新检测更新轨迹"""
        self.frame_id = frame_id
        self.end_frame = frame_id

        # 增加：计算与预测位置的差异，限制大跳变
        if self.mean is not None:
            state = self.ukf.get_state()
            pred_cx, pred_cy = state[0], state[1]
            pred_angle = state[4]
            new_cx, new_cy = new_track.cxywh[0], new_track.cxywh[1]
            new_angle = new_track.angle  # ← 修正：使用正确的角度字段

            # 计算位移
            dx = new_cx - pred_cx
            dy = new_cy - pred_cy

            # 位置平滑处理
            max_shift = max(100, 0.25 * max(state[2], state[3]))
            if abs(dx) > max_shift or abs(dy) > max_shift:
                factor = 0.7
                adjusted_cx = pred_cx + factor * dx
                adjusted_cy = pred_cy + factor * dy
                new_track.cxywh[0] = adjusted_cx
                new_track.cxywh[1] = adjusted_cy

            # 角度处理 - 考虑矩形的180度周期性
            # 将角度标准化到[0, π)范围
            pred_angle = np.mod(pred_angle, np.pi)
            new_angle = np.mod(new_track.angle, np.pi)
            smooth_angle = np.mod(new_angle, np.pi)
            new_track.angle = smooth_angle

            # 添加：记录角度历史
            self.angle_history.append(new_track.angle)
            if len(self.angle_history) > 5:  # 保留最近5帧的角度历史
                self.angle_history = self.angle_history[-5:]

        # 原有代码继续执行
        self.score_history.append(new_track.score)
        self.track_history.append(new_track.cxywh)
        self.score = new_track.score
        self.class_id = new_track.class_id

        # 更新UKF
        measure = np.array([new_track.cxywh[0], new_track.cxywh[1],
                            new_track.cxywh[2], new_track.cxywh[3], new_track.angle])
        self.mean, self.covariance = self.ukf.update(measure)

        # 添加关键点更新代码
        if hasattr(new_track, 'keypoints') and new_track.keypoints is not None:
            self.keypoints = new_track.keypoints
            self.valid_keypoints_count = self._count_valid_keypoints()
            if hasattr(self, 'keypoints_history'):
                self.keypoints_history.append(new_track.keypoints)
                # 限制历史长度
                if len(self.keypoints_history) > 10:
                    self.keypoints_history.pop(0)

        # 修改长度更新逻辑 - 不再更新参考长度，只更新当前计算长度
        if (hasattr(new_track, 'current_calculated_length') and
                new_track.current_calculated_length is not None and
                new_track.current_calculated_length > 0 and
                self.valid_keypoints_count == 6):  # 只有关键点完整才处理长度

            # 更新当前计算的长度
            self.current_calculated_length = new_track.current_calculated_length
            self.length_history.append(new_track.current_calculated_length)

            # 限制历史长度
            if len(self.length_history) > 10:
                self.length_history.pop(0)

            # 计算长度稳定性（独立评估）
            self.calculate_length_stability()

            # 如果还没有设置参考长度，尝试自动设置
            if not self.is_reference_length_set:
                self._try_auto_set_reference_length()

            # 更新姿态质量评分
            self.update_pose_quality(new_track.current_calculated_length)

        # 如果有旧式的length属性，也处理一下（向后兼容）
        elif (hasattr(new_track, 'length') and
              new_track.length is not None and
              new_track.length > 0 and
              self.valid_keypoints_count == 6):

            self.current_calculated_length = new_track.length
            self.length_history.append(new_track.length)

            if len(self.length_history) > 10:
                self.length_history.pop(0)

            self.calculate_length_stability()

            if not self.is_reference_length_set:
                self._try_auto_set_reference_length()

            self.update_pose_quality(new_track.length)

        if self.valid_keypoints_count == 6:
            # 清除遮挡标记
            self.is_occluded = False
            self.occluded_by = None

        # 更新位置和角度
        state = self.ukf.get_state()
        self.cxywh = state[:4]
        self.angle = state[4]

        self.state = TrackState.TRACKED

    def mark_lost(self):
        """标记为丢失状态"""
        self.state = TrackState.LOST

    def mark_removed(self):
        """标记为删除状态"""
        self.state = TrackState.REMOVED

    def mark_tracked(self):
        """标记为跟踪状态"""
        self.state = TrackState.TRACKED

    def re_activate(self, new_track, frame_id, new_id=False):
        """重新激活一个丢失的轨迹"""
        # 保存原始ID
        original_id = self.track_id

        # 如果需要新ID则重新分配
        if new_id:
            if STrack._count >= self.id_limit:
                # print(f"ID数量已达上限({self.id_limit})，不分配新ID，保留原ID: {original_id}")
                new_id = False
            else:
                STrack._count += 1
                self.track_id = STrack._count

        # 明确设置状态为TRACKED并激活轨迹
        self.state = TrackState.TRACKED
        self.is_activated = True

        # 重要修改: 完全采用新检测结果，重新初始化UKF
        # 而不是调用update方法

        # 1. 复制新轨迹的基本信息
        self.cxywh = np.copy(new_track.cxywh)
        self.angle = new_track.angle
        self.score = new_track.score

        # 更新关键点信息
        if hasattr(new_track, 'keypoints') and new_track.keypoints is not None:
            self.keypoints = new_track.keypoints
            self.valid_keypoints_count = self._count_valid_keypoints()
            if hasattr(self, 'keypoints_history'):
                self.keypoints_history.append(new_track.keypoints)
                if len(self.keypoints_history) > 10:
                    self.keypoints_history.pop(0)

        # 修改长度处理逻辑：保持原有的参考长度，只更新当前计算长度
        if (hasattr(new_track, 'current_calculated_length') and
                new_track.current_calculated_length is not None and
                new_track.current_calculated_length > 0 and
                self.valid_keypoints_count == 6):

            self.current_calculated_length = new_track.current_calculated_length
            if hasattr(self, 'length_history'):
                self.length_history.append(new_track.current_calculated_length)
                # 限制历史长度
                if len(self.length_history) > 10:
                    self.length_history.pop(0)

            # 更新姿态质量，但不更新参考长度
            self.update_pose_quality(new_track.current_calculated_length)

        # 如果有旧式的length属性，也处理一下（向后兼容）
        elif (hasattr(new_track, 'length') and
              new_track.length is not None and
              new_track.length > 0 and
              self.valid_keypoints_count == 6):

            self.current_calculated_length = new_track.length
            if hasattr(self, 'length_history'):
                self.length_history.append(new_track.length)
                if len(self.length_history) > 10:
                    self.length_history.pop(0)

            self.update_pose_quality(new_track.length)

        # 2. 重新初始化UKF滤波器
        measure = np.array([self.cxywh[0], self.cxywh[1],
                            self.cxywh[2], self.cxywh[3], self.angle])
        self.mean, self.covariance = self.ukf.initialize(measure)

        # 3. 更新帧信息
        self.frame_id = frame_id
        self.end_frame = frame_id

        if self.valid_keypoints_count == 6:
            # 清除遮挡标记
            self.is_occluded = False
            self.occluded_by = None

        # 保存轨迹历史
        self.track_history.append(self.cxywh)

        # 恢复原始ID（如果不需要新ID）
        if not new_id and original_id is not None:
            self.track_id = original_id

        # print(f"重新激活轨迹ID: {self.track_id}, 帧: {frame_id}, 完全重置状态")


def calculate_rotated_iou(track, detection):
    """计算两个旋转边界框的IOU，增强稳定性"""
    # 创建旋转矩形对象 - 使用中心点坐标
    rot_rect1 = ((track.cxywh[0], track.cxywh[1]), (track.cxywh[2], track.cxywh[3]),
                 np.degrees(track.angle))
    rot_rect2 = ((detection.cxywh[0], detection.cxywh[1]), (detection.cxywh[2], detection.cxywh[3]),
                 np.degrees(detection.angle))

    # 获取矩形角点
    box1 = cv2.boxPoints(rot_rect1)
    box2 = cv2.boxPoints(rot_rect2)

    # 修改：使用浮点坐标计算边界，提高精度
    x_min = min(np.min(box1[:, 0]), np.min(box2[:, 0]))
    y_min = min(np.min(box1[:, 1]), np.min(box2[:, 1]))
    x_max = max(np.max(box1[:, 0]), np.max(box2[:, 0]))
    y_max = max(np.max(box1[:, 1]), np.max(box2[:, 1]))

    # 修改：计算适当的掩码大小，避免过大
    w = int(max(x_max - x_min + 20, 100))
    h = int(max(y_max - y_min + 20, 100))

    # 修改：限制最大尺寸以提高效率
    max_size = 1500
    if w > max_size or h > max_size:
        scale = max_size / max(w, h)
        w = int(w * scale)
        h = int(h * scale)
        # 缩放点坐标
        box1 = box1 * scale
        box2 = box2 * scale

    # 修改：平移点坐标，使最小坐标为原点附近
    box1[:, 0] -= (x_min - 10)
    box1[:, 1] -= (y_min - 10)
    box2[:, 0] -= (x_min - 10)
    box2[:, 1] -= (y_min - 10)

    # 转为整数坐标
    box1 = np.int0(box1)
    box2 = np.int0(box2)

    # 创建图像蒙版
    mask1 = np.zeros((h, w), dtype=np.uint8)
    mask2 = np.zeros((h, w), dtype=np.uint8)

    # 填充多边形
    cv2.fillPoly(mask1, [box1], 1)
    cv2.fillPoly(mask2, [box2], 1)

    # 计算交集和并集
    intersection = np.logical_and(mask1, mask2).sum()
    union = np.logical_or(mask1, mask2).sum()

    iou = intersection / union if union > 0 else 0
    return iou

class BYTETracker:
    """ByteTrack多目标跟踪器，支持旋转目标"""

    def __init__(self, track_thresh=0.5, low_track_thresh=0.1, track_buffer=100, match_thresh=0.5, frame_rate=30,
                 id_limit=0,recover_iou_gate=0.0):
        self.tracked_tracks = []  # 正在跟踪的轨迹
        self.lost_tracks = []  # 暂时丢失的轨迹
        self.removed_tracks = []  # 已删除的轨迹

        self.frame_id = 0
        self.track_thresh = track_thresh  # 检测框置信度阈值
        self.track_buffer = track_buffer  # 跟踪缓冲区大小
        self.match_thresh = match_thresh  # IOU匹配阈值
        # self.max_time_lost = int(frame_rate / 30.0 * track_buffer)  # 最大丢失时间
        self.max_time_lost = 3000

        self.id_limit = id_limit  # Use this as the preset fish count

        self.low_track_thresh = low_track_thresh  # 新增：用于预过滤的低阈值

        # 添加长度管理相关属性
        self.reference_lengths = {}  # 存储每个轨迹ID的参考长度 {track_id: length}
        self.length_calibration_frames = 10  # 用于校准长度的帧数
        self.is_length_calibration_phase = True  # 是否处于长度校准阶段

        self.recover_iou_gate = recover_iou_gate

        self.long_lost_frames = 100

        self.scaling_factor = 0.39  # mm per pixel; calibrate this for your camera/tank

        self.filtered_detections = []
        self.filtered_keypoints = []

    def add_matching_log(self, frame_id, tracks, detections, iou_matrix, angle_similarity, length_similarity,
                         combined_matrix, matches, association_type):
        """记录匹配过程的详细日志"""
        if not hasattr(self, 'log_file'):
            log_dir = "tracking_logs"
            os.makedirs(log_dir, exist_ok=True)
            log_path = os.path.join(log_dir, f"tracking_log_{time.strftime('%Y%m%d_%H%M%S')}.txt")
            # 修改这里：指定 encoding='utf-8'
            self.log_file = open(log_path, 'w', encoding='utf-8')
            # print(f"创建匹配日志: {log_path}")

        # 只记录关注的帧范围
        if frame_id < 172 or frame_id > 185:
            return

        self.log_file.write(f"\n{'=' * 80}\n")
        self.log_file.write(f"帧 {frame_id} - 匹配类型: {association_type}\n")
        self.log_file.write(f"{'=' * 80}\n\n")

        # 记录所有参与匹配的轨迹信息
        self.log_file.write("参与匹配的轨迹:\n")
        for i, track in enumerate(tracks):
            lost_frames = frame_id - track.end_frame if association_type == "recover" or "recover" in association_type else 0
            length_info = f", 参考长度: {track.reference_length:.2f}" if hasattr(track,
                                                                                 'reference_length') and track.reference_length else ""
            length_info += f", 当前长度: {track.current_calculated_length:.2f}" if hasattr(track,
                                                                                           'current_calculated_length') and track.current_calculated_length else ""

            self.log_file.write(f"  轨迹 {i}: ID={track.track_id}, 状态={track.state}, "
                                f"位置=({track.cxywh[0]:.1f}, {track.cxywh[1]:.1f}), "
                                f"尺寸=({track.cxywh[2]:.1f}x{track.cxywh[3]:.1f}), "
                                f"角度={track.angle:.2f}, "
                                f"丢失帧数={lost_frames}{length_info}\n")

        # 记录所有参与匹配的检测信息
        self.log_file.write("\n参与匹配的检测:\n")
        for j, det in enumerate(detections):
            length_info = f", 长度: {det.current_calculated_length:.2f}" if hasattr(det,
                                                                                    'current_calculated_length') and det.current_calculated_length else ""
            length_info += f", 长度: {det.length:.2f}" if hasattr(det, 'length') and det.length and not hasattr(det,
                                                                                                                'current_calculated_length') else ""

            self.log_file.write(f"  检测 {j}: 置信度={det.score:.3f}, "
                                f"位置=({det.cxywh[0]:.1f}, {det.cxywh[1]:.1f}), "
                                f"尺寸=({det.cxywh[2]:.1f}x{det.cxywh[3]:.1f}), "
                                f"角度={det.angle:.2f}{length_info}\n")

        # 记录相似度矩阵 - 添加检查确保矩阵不是None
        if iou_matrix is not None and len(tracks) > 0 and len(detections) > 0:
            self.log_file.write("\nIoU 矩阵:\n")
            for i in range(len(tracks)):
                row = [f"{iou_matrix[i, j]:.3f}" for j in range(len(detections))]
                self.log_file.write(f"  轨迹 {i} (ID={tracks[i].track_id}): {', '.join(row)}\n")

            if angle_similarity is not None:
                self.log_file.write("\n角度相似度矩阵:\n")
                for i in range(len(tracks)):
                    row = [f"{angle_similarity[i, j]:.3f}" for j in range(len(detections))]
                    self.log_file.write(f"  轨迹 {i} (ID={tracks[i].track_id}): {', '.join(row)}\n")

            if length_similarity is not None:
                self.log_file.write("\n长度相似度矩阵:\n")
                for i in range(len(tracks)):
                    row = [f"{length_similarity[i, j]:.3f}" for j in range(len(detections))]
                    self.log_file.write(f"  轨迹 {i} (ID={tracks[i].track_id}): {', '.join(row)}\n")

            if combined_matrix is not None:
                self.log_file.write("\n综合相似度矩阵:\n")
                for i in range(len(tracks)):
                    row = [f"{combined_matrix[i, j]:.3f}" for j in range(len(detections))]
                    self.log_file.write(f"  轨迹 {i} (ID={tracks[i].track_id}): {', '.join(row)}\n")
        else:
            self.log_file.write("\n[注意] 相似度矩阵尚未计算\n")

        # 记录匹配结果
        if matches:
            self.log_file.write("\n匹配结果:\n")
            for i_track, i_det in matches:
                track = tracks[i_track]
                det = detections[i_det]
                self.log_file.write(f"  轨迹 ID={track.track_id} ↔ 检测 {i_det}: ")

                if iou_matrix is not None:
                    self.log_file.write(f"IoU={iou_matrix[i_track, i_det]:.3f}, ")

                if angle_similarity is not None:
                    self.log_file.write(f"角度相似度={angle_similarity[i_track, i_det]:.3f}")

                if length_similarity is not None:
                    self.log_file.write(f", 长度相似度={length_similarity[i_track, i_det]:.3f}")

                if combined_matrix is not None:
                    self.log_file.write(f", 综合得分={combined_matrix[i_track, i_det]:.3f}")

                self.log_file.write("\n")

        self.log_file.flush()



    def enable_auto_length_calibration(self, calibration_frames=10):
        """
        启用自动长度校准
        Args:
            calibration_frames: 用于校准的帧数
        """
        self.length_calibration_frames = calibration_frames
        self.is_length_calibration_phase = True
        # print(f"启用自动长度校准，校准帧数: {calibration_frames}")

    def disable_length_calibration(self):
        """禁用长度校准阶段"""
        self.is_length_calibration_phase = False
        # print("长度校准阶段结束")

    def get_reference_lengths(self):
        """获取当前所有的参考长度"""
        return self.reference_lengths.copy()

    def calculateFishLenghtByKeypoints(self, keypoints):
        """
        Calculate fish length by measuring along the keypoints skeleton

        Args:
            keypoints: ultralytics.engine.results.Keypoints object with keypoints data

        Returns:
            list of fish lengths, one for each detected fish
        """
        # Check if keypoints exist
        if keypoints is None or not hasattr(keypoints, 'data'):
            return []

        # Convert keypoints data to numpy array for processing
        kpt_data = keypoints.data.cpu().numpy() if hasattr(keypoints.data, 'cpu') else np.array(keypoints.data)

        # List to store fish lengths
        fish_lengths = []

        # Process each fish (each row in the keypoints data)
        for fish_idx in range(kpt_data.shape[0]):
            fish_kpts = kpt_data[fish_idx]

            # 检查关键点完整性
            valid_keypoints = sum(1 for kp in fish_kpts if kp[2] > 0.5)
            expected_keypoints = 6  # 期望的关键点数量

            if valid_keypoints < expected_keypoints:
                # 关键点不完整，不计算长度
                fish_lengths.append(None)  # 或者 0，表示无效长度
                # print(f"鱼 {fish_idx}: 关键点不完整({valid_keypoints}/{expected_keypoints})，跳过长度计算")
                continue

            total_length = 0
            valid_segments = 0

            # Calculate length as sum of distances between consecutive keypoints
            for i in range(len(fish_kpts) - 1):
                # Only use keypoints with sufficient confidence (e.g., > 0.5)
                if fish_kpts[i][2] > 0.5 and fish_kpts[i + 1][2] > 0.5:
                    # Calculate Euclidean distance between consecutive points (in pixels)
                    pixel_distance = np.sqrt(
                        (fish_kpts[i + 1][0] - fish_kpts[i][0]) ** 2 +
                        (fish_kpts[i + 1][1] - fish_kpts[i][1]) ** 2
                    )
                    # NEW: Scale to real-world mm (referencing author's method)
                    real_distance = pixel_distance * self.scaling_factor
                    total_length += real_distance
                    valid_segments += 1

            # Only add length if we have enough valid segments
            if valid_segments >= (expected_keypoints - 1):  # 至少要有5个有效连接
                fish_lengths.append(total_length)
                # print(f"鱼 {fish_idx}: 关键点完整，计算长度: {total_length:.2f}")
            else:
                fish_lengths.append(None)
                # print(f"鱼 {fish_idx}: 有效连接不足({valid_segments}/{expected_keypoints - 1})，跳过长度计算")

        return fish_lengths


    def _count_valid_keypoints_from_data(self, keypoints, conf_threshold=0.5):
        """从关键点数据中计算有效关键点数量"""
        if keypoints is None:
            return 0

        # 处理不同格式的关键点数据
        if hasattr(keypoints, 'data'):
            kpt_data = keypoints.data.cpu().numpy() if hasattr(keypoints.data, 'cpu') else np.array(keypoints.data)
            if len(kpt_data.shape) == 3 and kpt_data.shape[1] == 6:
                return sum(1 for kp in kpt_data[0] if kp[2] > conf_threshold)
            elif len(kpt_data.shape) == 2 and kpt_data.shape[0] == 6:
                return sum(1 for kp in kpt_data if kp[2] > conf_threshold)
        elif isinstance(keypoints, np.ndarray):
            if len(keypoints.shape) == 3 and keypoints.shape[1] == 6:
                return sum(1 for kp in keypoints[0] if kp[2] > conf_threshold)
            elif len(keypoints.shape) == 2 and keypoints.shape[0] == 6:
                return sum(1 for kp in keypoints if kp[2] > conf_threshold)

        return 0


    # --- REPLACE your old _determine_occlusion_winner function with this one ---

    def _determine_occlusion_winner(self, det1, det2):
        """
        Runs your final, brilliant, multi-tiered "motherfucking rule" logic.
        Returns the index of the winner (0 for det1, 1 for det2).
        """

        def get_kpts(detection):
            if hasattr(detection, 'keypoints') and detection.keypoints and hasattr(detection.keypoints, 'data'):
                kpts_tensor = detection.keypoints.data[0]
                return kpts_tensor.cpu().numpy() if hasattr(kpts_tensor, 'cpu') else np.array(kpts_tensor)
            return np.zeros((6, 3))  # Assuming 6 keypoints

        kpts1, kpts2 = get_kpts(det1), get_kpts(det2)

        # --- Stage 1: Keypoint Count Check ---
        count1 = np.sum(kpts1[:, 2] > 0.5)
        count2 = np.sum(kpts2[:, 2] > 0.5)
        if count1 != count2:
            # print(f"  - Decision by Keypoint Count: Fish1({count1}) vs Fish2({count2})")
            return 0 if count1 > count2 else 1

        # --- Stage 2: The Point-wise Confidence Battle ---
        wins1, wins2 = 0, 0
        for i in range(kpts1.shape[0]):
            if kpts1[i, 2] > kpts2[i, 2]:
                wins1 += 1
            elif kpts2[i, 2] > kpts1[i, 2]:
                wins2 += 1
        #
        # print(f"  - Point-wise Battle Result: Fish1 wins = {wins1}, Fish2 wins = {wins2}")

        # --- Stage 3: The Tiered Judgment ---
        win_margin = abs(wins1 - wins2)

        if win_margin >= 2:
            # Case A: Decisive Victory. Trust the keypoints completely.
            # print("  - Verdict: Decisive keypoint victory.")
            return 0 if wins1 > wins2 else 1

        elif win_margin == 1:
            # Case B: Close Call. Use the "motherfucker" sanity check.
            # print("  - Verdict: Close keypoint battle. Performing sanity check with box scores...")
            kpt_winner_idx = 0 if wins1 > wins2 else 1
            kpt_loser_idx = 1 - kpt_winner_idx

            winner_det = det1 if kpt_winner_idx == 0 else det2
            loser_det = det2 if kpt_winner_idx == 0 else det1

            score_diff_threshold = 0.3  # The loser must be MUCH more confident to override.

            if loser_det.score > (winner_det.score + score_diff_threshold):
                # print(
                #     f"  - OVERRULED! Box score of loser ({loser_det.score:.2f}) is much higher than winner's ({winner_det.score:.2f}).")
                return kpt_loser_idx  # The loser steals the win!
            else:
                # print("  - Sanity check passed. Keypoint winner is confirmed.")
                return kpt_winner_idx

        else:  # This means wins1 == wins2
            # Case C: Perfect Tie. Use the box score as the simple tie-breaker.
            # print("  - Battle was a TIE. Using box score as tie-breaker.")
            return 0 if det1.score > det2.score else 1

    def _purify_detections(
            self,
            active_tracks: list[STrack],
            detections_np: np.ndarray,
            keypoints_obj,
            overlap_thresh: float = 0.10,
            max_candidates: int = 2,
            keep_topK: int = 1
    ):
        if len(active_tracks) < 2 or len(detections_np) == 0:
            return detections_np, keypoints_obj

        # --- 将 detections 转换为 STrack（加上 original_index）---
        all_detections_as_tracks = []
        temp_lengths = self.calculateFishLenghtByKeypoints(keypoints_obj)
        for i, det_data in enumerate(detections_np):
            length = temp_lengths[i] if temp_lengths and i < len(temp_lengths) else None
            kpts_data = (
                keypoints_obj.data[i:i + 1]
                if keypoints_obj is not None and hasattr(keypoints_obj, "data") and i < keypoints_obj.data.shape[0]
                else None
            )
            kpts_obj_single = type("Keypoints", (), {"data": kpts_data})() if kpts_data is not None else None

            det_track = STrack(det_data[:4], det_data[4], det_data[5], det_data[6], length, kpts_obj_single)
            det_track.original_index = i
            all_detections_as_tracks.append(det_track)

        # --- 找出所有 (track1, track2) 对重叠 > overlap_thresh ---
        risky_pairs = []
        for i in range(len(active_tracks)):
            for j in range(i + 1, len(active_tracks)):
                track1, track2 = active_tracks[i], active_tracks[j]
                if calculate_rotated_iou(track1, track2) > overlap_thresh:
                    risky_pairs.append((track1, track2))

        if not risky_pairs:
            return detections_np, keypoints_obj

        # --- 针对每一对 risky pair，挑出同时覆盖它们的 detections ---
        purified_indices = set()
        risky_all_indices = set()

        for track1, track2 in risky_pairs:
            overlapping_dets = []
            for det_trk in all_detections_as_tracks:
                iou1 = calculate_rotated_iou(det_trk, track1)
                iou2 = calculate_rotated_iou(det_trk, track2)
                if iou1 > overlap_thresh and iou2 > overlap_thresh:
                    overlapping_dets.append(det_trk)
                    risky_all_indices.add(det_trk.original_index)

            # 调试日志
            # print(f"[Frame {getattr(self, 'frame_id', -1)}] "
            #       f"Risky Pair: Track{track1.track_id} vs Track{track2.track_id}, "
            #       f"Overlapping Dets={len(overlapping_dets)}")

            if len(overlapping_dets) > max_candidates:
                # 按角度相似度，只保留各自最接近的 keep_topK 个
                candidates1 = sorted(overlapping_dets,
                                     key=lambda d: self.calculate_physical_angle_similarity(track1.angle, d.angle),
                                     reverse=True)[:keep_topK]
                candidates2 = sorted(overlapping_dets,
                                     key=lambda d: self.calculate_physical_angle_similarity(track2.angle, d.angle),
                                     reverse=True)[:keep_topK]

                kept = {c.original_index for c in candidates1 + candidates2}
                all_overlap_idx = {d.original_index for d in overlapping_dets}
                dropped = sorted(all_overlap_idx - kept)

                # if dropped:
                #     print(f"  >> Dropped {len(dropped)} indices for this pair: {dropped}")
                # else:
                #     print(f"  >> No drop, kept={kept}")

                purified_indices.update(kept)
            else:
                # 不够多，全部保留
                for det_trk in overlapping_dets:
                    purified_indices.add(det_trk.original_index)

        # --- 安全区的 detections（没出现在任何 risky pair 里），全部保留 ---
        all_indices = set(range(len(detections_np)))
        safe_indices = all_indices - risky_all_indices

        # ✅ 最终保留 = 安全区的 + 选出的风险区检测
        final_indices = sorted(safe_indices | purified_indices)

        # --- 输出 ---
        purified_detections_np = detections_np[final_indices]

        purified_keypoints_obj = None
        if keypoints_obj is not None and hasattr(keypoints_obj, "data"):
            purified_keypoints_obj = type("Keypoints", (), {"data": keypoints_obj.data[final_indices]})()

        return purified_detections_np, purified_keypoints_obj

    def _purify_detections_v3(
            self,
            active_tracks: list[STrack],
            detections_np: np.ndarray,
            keypoints_obj,
            overlap_thresh: float = 0.15,  # tracker间判定阈值
            max_overlap_dets: int = 4  # 超过候选数才进行净化
    ):
        if len(active_tracks) < 2 or len(detections_np) == 0:
            return detections_np, keypoints_obj

        # ---- 将 detections 转换成 STrack 对象方便计算 ----
        all_detections_as_tracks = []
        temp_lengths = self.calculateFishLenghtByKeypoints(keypoints_obj)
        for i, det_data in enumerate(detections_np):
            length = temp_lengths[i] if temp_lengths and i < len(temp_lengths) else None
            kpts_data = (
                keypoints_obj.data[i:i + 1]
                if keypoints_obj is not None and hasattr(keypoints_obj, "data") and i < keypoints_obj.data.shape[0]
                else None
            )
            kpts_obj_single = type("Keypoints", (), {"data": kpts_data})() if kpts_data is not None else None
            det_track = STrack(det_data[:4], det_data[4], det_data[5], det_data[6],
                               length, kpts_obj_single)
            det_track.original_index = i
            det_track.score = det_data[5] if len(det_data) > 5 else 1.0  # 确保有score字段
            all_detections_as_tracks.append(det_track)

        purified_indices = set()
        risky_all_indices = set()

        # ---- 遍历所有 tracker pair ----
        for i in range(len(active_tracks)):
            for j in range(i + 1, len(active_tracks)):
                t1, t2 = active_tracks[i], active_tracks[j]
                if calculate_rotated_iou(t1, t2) > overlap_thresh:
                    # 找到同时与 t1 和 t2 相交的 detections
                    overlapping_dets = []
                    for det_trk in all_detections_as_tracks:
                        iou1 = calculate_rotated_iou(det_trk, t1)
                        iou2 = calculate_rotated_iou(det_trk, t2)
                        if iou1 > overlap_thresh and iou2 > overlap_thresh:
                            overlapping_dets.append(det_trk)
                            risky_all_indices.add(det_trk.original_index)

                    # print(f"[Frame {getattr(self, 'frame_id', -1)}] "
                    #       f"Risky Pair: Track{t1.track_id} vs Track{t2.track_id}, "
                    #       f"Overlap dets={len(overlapping_dets)}")

                    if len(overlapping_dets) > max_overlap_dets:
                        # === Step1: 找和每个 tracker 角度最相近的 detection ===
                        best_for_t1 = min(
                            overlapping_dets,
                            key=lambda d: abs(self.calculate_physical_angle_similarity(t1.angle, d.angle) - 1.0)
                        )
                        best_for_t2 = min(
                            overlapping_dets,
                            key=lambda d: abs(self.calculate_physical_angle_similarity(t2.angle, d.angle) - 1.0)
                        )

                        # === Step2: 在最佳候选中，再按score兜底过滤 ===
                        candidates = [best_for_t1, best_for_t2]

                        # 如果两个tracker恰好选到同一个框 → 去重时留分数更高的
                        unique_candidates = {}
                        for d in candidates:
                            idx = d.original_index
                            if idx not in unique_candidates or d.score > unique_candidates[idx].score:
                                unique_candidates[idx] = d

                        kept_idx = list(unique_candidates.keys())
                        all_overlap_idx = [d.original_index for d in overlapping_dets]
                        dropped_idx = list(set(all_overlap_idx) - set(kept_idx))

                        # print(f"   >> Kept indices={kept_idx}, Dropped={dropped_idx}")

                        purified_indices.update(kept_idx)
                    else:
                        # 不超过上限，全部保留
                        purified_indices.update([d.original_index for d in overlapping_dets])

        # ---- 保留安全的 detections (不在risk区域内的) ----
        all_indices = set(range(len(detections_np)))
        safe_indices = all_indices - risky_all_indices

        final_indices = sorted(safe_indices | purified_indices)

        # ---- 输出 ----
        purified_dets = detections_np[final_indices]

        purified_kpts = None
        if keypoints_obj is not None and hasattr(keypoints_obj, "data"):
            purified_kpts = type("Keypoints", (), {"data": keypoints_obj.data[final_indices]})()

        return purified_dets, purified_kpts

    def update(self, detections, keypoints=None):
        """
        最终的、基于“姿态优先”和“全局遮挡分析”的 update 函数。
        集成了先进的遮挡周期管理和后验ID交换修正逻辑
        """
        self.frame_id += 1

        # NEW: Debug prints for frames 840-846
        # if 840 <= self.frame_id <= 846:
        #     print(f"[DEBUG Frame {self.frame_id}] Starting update...")
        #     print(f"keypoints msg {keypoints}")


        for track in self.tracked_tracks + self.lost_tracks:
            track.predict()

        if False: # 你的开关
            active_tracks_for_check = [t for t in self.tracked_tracks if t.state == TrackState.TRACKED]
            detections, keypoints = self._purify_detections_v3(active_tracks_for_check, detections, keypoints, overlap_thresh=0.05)

            self.filtered_detections = detections
            self.filtered_keypoints = keypoints

        all_det_tracks = []
        calculated_lengths = self.calculateFishLenghtByKeypoints(keypoints)
        for i, det_data in enumerate(detections):
            length = calculated_lengths[i] if calculated_lengths and i < len(calculated_lengths) else None
            kpts = type('Keypoints', (), {'data': keypoints.data[i:i + 1]})() if keypoints and hasattr(keypoints,
                                                                                                       'data') and i < \
                                                                                 keypoints.data.shape[0] else None

            det_track = STrack(det_data[:4], det_data[4], det_data[5], det_data[6], length, kpts)
            det_track.obb = det_data[:5]  # Store OBB for occlusion analysis
            all_det_tracks.append(det_track)


            # NEW: Debug prints for detections (OBB and length)
            if 840 <= self.frame_id <= 846:
                # print(f"[DEBUG Frame {self.frame_id}] Detections ({len(all_det_tracks)}):")
                for idx, det in enumerate(all_det_tracks):
                    obb = det.obb if hasattr(det, 'obb') else [det.cxywh[0], det.cxywh[1], det.cxywh[2], det.cxywh[3],
                                                               det.angle]
                    length = det.length if hasattr(det, 'length') else (
                        det.current_calculated_length if hasattr(det, 'current_calculated_length') else None)
                    # print(
                    #     f"  Det {idx}: OBB (x={obb[0]:.2f}, y={obb[1]:.2f}, w={obb[2]:.2f}, h={obb[3]:.2f}, angle={obb[4]:.2f}), Length={length}")

            # NEW: Debug prints for current trackers (x,y,w,h,angle,length)
            if 840 <= self.frame_id <= 846:
                # print(
                #     f"[DEBUG Frame {self.frame_id}] Current Trackers ({len(self.tracked_tracks) + len(self.lost_tracks)}):")
                for idx, track in enumerate(self.tracked_tracks + self.lost_tracks):
                    x, y, w, h = track.cxywh if hasattr(track, 'cxywh') else [0, 0, 0, 0]  # Assuming cxywh attribute
                    angle = track.angle if hasattr(track, 'angle') else 0
                    length = track.get_length_for_matching() if hasattr(track, 'get_length_for_matching') else None
                    state = "Tracked" if track in self.tracked_tracks else "Lost"
                    # print(
                    #     f"  Tracker {idx} (ID={track.track_id}, State={state}): x={x:.2f}, y={y:.2f}, w={w:.2f}, h={h:.2f}, angle={angle:.2f}, Length={length}")












        # --- 步骤 2: 全局遮挡分析与智能分层 (YOUR EXISTING LOGIC) ---
        # This section is now slightly different. We already have the up/down status.
        # We will use it to create the layered lists.

        # Pre-filter noise
        candidate_dets = [t for t in all_det_tracks if t.score >= self.low_track_thresh]

        priority_dets = [t for t in candidate_dets if t.score >= self.track_thresh]
        secondary_dets = [t for t in candidate_dets if t.score < self.track_thresh]

        active_tracks = [t for t in self.tracked_tracks if t.state == TrackState.TRACKED]
        lost_stracks = [t for t in self.lost_tracks if t.state == TrackState.LOST]

        if 559 <= self.frame_id <= 700:
            # print(f"\n[DBG {self.frame_id}] --- INITIAL STATE ---")
            # print(
            #     f"active={len(active_tracks)} lost={len(lost_stracks)} gold={len(priority_dets)} silver={len(secondary_dets)}")
            for t in lost_stracks:
                fl = self.frame_id - t.end_frame
                # print(f"  LOST ID={t.track_id} pos=({t.cxywh[0]:.1f},{t.cxywh[1]:.1f}) "
                #       f"angle={t.angle:.3f} frames_lost={fl}")

        # Match 1: Active trackers vs Gold tier
        matches, u_track, u_detection = self._associate_detections_to_tracks(active_tracks, priority_dets,
                                                                             self.match_thresh)

        # 在这里插入
        # if 559 <= self.frame_id <= 700:
        #     print(f"\n[DBG {self.frame_id}] --- M1 (active vs gold) ---")
        #     print(f"matched={len(matches)} gold_left={len(u_detection)}")

        for itracked, idet in matches:
            track = active_tracks[itracked]
            det = priority_dets[idet]
            track.update(det, self.frame_id)

        # Match 2: Remaining active trackers vs Silver tier
        unmatched_active_tracks = [active_tracks[i] for i in u_track]
        matches_occ, u_track_occ, u_detection_occ = self._associate_detections_to_tracks(unmatched_active_tracks,
                                                                                         secondary_dets,
                                                                                         self.match_thresh * 0.9)

        # 在这里插入
        # if 559 <= self.frame_id <= 700:
        #     print(f"\n[DBG {self.frame_id}] --- M2 (rem_active vs silver) ---")
        #     print(f"matched={len(matches_occ)} silver_left={len(u_detection_occ)}")

        for itracked, idet in matches_occ:
            track = unmatched_active_tracks[itracked]
            det = secondary_dets[idet]
            track.update(det, self.frame_id)

        # Match 3: Lost trackers vs remaining Gold tier
        remaining_priority_dets = [priority_dets[i] for i in u_detection]

        # 在这里插入 "打印点 4"
        # if 559 <= self.frame_id <= 700:
        #     # print(f"\n[DBG {self.frame_id}] --- M3 (lost vs rem_gold) ---")
        #     # print(f"REC candidates (GOLD left) = {len(remaining_priority_dets)}")
        #     for j, det in enumerate(remaining_priority_dets):
        #         print(f"  cand {j}: x={det.cxywh[0]:.1f}, y={det.cxywh[1]:.1f}, "
        #               f"angle={det.angle:.3f}, score={det.score:.3f}, "
        #               f"len={getattr(det, 'current_calculated_length', None)}")


        matches_lost, u_lost, u_detection_rem = self._associate_detections_to_tracks(lost_stracks,
                                                                                     remaining_priority_dets, 0.3,
                                                                                     "recover")
        for ilost, idet in matches_lost:
            track = lost_stracks[ilost]
            det = remaining_priority_dets[idet]
            track.re_activate(det, self.frame_id)

        # --- Match 3b: Lost trackers vs remaining Silver tier (新增并修正) ---
        # 只对上一轮仍未恢复的 LOST 进行尝试
        unmatched_lost_tracks = [lost_stracks[i] for i in u_lost]
        # 只用“未被 active 吃掉的银层检测”
        remaining_secondary_dets = [secondary_dets[i] for i in u_detection_occ]

        if unmatched_lost_tracks and remaining_secondary_dets:
            # 使用一个稍低的阈值，但仍然走 recover 逻辑（包含 IoU gate）
            matches_lost_low, u_lost_low, u_detection_occ_rem_indices = self._associate_detections_to_tracks(
                unmatched_lost_tracks, remaining_secondary_dets, 0.3, "recover"
            )

            for ilost, idet in matches_lost_low:
                track = unmatched_lost_tracks[ilost]
                det = remaining_secondary_dets[idet]
                track.re_activate(det, self.frame_id)

            # 关键修正：更新未匹配的银层检测索引列表，避免被用于新建轨迹
            u_detection_occ = [u_detection_occ[i] for i in u_detection_occ_rem_indices]





        # Match 4: Remaining unmatched trackers vs Bronze tier
        final_unmatched_tracks = [unmatched_active_tracks[i] for i in u_track_occ]
        matches_low, u_track_final, _ = self._associate_detections_to_tracks(final_unmatched_tracks, secondary_dets,
                                                                             0.5)
        for itracked, idet in matches_low:
            track = final_unmatched_tracks[itracked]
            det = secondary_dets[idet]
            track.update(det, self.frame_id)

        # --- 步骤 4: 状态更新和收尾 (YOUR EXISTING LOGIC) ---
        # Your original logic here is good.
        refind_tracks = [t for t in self.lost_tracks if t.state == TrackState.TRACKED]

        for i in u_track_final:
            track = final_unmatched_tracks[i]
            track.mark_lost()

        lost_stracks_final = [t for t in self.tracked_tracks if t.state == TrackState.LOST]

        # Create new tracks
        new_track_candidates = [remaining_priority_dets[i] for i in u_detection_rem]
        # Also consider unmatched silver and bronze tier detections for new tracks
        unmatched_occluded = [secondary_dets[i] for i in u_detection_occ]
        new_track_candidates.extend(unmatched_occluded)

        for det in new_track_candidates:
            det.activate(self.frame_id, self.id_limit)

        # Clean up and update lists
        self.tracked_tracks = [t for t in self.tracked_tracks if t.state == TrackState.TRACKED]
        self.tracked_tracks.extend(refind_tracks)
        self.tracked_tracks.extend(new_track_candidates)

        self.lost_tracks = [t for t in self.lost_tracks if t.state == TrackState.LOST]
        self.lost_tracks.extend(lost_stracks_final)

        removed_tracks = [t for t in self.lost_tracks if self.frame_id - t.end_frame > self.max_time_lost]
        for t in removed_tracks: t.mark_removed()
        self.removed_tracks.extend(removed_tracks)

        self.tracked_tracks = [t for t in self.tracked_tracks if t.state != TrackState.REMOVED]
        self.lost_tracks = [t for t in self.lost_tracks if t.state != TrackState.REMOVED]

        # ### MODIFIED ### - The final 'is_occluded' flag is now handled by our more robust cycle management
        # Your old logic for setting is_occluded can be removed or commented out, as our
        # current_occlusion_status ('up', 'down', 'Normal') is a more detailed replacement.

        # for track in self.tracked_tracks: track.is_occluded = False

        # if 1078 <= self.frame_id <= 1120:
        #     print("===============obb lost_tracks===============")
        #     for track in self.lost_tracks:
        #
        #         print("lost_tracks:")
        #         print(f"[{track.cxywh}, {track.angle}, {track.score}, {track.track_id}]")


            # print(f"[DEBUG Frame {self.frame_id}] Update completed.")

        # 在方法结束前添加
        if hasattr(self, 'log_file') and self.frame_id > 185:
            self.log_file.close()
            delattr(self, 'log_file')
            # print("匹配日志记录完成")

        return [t for t in self.tracked_tracks if t.is_activated]

    def calculate_physical_angle_similarity(self, angle1, angle2):
        """计算考虑物理意义的角度相似度"""
        # 将角度标准化到[0, 2π)
        angle1 = angle1 % (2 * np.pi)
        angle2 = angle2 % (2 * np.pi)

        # 计算直接差异和循环差异
        direct_diff = abs(angle1 - angle2)
        cycle_diff = 2 * np.pi - direct_diff

        # 取较小值
        min_diff = min(direct_diff, cycle_diff)

        # 考虑矩形的对称性（旋转180度是等效的）
        pi_diff = abs(min_diff - np.pi)
        min_diff = min(min_diff, pi_diff)

        # 转换为相似度分数
        return 1.0 - min(1.0, min_diff / (np.pi / 2))  # 45度以内视为高相似度

    def _associate_detections_to_tracks(self, tracks, detections, threshold, association_type="normal"):
        """
        关联检测与轨迹 - 修改长度处理逻辑
        Args:
            tracks: 轨迹列表
            detections: 检测结果列表
            threshold: IOU阈值
            association_type: 关联类型，可选值：normal、recover（恢复丢失轨迹时）
        """
        if len(tracks) == 0 or len(detections) == 0:
            return [], list(range(len(tracks))), list(range(len(detections)))

        # 记录匹配前的状态
        self.add_matching_log(self.frame_id, tracks, detections,
                              None, None, None, None, [], f"{association_type}_start")

        # 检查是否有关键点少于6个的轨迹（触发条件）
        has_incomplete_tracks = any(self._count_valid_keypoints_from_data(track.keypoints) < 6 for track in tracks)

        all_matches = []
        unmatched_tracks = list(range(len(tracks)))
        unmatched_detections = list(range(len(detections)))

        # 如果触发条件满足，先进行6关键点优先匹配
        if has_incomplete_tracks:
            # print("检测到不完整轨迹，启动6关键点优先匹配")

            # 找到6关键点的索引
            tracks_6kp_idx = [i for i in range(len(tracks))
                              if self._count_valid_keypoints_from_data(tracks[i].keypoints) == 6]
            detections_6kp_idx = [j for j in range(len(detections))
                                  if self._count_valid_keypoints_from_data(detections[j].keypoints) == 6]

            # 如果都有6关键点的，进行优先匹配
            if tracks_6kp_idx and detections_6kp_idx:
                # 计算IoU矩阵
                priority_iou = np.zeros((len(tracks_6kp_idx), len(detections_6kp_idx)), dtype=np.float32)
                for i, t_idx in enumerate(tracks_6kp_idx):
                    for j, d_idx in enumerate(detections_6kp_idx):
                        priority_iou[i, j] = calculate_rotated_iou(tracks[t_idx], detections[d_idx])

                # 匈牙利算法匹配
                row_indices, col_indices = linear_sum_assignment(-priority_iou)
                for row, col in zip(row_indices, col_indices):
                    if priority_iou[row, col] >= threshold:
                        t_idx = tracks_6kp_idx[row]
                        d_idx = detections_6kp_idx[col]
                        all_matches.append((t_idx, d_idx))
                        unmatched_tracks.remove(t_idx)
                        unmatched_detections.remove(d_idx)

        # 对剩余的进行正常匹配（原来的逻辑）
        if unmatched_tracks and unmatched_detections:
            remaining_tracks = [tracks[i] for i in unmatched_tracks]
            remaining_detections = [detections[i] for i in unmatched_detections]

            second_threshold = threshold * 0.5
            iou_matrix = np.zeros((len(remaining_tracks), len(remaining_detections)), dtype=np.float32)
            angle_similarity = np.zeros((len(remaining_tracks), len(remaining_detections)), dtype=np.float32)
            length_similarity = np.zeros((len(remaining_tracks), len(remaining_detections)), dtype=np.float32)

            # 计算相似度矩阵
            for i, track in enumerate(remaining_tracks):
                for j, det in enumerate(remaining_detections):
                    # 计算IoU
                    iou_matrix[i, j] = calculate_rotated_iou(track, det)
                    # 计算角度相似度
                    angle_similarity[i, j] = self.calculate_physical_angle_similarity(track.angle, det.angle)


                    # <<< 在这里插入打印 >>>
                    if 559 <= self.frame_id <= 700 and association_type == "recover":
                        if track.track_id == 2: # 只看我们关心的 tracker 2
                            # print(f"\n[DBG {self.frame_id}] --- Angle Check for trID=2 ---")
                            # print(f"  Track Angle (from get_state): {track.angle:.4f}")
                            # print(f"  Det Angle (from detection):   {det.angle:.4f}")
                            # 暂时在这里手动调用一次，看看结果
                            temp_sim = self.calculate_physical_angle_similarity(track.angle, det.angle)
                            # print(f"  Calculated Angle Similarity:  {temp_sim:.4f}")

                    # 修改长度相似度计算逻辑 - 使用参考长度
                    track_reference_length = track.get_length_for_matching()  # 获取参考长度或当前长度
                    det_calculated_length = getattr(det, 'current_calculated_length', None)

                    # 向后兼容：如果没有current_calculated_length，尝试使用length
                    if det_calculated_length is None:
                        det_calculated_length = getattr(det, 'length', None)

                    if (track_reference_length is not None and
                            det_calculated_length is not None and
                            track_reference_length > 0 and
                            det_calculated_length > 0):

                        # 使用参考长度进行比较，允许一定的姿态变形
                        length_ratio = min(track_reference_length, det_calculated_length) / max(track_reference_length,
                                                                                                det_calculated_length)

                        # 根据轨迹的姿态质量和关联类型调整长度匹配阈值
                        if hasattr(track, 'pose_quality_score') and track.pose_quality_score < 0.8:
                            # 如果轨迹姿态质量不好，放宽长度匹配阈值
                            length_threshold = 0.4
                        elif association_type == "recover":
                            # 恢复丢失轨迹时，根据丢失时间调整阈值
                            if hasattr(track, 'is_occluded') and track.is_occluded:
                                length_threshold = 0.3  # 被遮挡的轨迹放宽阈值
                            else:
                                length_threshold = 0.25
                        else:
                            # 正常匹配
                            length_threshold = 0.2

                        # 计算长度相似度
                        if length_ratio >= (1 - length_threshold):
                            length_similarity[i, j] = length_ratio
                        else:
                            # 长度差异太大时，给予较低的相似度
                            length_similarity[i, j] = max(0.1, length_ratio * 0.5)

                    else:
                        # 缺少长度信息时的处理
                        if association_type == "recover":
                            length_similarity[i, j] = 0.1  # 恢复时给予中等相似度
                        else:
                            length_similarity[i, j] = 0.1  # 正常匹配时给予较低相似度

            # 根据关联类型调整权重
            if association_type == "recover":
                # 对于恢复类型，需要检查每个轨迹的丢失时间
                iou_weight = 0.1
                angle_weight = 0.3
                length_weight = 0.6
            else:
                iou_weight = 0.5
                angle_weight = 0.4
                length_weight = 0.1

            # 组合相似度矩阵
            combined_matrix = np.zeros((len(remaining_tracks), len(remaining_detections)), dtype=np.float32)

            for i, track in enumerate(remaining_tracks):
                # 如果是恢复模式，根据丢失时间调整权重
                if association_type == "recover":
                    lost_frames = self.frame_id - track.end_frame
                    for j, det in enumerate(remaining_detections):
                        has_reliable_length = getattr(det, 'current_calculated_length', None) is not None
                        # 使用轨迹特定的权重
                        if lost_frames <= 1:
                            # 刚丢失或当前帧丢失：接近正常匹配的权重
                            track_iou_weight = 0.5
                            track_angle_weight = 0.4
                            track_length_weight = 0.1
                        elif lost_frames < 10:
                            # 短期丢失（2-9帧）：平衡权重
                            track_iou_weight = 0.4
                            track_angle_weight = 0.4
                            track_length_weight = 0.2

                        elif lost_frames < 60 and lost_frames>=10:
                            # 短期丢失（2-9帧）：平衡权重
                            track_iou_weight = 0.4
                            track_angle_weight = 0.4
                            track_length_weight = 0.2
                        else:
                            if has_reliable_length:
                                # 长期丢失（≥10帧）：依赖长度和角度
                                track_iou_weight = 0.1
                                track_angle_weight = 0.3
                                track_length_weight = 0.6
                            else:
                                track_iou_weight = 0.4
                                track_angle_weight = 0.4
                                track_length_weight = 0.2


                        combined_matrix[i, j] = (
                                iou_matrix[i, j] * track_iou_weight +
                                angle_similarity[i, j] * track_angle_weight +
                                length_similarity[i, j] * track_length_weight
                        )
                else:
                    # 正常匹配：原有权重
                    track_iou_weight = iou_weight
                    track_angle_weight = angle_weight
                    track_length_weight = length_weight

                    for j, det in enumerate(remaining_detections):
                        # 使用轨迹特定的权重
                        combined_matrix[i, j] = (
                                iou_matrix[i, j] * track_iou_weight +
                                angle_similarity[i, j] * track_angle_weight +
                                length_similarity[i, j] * track_length_weight
                        )

            if association_type == "recover":
                # 按轨迹设置 IoU gate：长丢失(>=100帧)则放宽为0
                gate_mat = np.full_like(iou_matrix, self.recover_iou_gate, dtype=np.float32)
                for i, tr in enumerate(remaining_tracks):
                    frames_lost_i = self.frame_id - tr.end_frame
                    if frames_lost_i >= self.long_lost_frames:
                        gate_mat[i, :] = 0.0  # 长时间丢失：不阻拦 IoU==0 的候选

                invalid = (iou_matrix < gate_mat)
                combined_matrix[invalid] = -1e6  # 匈牙利不会选到这些

            # NEW: Debug print for combined_matrix (only for target frames)
            # if 840 <= self.frame_id <= 846:
            #     print(
            #         f"[DEBUG Frame {self.frame_id}] Combined Matrix (Type={association_type}, Shape={combined_matrix.shape}):")
            #     print(combined_matrix)  # Prints the full NumPy array for analysis

            self.add_matching_log(self.frame_id, remaining_tracks, remaining_detections,
                                  iou_matrix, angle_similarity, length_similarity,
                                  combined_matrix, [], association_type)

            # 匈牙利算法匹配
            row_indices, col_indices = linear_sum_assignment(-combined_matrix)

            first_round_matches = []
            first_round_unmatched_tracks = list(range(len(remaining_tracks)))
            first_round_unmatched_detections = list(range(len(remaining_detections)))

            for row, col in zip(row_indices, col_indices):
                if association_type == "recover":
                    similarity_score = combined_matrix[row, col]
                    is_occluded = hasattr(remaining_tracks[row], 'is_occluded') and remaining_tracks[row].is_occluded
                    frames_lost = self.frame_id - remaining_tracks[row].end_frame


                    # <<< 打印点 6: Recover 尝试 >>>
                    if 559 <= self.frame_id <= 700:
                        tr = remaining_tracks[row]; det = remaining_detections[col]
                        gate_val = self.recover_iou_gate if frames_lost < self.long_lost_frames else 0.0
                        # print(f"  [DBG {self.frame_id}] REC try trID={tr.track_id}, frames_lost={frames_lost}, "
                        #       f"IoU={iou_matrix[row, col]:.3f} (gate={gate_val:.2f}), "
                        #       f"comb={similarity_score:.3f}, det_score={getattr(det,'score',None)}")

                    # 短/中期丢失：仍要求 IoU ≥ recover_iou_gate
                    if frames_lost < self.long_lost_frames:
                        if iou_matrix[row, col] <= self.recover_iou_gate:
                            continue

                    # 根据丢失时间和遮挡状态调整最小阈值
                    if is_occluded or frames_lost > 15:
                        min_thresh = 0.25
                    elif frames_lost > 5:
                        min_thresh = 0.3
                    else:
                        min_thresh = 0.35

                    if similarity_score >= min_thresh:
                        orig_t_idx = unmatched_tracks[row]
                        orig_d_idx = unmatched_detections[col]
                        all_matches.append((orig_t_idx, orig_d_idx))
                        first_round_matches.append((row, col))
                        first_round_unmatched_tracks.remove(row)
                        first_round_unmatched_detections.remove(col)
                        # <<< 打印点 7: Recover 接受 >>>
                        if 559 <= self.frame_id <= 700:
                            tr = remaining_tracks[row]
                            # print(
                            #     f"    [DBG {self.frame_id}] REC acc trID={tr.track_id} (comb={similarity_score:.3f} >= minT={min_thresh:.3f})")
                else:
                    if iou_matrix[row, col] >= threshold:
                        orig_t_idx = unmatched_tracks[row]
                        orig_d_idx = unmatched_detections[col]
                        all_matches.append((orig_t_idx, orig_d_idx))
                        first_round_matches.append((row, col))
                        first_round_unmatched_tracks.remove(row)
                        first_round_unmatched_detections.remove(col)

                        # <<< 打印点 8: Normal 接受 >>>
                        if 559 <= self.frame_id <= 700:
                            tr = remaining_tracks[row];
                            det = remaining_detections[col]
                            # print(f"  [DBG {self.frame_id}] NORM acc trID={tr.track_id} "
                            #       f"IoU={iou_matrix[row, col]:.3f} > thr={threshold:.2f}, "
                            #       f"det_score={getattr(det, 'score', None)}")

            # 在这里添加日志记录 - 第一轮匹配结果
            self.add_matching_log(self.frame_id, remaining_tracks, remaining_detections,
                                  iou_matrix, angle_similarity, length_similarity,
                                  combined_matrix, first_round_matches, f"{association_type}_result")

            # 在这里插入 "打印点 9"
            if association_type == "recover" and 559 <= self.frame_id <= 700 and len(first_round_matches) == 0:
                # print(f"  [DBG {self.frame_id}] REC round 1 no matches. Best options:")
                for i, tr in enumerate(remaining_tracks):
                    if len(remaining_detections) == 0:
                        # print(f"    [DBG {self.frame_id}] REC no detections for LOST ID={tr.track_id}")
                        continue
                    j = int(np.argmax(combined_matrix[i]))
                    # print(f"    [DBG {self.frame_id}] REC best for trID={tr.track_id}: "
                    #       f"IoU={iou_matrix[i, j]:.3f}, ang={angle_similarity[i, j]:.3f}, "
                    #       f"len={length_similarity[i, j]:.3f}, comb_best={combined_matrix[i, j]:.3f}")

            # 第二轮匹配，使用更低的阈值（保持原有逻辑框架）
            if threshold > 0.3 and len(first_round_unmatched_tracks) > 0 and len(first_round_unmatched_detections) > 0:
                iou_matrix2 = np.zeros((len(first_round_unmatched_tracks), len(first_round_unmatched_detections)),
                                       dtype=np.float32)
                angle_similarity2 = np.zeros((len(first_round_unmatched_tracks), len(first_round_unmatched_detections)),
                                             dtype=np.float32)

                for i, t_idx in enumerate(first_round_unmatched_tracks):
                    track = remaining_tracks[t_idx]
                    for j, d_idx in enumerate(first_round_unmatched_detections):
                        det = remaining_detections[d_idx]
                        iou_matrix2[i, j] = calculate_rotated_iou(track, det)

                        # 计算角度相似度
                        angle_diff = abs(track.angle - det.angle)
                        angle_diff = min(angle_diff, 2 * np.pi - angle_diff)
                        angle_similarity2[i, j] = 1.0 - min(1.0, angle_diff / np.pi)

                # 综合考虑IoU和角度相似度
                combined_matrix2 = iou_matrix2 * 0.7 + angle_similarity2 * 0.3

                # NEW: Debug print for combined_matrix2
                # if 840 <= self.frame_id <= 846:
                #     print(
                #         f"[DEBUG Frame {self.frame_id}] Combined Matrix 2 (Second Round, Type={association_type}, Shape={combined_matrix2.shape}):")
                #     print(combined_matrix2)

                # 使用综合矩阵进行匹配
                row_indices2, col_indices2 = linear_sum_assignment(-combined_matrix2)

                # 收集第二轮匹配
                for row, col in zip(row_indices2, col_indices2):
                    if iou_matrix2[row, col] >= second_threshold:
                        t_idx = first_round_unmatched_tracks[row]
                        d_idx = first_round_unmatched_detections[col]
                        orig_t_idx = unmatched_tracks[t_idx]
                        orig_d_idx = unmatched_detections[d_idx]
                        all_matches.append((orig_t_idx, orig_d_idx))

            # 更新最终未匹配列表
            matched_t_indices = [match[0] for match in all_matches]
            matched_d_indices = [match[1] for match in all_matches]

            final_unmatched_tracks = [i for i in range(len(tracks)) if i not in matched_t_indices]
            final_unmatched_detections = [i for i in range(len(detections)) if i not in matched_d_indices]
        else:
            final_unmatched_tracks = unmatched_tracks
            final_unmatched_detections = unmatched_detections

        return all_matches, final_unmatched_tracks, final_unmatched_detections





