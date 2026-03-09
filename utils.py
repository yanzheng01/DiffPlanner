import torch
import torch.nn.functional as F
import torch.optim as optim
import subprocess # 子进程管理
from time import sleep, time
import numpy as np
from cfg import *


class Rate:
    """精确频率控制器，用于维持固定循环频率"""
    def __init__(self, hz) -> None:
        self.hz = hz
        self.t0 = time()

    def sleep(self):
        """等待至下一个周期"""
        while True:
            to_sleep = 1 / self.hz - time() + self.t0
            if to_sleep < 0.01:
                break
            sleep(to_sleep)
        self.t0 += max(1 / self.hz, 0.5 / self.hz - to_sleep)

def quaternion_to_matrix(quaternions: torch.Tensor) -> torch.Tensor:
    """
    From: https://github.com/facebookresearch/pytorch3d/blob/main/pytorch3d/transforms/rotation_conversions.py
    Convert rotations given as quaternions to rotation matrices.
    Args:
        quaternions: quaternions with real part first,
            as tensor of shape (..., 4).
    Returns:
        Rotation matrices as tensor of shape (..., 3, 3).

    四元数转旋转矩阵
    参数:
        quaternions: 四元数张量，形状(..., 4)，实部在前
    返回:
        旋转矩阵张量，形状(..., 3, 3)
    参考: PyTorch3D转换实现
    """
    # 解包四元数分量
    r, i, j, k = torch.unbind(quaternions, -1)
    # pyre-fixme[58]: `/` is not supported for operand types `float` and `Tensor`.
    # 计算归一化系数
    two_s = 2.0 / (quaternions * quaternions).sum(-1)
    # 构建旋转矩阵元素
    o = torch.stack(
        (
            1 - two_s * (j * j + k * k),
            two_s * (i * j - k * r),
            two_s * (i * k + j * r),
            two_s * (i * j + k * r),
            1 - two_s * (i * i + k * k),
            two_s * (j * k - i * r),
            two_s * (i * k - j * r),
            two_s * (j * k + i * r),
            1 - two_s * (i * i + j * j),
        ),
        -1,
    )
    return o.reshape(quaternions.shape[:-1] + (3, 3))

def gray_to_rgb(x):
    x = x.squeeze().cpu().numpy()
    x = np.expand_dims(x, axis=-1).repeat(3, axis=-1)
    return x


