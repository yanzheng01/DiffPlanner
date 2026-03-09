import torch
import numpy as np

USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device("cuda" if USE_CUDA else "cpu")
ENV_IP = '0.0.0.0'
ENV_PORT = 41451

# R_MODEL_PATH = 'decoder_weights_fov120_100_20260109.pt'  # 渲染器模型路径
R_MODEL_PATH = 'weights/render/decoder_weights_fov78_72_ANH_20260110.pt'  # 渲染器模型路径
# R_MODEL_PATH = 'weights/render/decoder_weights_fov120_100_20260107_best.pt'
P_DEPTH_SCALE = 100  # 策略模型深度缩放
R_DEPTH_SCALE = 72 # 渲染器深度缩放
ODOM_FLAG = True # 是否使用里程计信息
USE_DEPTH = False  # 是否使用深度图
if ODOM_FLAG:
    # P_MODEL_PATH = 'weights/controller/checkpoint0009_use_odom_use_v_pred.pth'
    P_MODEL_PATH = 'weights/controller/checkpoint0004.pth'
elif USE_DEPTH:
    P_MODEL_PATH = 'weights/controller/checkpoint0006_no_odom_use_depth.pth'
else:
    P_MODEL_PATH = 'weights/controller/checkpoint0009_no_odom_use_dispar.pth'
TARGET_SPEED = 3 # 目标速度(m/s)

HOVER_THR = 0.63 # 悬停油门基准值
MARGIN = 0.1
SMOOTHNESS = 0.1  # 轨迹平滑参数
CLOCK_SPEED = 1
HZ = 50
SIM_CLOCK_SPEED = 1

scal_p = 2
start_p = np.random.randint(-100, 100, size=3) * scal_p
end_p = np.random.randint(-100, 100, size=3) * scal_p
start_p[2] = -3
end_p[2] = -3
start_p = list(start_p)
end_p = list(end_p)
start_p = [0, 0, -3]
end_p = [200, 200, -3]

WP = [start_p, end_p]  # 默认航路点