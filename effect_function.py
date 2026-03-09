import torch
import torch.nn.functional as F

def calculate_collision_effect(depth_map: torch.Tensor, 
                               camera_velocity: torch.Tensor, 
                               HFOV_deg: float = 120.0, 
                               margin: float = 10.0) -> torch.Tensor:
    """
    计算批量像素的碰撞效应值，输入输出均为PyTorch张量（支持GPU）
    
    参数：
        depth_map: 深度图张量，形状 (B, 1, H, W)，值为DepthPerspective原始深度（米）
        camera_velocity: 相机速度张量，形状 (B, 3)，每行=[v0(前), v1(右), v2(下)]（m/s）
        HFOV_deg: 相机水平视场角（度），默认120°
        margin: 碰撞阈值（米），默认10米
    
    返回：
        collision_effect: 碰撞效应张量，形状 (B, 1, H, W)，值为softplus激活后的非负数
    """
    # 1. 自动提取批量大小、图像尺寸（无需手动传H/W）
    B, _, H, W = depth_map.shape
    
    # 2. 预计算基础参数（弧度转换、垂直视场角、图像中心）
    HFOV_rad = torch.deg2rad(torch.tensor(HFOV_deg, dtype=torch.float32, device=depth_map.device))
    VFOV_rad = 2 * torch.atan((H/W) * torch.tan(HFOV_rad / 2))
    VFOV_deg = torch.rad2deg(VFOV_rad).item()
    C_x = torch.tensor((W-1)/2, dtype=torch.float32, device=depth_map.device)
    C_y = torch.tensor((H-1)/2, dtype=torch.float32, device=depth_map.device)
    
    # 3. 生成像素网格（适配批量+设备）
    x_coords = torch.linspace(0, W-1, W, dtype=torch.float32, device=depth_map.device)
    y_coords = torch.linspace(0, H-1, H, dtype=torch.float32, device=depth_map.device)
    x_grid, y_grid = torch.meshgrid(x_coords, y_coords, indexing="xy")
    # 扩展为批量格式 (B,1,H,W)
    x_grid = x_grid.unsqueeze(0).unsqueeze(0).repeat(B, 1, 1, 1)
    y_grid = y_grid.unsqueeze(0).unsqueeze(0).repeat(B, 1, 1, 1)
    C_x = C_x.unsqueeze(0).unsqueeze(0).unsqueeze(0).repeat(B, 1, 1, 1)
    C_y = C_y.unsqueeze(0).unsqueeze(0).unsqueeze(0).repeat(B, 1, 1, 1)
    
    # 4. 计算像素偏离角度（弧度）
    dx = x_grid - C_x
    dy = y_grid - C_y
    theta_x = dx * (HFOV_deg / (W-1))
    theta_y = dy * (VFOV_deg / (H-1))
    theta_x_rad = torch.deg2rad(theta_x)
    theta_y_rad = torch.deg2rad(theta_y)
    
    # 5. 计算像素方向单位向量 (B,3,H,W)
    u_x = torch.cos(theta_y_rad) * torch.cos(theta_x_rad)
    u_y = torch.cos(theta_y_rad) * torch.sin(theta_x_rad)
    u_z = torch.sin(theta_y_rad)
    dir_vec = torch.cat([u_x, u_y, u_z], dim=1)
    
    # 6. 计算速度分量 (B,1,H,W)
    vel_expanded = camera_velocity.unsqueeze(-1).unsqueeze(-1)  # (B,3,1,1)
    vel_comp = torch.sum(vel_expanded * dir_vec, dim=1, keepdim=True)
    
    # 7. 计算碰撞效应（核心）
    diff = margin - depth_map
    intermediate = diff * vel_comp
    collision_effect = F.softplus(intermediate)
    
    return collision_effect

def calculate_velocity_compliance(camera_velocity: torch.Tensor,
                                  target_v: torch.Tensor,
                                  eps: float = 1e-6) -> torch.Tensor:
    """
    计算批量相机速度与目标速度的符合性效应（偏离越大，效应值越膨胀）
    
    参数：
        camera_velocity: 相机速度张量，形状 (B, 3)，每行=[v0(前), v1(右), v2(下)]（m/s）
        target_v: 目标速度张量，形状 (B, 3)，每行=[v0_target, v1_target, v2_target]（m/s）
        eps: 极小值，用于避免除以0错误，默认1e-6
    
    返回：
        compliance_effect: 速度符合性效应张量，形状 (B, 3)，值为softplus激活后的非负数（越大越不符合）
    """
    # 1. 处理相机速度为0的情况（避免除以0）
    # 优化：创建和原张量形状一致的eps张量，避免隐式广播风险
    eps_tensor = torch.full_like(camera_velocity, eps, device=camera_velocity.device)
    cam_vel_safe = torch.where(camera_velocity == 0, eps_tensor, camera_velocity)
    
    # 2. 逐分量计算目标速度/相机速度
    ratio = target_v / cam_vel_safe
    
    # 3. 处理极端值（inf/nan），替换为大值（1e3）体现“完全不符合”
    ratio = torch.nan_to_num(ratio, nan=1e3, posinf=1e3, neginf=1e3)
    
    # 4. softplus激活得到符合性效应（偏离越大，值越膨胀）
    compliance_effect = F.softplus(ratio)
    
    return compliance_effect

# ------------------------------
# 函数使用示例（极简测试）
# ------------------------------
# if __name__ == "__main__":
#     # 1. 构造测试输入
#     B, H, W = 2, 12, 16
#     # 模拟深度图 (B,1,H,W)：中心5米，边缘15米
#     depth_map = torch.ones((B,1,H,W)) * 15.0
#     depth_map[:, :, H//2-2:H//2+3, W//2-2:W//2+3] = 5.0
#     # 相机速度 (B,3)
#     camera_velocity = torch.tensor([[5.0,2.0,1.0], [3.0,-1.0,0.5]])
    
#     # 2. 调用函数计算碰撞效应
#     effect = calculate_collision_effect(depth_map, camera_velocity)
    
#     # 3. 验证输出形状
#     print(f"输入深度图形状：{depth_map.shape}")
#     print(f"输入速度形状：{camera_velocity.shape}")
#     print(f"输出碰撞效应形状：{effect.shape}")  # 应输出 (2,1,12,16)
#     print(f"中心像素效应值（批次0）：{effect[0,0,H//2,W//2]:.2f}")  # 应≈120.79

# ------------------------------
# 函数使用示例（极简测试）
# ------------------------------
if __name__ == "__main__":
    # 1. 构造测试输入（批量大小B=2）
    camera_velocity = torch.tensor([[5.0, 2.0, 1.0],   # 批次0：速度接近目标
                                    [1.0, 0.0, 0.5]])  # 批次1：v1=0（需处理）
    target_v = torch.tensor([[5.0, 2.0, 1.0],          # 批次0：目标速度与相机速度一致
                             [10.0, 5.0, 0.5]])        # 批次1：v0偏离大，v1目标5（相机v1=0）
    
    # 2. 调用函数计算符合性效应
    compliance = calculate_velocity_compliance(camera_velocity, target_v)
    
    # 3. 验证结果（修复round的参数传递方式）
    print(f"相机速度：\n{camera_velocity}")
    print(f"目标速度：\n{target_v}")
    print(f"速度符合性效应（越大越不符合）：\n{compliance.round(decimals=2)}")