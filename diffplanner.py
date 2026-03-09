import torch
import torch.nn.functional as F
import torch.optim as optim
from cfg import *

def calculate_u(depth_map_shape, HFOV_deg: float = 120):
    """
    计算相机像素方向向量
    """
    B, _, H, W = depth_map_shape
    device = DEVICE
    
    HFOV_rad = torch.deg2rad(torch.tensor(HFOV_deg, dtype=torch.float32, device=device))
    VFOV_rad = 2 * torch.atan((H/W) * torch.tan(HFOV_rad / 2))
    VFOV_deg = torch.rad2deg(VFOV_rad).item()
    C_x = torch.tensor((W-1)/2, dtype=torch.float32, device=device)
    C_y = torch.tensor((H-1)/2, dtype=torch.float32, device=device)
    
    x_coords = torch.linspace(0, W-1, W, dtype=torch.float32, device=device)
    y_coords = torch.linspace(0, H-1, H, dtype=torch.float32, device=device)
    x_grid, y_grid = torch.meshgrid(x_coords, y_coords, indexing="xy")
    x_grid = x_grid.unsqueeze(0).unsqueeze(0).repeat(B, 1, 1, 1)
    y_grid = y_grid.unsqueeze(0).unsqueeze(0).repeat(B, 1, 1, 1)
    C_x = C_x.unsqueeze(0).unsqueeze(0).unsqueeze(0).repeat(B, 1, 1, 1)
    C_y = C_y.unsqueeze(0).unsqueeze(0).unsqueeze(0).repeat(B, 1, 1, 1)
    
    dx = x_grid - C_x
    dy = y_grid - C_y
    theta_x = dx * (HFOV_deg / (W-1))
    theta_y = dy * (VFOV_deg / (H-1))
    theta_x_rad = torch.deg2rad(theta_x)
    theta_y_rad = torch.deg2rad(theta_y)
    
    u_x = torch.cos(theta_y_rad) * torch.cos(theta_x_rad)
    u_y = torch.cos(theta_y_rad) * torch.sin(theta_x_rad)
    u_z = torch.sin(theta_y_rad)
    return torch.cat([u_x, u_y, u_z], dim=1)


def calculate_collision_effect_softplus(v:torch.Tensor, 
                                        u:torch.Tensor, 
                                        depth_map:torch.Tensor, 
                                        margin:float = 10.0)-> torch.Tensor:
    """
    碰撞效应（线性输出 + softplus激活）
    返回：碰撞效应(B,1,H,W)（非负、平滑）
    """
    vel_expanded = v.unsqueeze(-1).unsqueeze(-1)
    vel_comp = torch.sum(vel_expanded * u, dim=1, keepdim=True)
    diff = margin - depth_map
    collision_linear = diff * vel_comp
    collision_effect = F.softplus(collision_linear)
    return collision_effect

def calculate_velocity_compliance_softplus(v: torch.Tensor,
                                           target_v: torch.Tensor,
                                           eps: float = 1e-6) -> torch.Tensor:
    """
    速度符合性效应（相对误差平方项 + softplus激活）
    返回：符合性效应均值 (B,1)（非负、平滑）
    """
    # 使用与输入张量相同的设备，而不是固定的DEVICE
    eps_tensor = torch.full_like(target_v, eps)
    relative_error = (v - target_v) / (target_v + eps_tensor)
    compliance_linear = (relative_error ** 2).mean(dim=1, keepdim=True)
    compliance_effect = F.softplus(compliance_linear)
    compliance_effect = torch.clamp(compliance_effect, max=10.0)
    return compliance_effect

def calculate_combined_effects_softplus(depth_map: torch.Tensor,
                                        v: torch.Tensor,
                                        u: torch.Tensor,
                                        target_v: torch.Tensor,
                                        margin: float = 1,
                                        eps: float = 1e-6,
                                        compliance_weight: float = 0.1) -> torch.Tensor:
    """
    Softplus版联合效应（碰撞+符合性，均为softplus激活）
    返回：标量（全局平均效应，用于优化/导数计算）
    """
    collision_effect = calculate_collision_effect_softplus(v, u, depth_map, margin)
    collision_avg = collision_effect.mean()
    compliance_effect = calculate_velocity_compliance_softplus(v, target_v, eps)
    compliance_avg = compliance_effect.mean()
    total_effect = collision_avg + compliance_weight * compliance_avg
    return total_effect

def numerical_gradient_forward_diff(depth_map: torch.Tensor,
                                    v: torch.Tensor,
                                    u: torch.Tensor,  # 添加缺失的u参数
                                    target_v: torch.Tensor,
                                    h: float = 1e-4,  # 前向差分推荐h=1e-4
                                    compliance_weight: float = 0.1,
                                    eps:float = 1e-6) -> torch.Tensor:
    """
    前向差分法
    """
    B = v.shape[0]
    grad = torch.zeros_like(v)
    # 禁用梯度计算，仅做数值计算
    with torch.no_grad():
        # 1. 计算原始联合效应值 f(v)
        f_original = calculate_combined_effects_softplus(depth_map, v, u, target_v, margin, eps, compliance_weight).item()
        
        # 2. 遍历每个批次、每个速度分量
        for b in range(B):
            for i in range(3):  # i=0:v0, i=1:v1, i=2:v2
                # 保存原始速度值
                v_original = v[b, i].item()
                # 正向扰动：v + h
                v[b, i] = v_original + h
                # 计算扰动后的效应值 f(v+h)
                f_plus = calculate_combined_effects_softplus(depth_map, v, u, target_v, compliance_weight=compliance_weight).item()
                # 前向差分计算梯度
                grad[b, i] = (f_plus - f_original) / h
                # 恢复原始速度值（避免修改原张量）
                v[b, i] = v_original
    return grad

def numerical_gradient_central_diff(depth_map: torch.Tensor,
                                    v: torch.Tensor,
                                    u: torch.Tensor,
                                    target_v: torch.Tensor,
                                    h: float = 1e-5,  # 中心差分推荐h=1e-5
                                    compliance_weight: float = 0.1,
                                    eps: float = 1e-6) -> torch.Tensor:
    """
    中心差分法
    """
    B = v.shape[0]
    grad = torch.zeros_like(v)
    # 禁用梯度计算，仅做数值计算
    with torch.no_grad():
        # 遍历每个批次、每个速度分量
        for b in range(B):
            for i in range(3):  # i=0:v0, i=1:v1, i=2:v2
                # 保存原始速度值
                v_original = v[b, i].item()
                
                # 正向扰动：v + h
                v[b, i] = v_original + h
                f_plus = calculate_combined_effects_softplus(depth_map, v, u, target_v, compliance_weight=compliance_weight).item()
                
                # 反向扰动：v - h
                v[b, i] = v_original - h
                f_minus = calculate_combined_effects_softplus(depth_map, v, u, target_v, compliance_weight=compliance_weight).item()
                
                # 中心差分计算导数：df/dv ≈ (f(v+h) - f(v-h))/(2h)
                grad[b, i] = (f_plus - f_minus) / (2 * h)
                
                # 恢复原始速度值
                v[b, i] = v_original
    return grad

def solve_numerical_opt_velocity_softplus(depth_map: torch.Tensor, 
                                          u: torch.Tensor,          # 交换u和target_v的位置
                                          target_v: torch.Tensor,    # 交换u和target_v的位置
                                          init_vel: torch.Tensor,
                                          margin: float,
                                          alpha: float, 
                                          v_min=0.1, 
                                          v_max=10.0, 
                                          lr=0.01, 
                                          max_iter=2000, 
                                          tol=1e-4,
                                          eps_kk=1e-3):
    """
    Softplus版数值优化（带速度约束）
    """
    optimizer = optim.Adam([init_vel], lr=lr, betas=(0.9, 0.999), eps=1e-8)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=500, gamma=0.5)
    
    prev_effect = float('inf')
    converge_count = 0
    
    for iter_idx in range(max_iter):
        # print(init_vel)
        optimizer.zero_grad()
        total_effect = calculate_combined_effects_softplus(depth_map, init_vel, u, target_v, margin, eps_kk, compliance_weight=alpha)
        total_effect.backward()
        optimizer.step()
        scheduler.step()
        
        with torch.no_grad():
            init_vel.clamp_(min=v_min, max=v_max)
        
        effect_diff = abs(total_effect.item() - prev_effect)
        if effect_diff < tol:
            converge_count += 1
            if converge_count >= 5:
                print(f"数值优化收敛：迭代{iter_idx+1}次，联合效应={total_effect.item():.8f}")
                break
        else:
            converge_count = 0
        prev_effect = total_effect.item()
    
    return init_vel.detach().clone()

if __name__ == "__main__":
    # 超参数设置
    B, H, W = 2, 12, 16
    margin = 10.0
    alpha = 0.1
    HFOV_deg = 120.0
    target_v_list = [5.0, 2.0, 1.0]
    target_v_tensor = torch.tensor(target_v_list, dtype=torch.float32).unsqueeze(0).repeat(B, 1)
    v_min = 0.1
    v_max = 10.0
    h = 1e-5  # 数值导数的扰动值
    
    # 构造深度图
    depth_map = torch.ones((B,1,H,W)) * 8.0
    depth_map[:, :, H//2-2:H//2+3, W//2-2:W//2+3] = 5.0
    
    # 计算相机方向向量
    u = calculate_u((B, 1, H, W))
    
    # 初始化相机速度（用于导数计算）
    init_vel = torch.tensor([[6.0, 3.0, 1.5], [6.0, 3.0, 1.5]], dtype=torch.float32, requires_grad=True)
    
    # 步骤1：计算数值导数（中心差分法）
    # 复制速度张量（避免修改原张量）
    vel_for_numerical = init_vel.detach().clone()
    numerical_grad = numerical_gradient_central_diff(depth_map, vel_for_numerical, u, target_v_tensor, h=h, compliance_weight=alpha)
    print(f"=== 数值导数（中心差分法）===")
    print(f"批次0梯度 [dv0, dv1, dv2]：{numerical_grad[0].tolist()}")
    print(f"批次1梯度 [dv0, dv1, dv2]：{numerical_grad[1].tolist()}")
    
    # 步骤2：计算自动微分导数（基准对比）
    total_effect = calculate_combined_effects_softplus(depth_map, init_vel, u, target_v_tensor, compliance_weight=alpha)
    total_effect.backward()
    auto_grad = init_vel.grad
    print(f"\n=== 自动微分导数（基准）===")
    print(f"批次0梯度 [dv0, dv1, dv2]：{auto_grad[0].tolist()}")
    print(f"批次1梯度 [dv0, dv1, dv2]：{auto_grad[1].tolist()}")
    
    # 步骤3：对比数值导数与自动微分的误差
    grad_error = torch.abs(numerical_grad - auto_grad).mean().item()
    print(f"\n=== 导数误差分析 ===")
    print(f"数值导数与自动微分的平均绝对误差：{grad_error:.8f}")
    print(f"误差是否小于1e-5（可接受）：{grad_error < 1e-5}")
    
    # 步骤4：数值优化求解最优速度
    init_vel_opt = torch.tensor([[6.0, 3.0, 1.5], [6.0, 3.0, 1.5]], dtype=torch.float32, requires_grad=True)
    opt_vel = solve_numerical_opt_velocity_softplus(depth_map, u, target_v_tensor, init_vel_opt, margin, alpha, v_min, v_max)
    print(f"\n=== Softplus版最优速度 ===")
    print(f"批次0最优速度 [v0, v1, v2]：{opt_vel[0].tolist()}")
    print(f"批次1最优速度 [v0, v1, v2]：{opt_vel[1].tolist()}")
    
    # 步骤5：验证最优速度的联合效应
    opt_effect = calculate_combined_effects_softplus(depth_map, opt_vel, u, target_v_tensor, compliance_weight=alpha)
    print(f"\n全局最小联合效应：{opt_effect.item():.8f}")