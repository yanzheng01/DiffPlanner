import torch
def barrier(x: torch.Tensor, v_to_pt, margin=1):
    # 距离膨胀函数
    return ((v_to_pt * (margin - x)).relu().pow(2))

def barrier_z(z: torch.Tensor, v_to_pt, margin=1):
    # Z轴膨胀函数
    bar1 = ((v_to_pt+1.0) * (margin + z).relu().pow(2)).sum()
    bar2 = ((v_to_pt+1.0) * (-10 - z).relu().pow(2)).sum()
    return torch.max(bar1, bar2)

def barrier_dispar(v:torch.Tensor, distence: torch.Tensor):
    # 视差膨胀函数
    return (v * 10*distence).relu().pow(2).mean()
