import argparse
import airsim
import os
import torch
import torch.nn.functional as F
import random
import math
import numpy as np

from datetime import datetime
from utils import quaternion_to_matrix, Rate
from model import Model
from time import time, sleep
from tqdm import tqdm

from airsim.types import Pose, Vector3r, Quaternionr # 位姿与坐标类型
from airsim.types import AngleLevelControllerGains, PIDGains, AngleRateControllerGains
import json

from infer import CarmeraRgbDepthRender
from PIL import Image
import torch
import io

from cfg import *
import threading

import cv2
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import io
from PIL import Image
from diffplanner import *

class Drone():
    def __init__(
            self, 
            env_ip, 
            port, 
            agent_name, odom_flag, 
            camera_name, 
            policy_model_path, 
            decoder_weights_path, 
            use_depth=False,
            target_speed = TARGET_SPEED,
            margin = MARGIN,
            r_depth_scale=72, 
            p_depth_scale=100, 
            hover_thr=0.593, 
            clock_speed=CLOCK_SPEED
            ):
        self.client = airsim.MultirotorClient(ip=env_ip, port=port) # 连接AirSim仿真环境
        self.client.confirmConnection()
        self.client.reset()
        self.carmera = CarmeraRgbDepthRender(self.client, camera_name=camera_name, decoder_weights_path=decoder_weights_path)
        self.drivetrain = airsim.DrivetrainType.ForwardOnly # 前向Only
        self.yaw_mode = airsim.YawMode(True, 0) # 默认启用偏航输入
        self.hover_thr = hover_thr # 悬停油门基准值
        self.odom = odom_flag
        self.init_policy_model(policy_model_path=policy_model_path)
        self.agent_name = agent_name
        self.init_drone()
        self.rate = Rate(HZ * clock_speed)
        self.monitor_rate = Rate(HZ * clock_speed)
        self.use_depth = use_depth
        self.r_depth_scale = r_depth_scale
        self.p_depth_scale = p_depth_scale
        self.margin = margin
        self.target_speed = target_speed
        self.use_v_pred = False
        

    def init_policy_model(self, policy_model_path, device=DEVICE):
        self.policy_model = Model(7 if not self.odom else 10, 6).eval().to(device)
        if policy_model_path:
            self.policy_model.load_state_dict(torch.load(policy_model_path, map_location=device, weights_only=True))
        h = None
        for _ in range(10):
            _, _, h = self.policy_model(
                torch.zeros(1, 1, 12, 16, device=device),
                torch.zeros(1, self.policy_model.v_proj.in_features, device=device),
                h)
        sleep(0.1)

    def init_task(self, wp):
        print('!!!!!!!!!!!!!!!!!!')
        print('wp:', wp)
        self.waypoints = wp
        self.target_pos = self.waypoints[-1]

    def init_drone(self):
        self.client.setAngleRateControllerGains(AngleRateControllerGains(
            roll_gains=PIDGains(0.2, 0.01, 0.001),
            pitch_gains=PIDGains(0.2, 0.01, 0.001),
            yaw_gains=PIDGains(0.2, 0.01, 0.001),
        ), self.agent_name)
        sleep(0.1)
        self.client.simGetCollisionInfo(self.agent_name)

    def action(self):
        sleep(0.1)
        self.client.enableApiControl(True, self.agent_name)
        self.client.armDisarm(True, self.agent_name) # 解锁电机
        sleep(0.1)
        yaw = math.atan2(self.waypoints[1][1] - self.waypoints[0][1], self.waypoints[1][0] - self.waypoints[0][0])# 计算初始偏航角
        start_pt = self.waypoints.pop(0)
        start_pt = [
            start_pt[0] + random.random() * 0.2 - 0.1,
            start_pt[1] + random.random() * 0.2 - 0.1,
            start_pt[2] + random.random() * 0.5 - 0.25,
        ]

        for _ in range(1): # 多次设置确保生效
            sleep(0.1)
            self.client.simSetVehiclePose(Pose(
                Vector3r(*start_pt),
                Quaternionr(0, 0, math.sin(yaw / 2), math.cos(yaw / 2))),
                ignore_collision=True, vehicle_name=self.agent_name)
            self.client.takeoffAsync(vehicle_name=self.agent_name).join()
            self.client.hoverAsync().join()
            sleep(0.1)

        B = 1
        p_target = torch.empty((B, 3))  # 目标位置
        last_p = torch.empty((B, 3))  # 上一时刻位置
        forward_vec = torch.empty((B, 3))  # 前进向量
        v = torch.empty((B, 3))  # 速度
        R = torch.empty((B, 3, 3))  # 旋转矩阵
        traveled_distance = 0  # 已飞行距离
        traveled_time = 0  # 已飞行时间
        done_flag = False  # 任务完成标志
        has_collided = set()  # 碰撞记录
        extra = torch.tensor([[self.margin]])  # 安全边界参数


        x, y, z = self.waypoints.pop(0)
        p_target[0] = torch.as_tensor([x, -y, -z])
        state = self.client.getMultirotorState(self.agent_name)
        q = state.kinematics_estimated.orientation
        p = state.kinematics_estimated.position
        q = torch.as_tensor([q.w_val, q.x_val, -q.y_val, -q.z_val])
        
        last_p[0] = torch.as_tensor([p.x_val, -p.y_val, -p.z_val])
        forward_vec[0] = quaternion_to_matrix(q)[:, 0]
        pbar = tqdm()
        hidden_state = None  
        t_begin_real = time()
        t_now = t_begin = state.timestamp / 1e9  
        t_end = t_begin + 6000  
        ctl_error = 0
        # ctl_error = torch.randn((1, 3)) * 0.17  # 初始控制误差
        in_action = False

        while t_now < t_end:
            kk_s = time()
            pbar.update()
            self.carmera.diff_render()
            # depth = self.carmera.depth_img
            # depth = depth.view(-1, 12, 16).unsqueeze(0)
            state = self.client.getMultirotorState(self.agent_name)
            t_now = state.timestamp / 1e9
            p = state.kinematics_estimated.position
            q = state.kinematics_estimated.orientation
            _v = state.kinematics_estimated.linear_velocity
            p = torch.as_tensor([p.x_val, -p.y_val, -p.z_val])
            
            duration = t_now - t_begin
            if not done_flag:
                traveled_distance += torch.norm(p - last_p).item()
                traveled_time = duration
            last_p = p
            v[0] = torch.as_tensor([_v.x_val, -_v.y_val, -_v.z_val])
            q = torch.as_tensor([q.w_val, q.x_val, -q.y_val, -q.z_val])
            R[0] = quaternion_to_matrix(q)
            if not done_flag and torch.norm(p_target[0][:-1] - p[:-1]) < 5:
                if self.waypoints:
                    x, y, z = self.waypoints.pop(0)
                    p_target = torch.as_tensor([x, -y, -z])
                else:
                    print(f"{self.agent_name} arrived in {duration}s!")
                    done_flag = True
                    # self.client.moveToPositionAsync(*self.target_pos, 0.5, vehicle_name=self.agent_name)
                    if done_flag:
                        t_end = t_now + 0.5
            
            # 1. 目标速度计算
            # 计算目标速度向量，通过目标位置与当前位置的差值得到
            target_v = p_target - last_p
            # 计算目标速度向量的L2范数（欧几里得范数），保持维度不变
            target_v_norm = torch.norm(target_v, 2, -1, keepdim=True)
            # 将目标速度向量归一化，然后乘以限制后的目标速度大小
            # 通过clamp_max将速度范数限制在args.target_speed以内，实现速度限制功能
            target_v = target_v / target_v_norm * target_v_norm.clamp_max(self.target_speed)
            # 2. 坐标系转换（世界系转机体系）
            # 克隆原始旋转矩阵用于环境变换
            env_R = R.clone()

            """
            这一段可以注释掉
            """
            fwd = R[:, :, 0].clone()
            up = torch.zeros_like(fwd)
            fwd[:, 2] = 0
            up[:, 2] = 1
            fwd = fwd / torch.norm(fwd, 2, -1, keepdim=True)
            
            R = torch.stack([fwd, torch.cross(up, fwd), up], -1)

            """
            以上这一段可以注释掉
            """

            state = [torch.squeeze(target_v[:, None] @ R, 1), R[:, 2], extra]
            # 计算局部坐标系下的速度
            if in_action:
                local_v = (v_est[:,None] @ R).squeeze(1)
            else:
                local_v = torch.squeeze(v[:, None] @ R, 1)
            
            if self.odom:
                state.insert(0, local_v)
            state = torch.cat(state, -1)
            if self.use_depth:
                depth = self.carmera.depth_img
                depth *= self.r_depth_scale
                x = depth.clamp_(0, self.p_depth_scale) / self.p_depth_scale
            else:
                x = self.carmera.dispar_img
            # 对视差图进行最大值池化降采样
            # x = F.max_pool2d(x, (args.sr, args.sr))

            state = state.to(DEVICE)
            action, _, hidden_state = self.policy_model(x, state, hidden_state)

            v_setpoint, v_est, *_ = (R @ action.cpu().reshape(B, 3, -1)).unbind(-1)
            a_setpoint = v_setpoint - v_est + ctl_error
            a_setpoint[:, 2] += 9.80665
            in_action = self.use_v_pred

            throttle = torch.norm(a_setpoint, 2, -1)
            throttle = throttle + v_est[:, 2] * v_est[:, 2].abs() * 0.01 # 垂直速度反馈补偿

            up_vec = a_setpoint / throttle[..., None]
            forward_vec = env_R[..., 0] * 5 + target_v
            forward_vec[:, 2] = (forward_vec[:, 0] * up_vec[:, 0] + forward_vec[:, 1] * up_vec[:, 1]) / -up_vec[:,2] # 保持机身坐标系的正交性
            forward_vec /= torch.norm(forward_vec, 2, -1, True)
            left_vec = torch.cross(up_vec, forward_vec)

            roll = torch.atan2(left_vec[:, 2], up_vec[:, 2])
            pitch = torch.asin(-forward_vec[:, 2])
            yaw = torch.atan2(forward_vec[:, 1], forward_vec[:, 0])

            r = roll.tolist()[0]
            p = pitch.tolist()[0]
            y = yaw.tolist()[0]
            t = throttle.tolist()[0]
            t = t / 9.8 * self.hover_thr
            self.client.moveByRollPitchYawThrottleAsync(r, p, y, t, 1, self.agent_name)
            kk_end = time()

            # 碰撞检测
            collision_info = self.client.simGetCollisionInfo(self.agent_name)
            if collision_info.has_collided:
                # has_collided.add(collision_info.object_name)
                print(f"{self.agent_name} collide with {collision_info.object_name}!")
                # break

            # clockspeed = duration / (time() - t_begin_real)
            # self.monitor_rate.hz = self.rate.hz = HZ * CLOCK_SPEED
            # self.rate.sleep()
            # print(self.rate.hz)
            print(1/((kk_end-kk_s)*SIM_CLOCK_SPEED))

    
            

        
        
    

    def monitor(self):
        plt.ion()  # Turn on matplotlib interactive mode
        fig = plt.figure(figsize=(10, 8))
        ax0 = fig.add_subplot(3, 3, 1)  # RGB image
        ax1 = fig.add_subplot(3, 3, 2)  # Depth image
        ax2 = fig.add_subplot(3, 3, 3)  # Disparity image
        ax3 = fig.add_subplot(3, 3, 4)
        ax4 = fig.add_subplot(3, 3, 5)
        ax5 = fig.add_subplot(3, 3, 6)
        # Adding titles to subplots
        ax0.set_title("RGB Image")
        ax1.set_title("Depth Image")
        ax2.set_title("Disparity Image")
        ax5.set_title("DisparV")
        ax4.set_title("DepthV")
        ax3.set_title("EOF PP")
        
        frame_count = 0

        while True:
            
            x_rgb = self.carmera.rgb_img
            x_depth = self.carmera.depth_img
            x_dispar = self.carmera.dispar_img
            dispar_v = self.carmera.dispar_v
            depth_v = self.carmera.depth_v
            
            # Display RGB image
            if x_rgb is not None:
                x_rgb_np = x_rgb.cpu().squeeze().numpy()
                if len(x_rgb_np.shape) == 3:  # Color image (H, W, C)
                    # Ensure values are in the right range for RGB display
                    if x_rgb_np.dtype in [np.float32, np.float64]:
                        x_rgb_np = np.clip(x_rgb_np, 0, 1)
                        x_rgb_np = (x_rgb_np * 255).astype(np.uint8)
                    # Handle case where channels might be first dimension
                    if x_rgb_np.shape[0] == 3 and x_rgb_np.shape[2] != 3:
                        x_rgb_np = np.transpose(x_rgb_np, (1, 2, 0))
                    ax0.clear()
                    ax0.imshow(x_rgb_np)
                    ax0.set_title("RGB Image")

            # Display Depth image
            if x_depth is not None:
                x_depth = F.softplus(x_depth)
                x_depth_np = x_depth.cpu().squeeze().numpy()
                ax1.clear()
                ax1.imshow(x_depth_np, cmap='gray')
                ax1.set_title("Depth Image")

            # Display Disparity image
            if x_dispar is not None:
                x_dispar = F.softplus(x_dispar)
                x_dispar_np = x_dispar.cpu().squeeze().numpy()
                ax2.imshow(x_dispar_np, cmap='gray')
                ax2.set_title("Disparity Image")

            if dispar_v is not None:
                dispar_v_np = dispar_v.cpu().squeeze().numpy()
                ax5.clear()
                ax5.imshow(dispar_v_np, cmap='gray')
                ax5.set_title("DisparV")
            
            if depth_v is not None:
                depth_v_np = depth_v.cpu().squeeze().numpy()
                ax4.clear()
                ax4.imshow(depth_v_np, cmap='gray')
                ax4.set_title("DepthV")
            
            if dispar_v is not None:
                eof_pp = torch.mul(self.carmera.dispar_v, self.carmera.dispar_img)
                eof_pp = F.softplus(eof_pp)
                ax3.clear()
                ax3.imshow(eof_pp.cpu().squeeze().numpy(), cmap='gray')
                ax3.set_title("EOF PP")
                
                


                
            plt.pause(0.001)  # Small pause to allow GUI to update
            frame_count += 1

            # self.monitor_rate.sleep()
            sleep(4/15.0)
    

    def main_process(self, wp):
        self.init_task(wp)
        thread1 = threading.Thread(target=self.action, name='t1')
        thread2 = threading.Thread(target=self.monitor, name='t2')
        thread1.start()
        thread2.start()
        thread1.join()
        thread2.join()


class Drone_diffplanner(Drone):
    def __init__(
            self, 
            env_ip, 
            port, 
            agent_name, odom_flag, 
            camera_name, 
            policy_model_path, 
            decoder_weights_path, 
            use_depth=False,
            target_speed = TARGET_SPEED,
            margin = MARGIN,
            r_depth_scale=72, 
            p_depth_scale=100, 
            hover_thr=0.593, 
            clock_speed=1.0
            ):
        super().__init__(
            env_ip=env_ip,
            port=port,
            agent_name=agent_name,
            odom_flag=odom_flag,
            camera_name=camera_name,
            policy_model_path=policy_model_path,
            decoder_weights_path=decoder_weights_path,
            use_depth=use_depth,
            target_speed=target_speed,
            margin=margin,
            r_depth_scale=r_depth_scale,
            p_depth_scale=p_depth_scale,
            hover_thr=hover_thr,
            clock_speed=clock_speed
        )
        self.depth_thresh = 100
        self.camera_name = "front_center_custom"
        self.depth_img =None

        self.u = calculate_u((1,1,12,16))

    def render_depth(self):
        response= self.client.simGetImages([
            airsim.ImageRequest(self.camera_name, airsim.ImageType.DepthPerspective, True)
        ])
        img = np.array(response[0].image_data_float).reshape(response[0].height, response[0].width)
        img = Image.fromarray(img).resize((16, 12))
        img = np.array(img)
        # img /= self.depth_thresh # 假设最大深度为100米，进行归一化
        # img = np.clip(img, 0, 1)  # 裁剪到0-1范围内
        #img = 1 - img
        # img = (img * 255).astype(np.uint8)  # 转换为
        img = np.clip(img, 0, self.depth_thresh)
        img /= self.depth_thresh
        img = torch.from_numpy(img).to(DEVICE)
        self.depth_img = img.unsqueeze(-1).unsqueeze(-1)

    def action(self):
        sleep(0.1)
        self.client.enableApiControl(True, self.agent_name)
        self.client.armDisarm(True, self.agent_name) # 解锁电机
        sleep(1)
        yaw = math.atan2(self.waypoints[1][1] - self.waypoints[0][1], self.waypoints[1][0] - self.waypoints[0][0])# 计算初始偏航角
        start_pt = self.waypoints.pop(0)
        start_pt = [
            start_pt[0] + random.random() * 0.2 - 0.1,
            start_pt[1] + random.random() * 0.2 - 0.1,
            start_pt[2] + random.random() * 0.5 - 0.25,
        ]

        for _ in range(1): # 多次设置确保生效
            sleep(0.1)
            self.client.simSetVehiclePose(Pose(
                Vector3r(*start_pt),
                Quaternionr(0, 0, math.sin(yaw / 2), math.cos(yaw / 2))),
                ignore_collision=True, vehicle_name=self.agent_name)
            self.client.takeoffAsync(vehicle_name=self.agent_name).join()
            self.client.hoverAsync().join()
            sleep(1)

        B = 1
        p_target = torch.empty((B, 3))  # 目标位置
        last_p = torch.empty((B, 3))  # 上一时刻位置
        forward_vec = torch.empty((B, 3))  # 前进向量
        v = torch.empty((B, 3))  # 速度
        R = torch.empty((B, 3, 3))  # 旋转矩阵
        traveled_distance = 0  # 已飞行距离
        traveled_time = 0  # 已飞行时间
        done_flag = False  # 任务完成标志
        has_collided = set()  # 碰撞记录
        extra = torch.tensor([[self.margin]])  # 安全边界参数


        x, y, z = self.waypoints.pop(0)
        p_target[0] = torch.as_tensor([x, -y, -z])
        state = self.client.getMultirotorState(self.agent_name)
        q = state.kinematics_estimated.orientation
        p = state.kinematics_estimated.position
        q = torch.as_tensor([q.w_val, q.x_val, -q.y_val, -q.z_val])
        
        last_p[0] = torch.as_tensor([p.x_val, -p.y_val, -p.z_val])
        forward_vec[0] = quaternion_to_matrix(q)[:, 0]
        pbar = tqdm()
        hidden_state = None  
        t_begin_real = time()
        t_now = t_begin = state.timestamp / 1e9  
        t_end = t_begin + 6000  
        ctl_error = 0
        # ctl_error = torch.randn((1, 3)) * 0.17  # 初始控制误差
        

        while t_now < t_end:
            kk_s = time()
            pbar.update()
            # self.carmera.diff_render()
            # depth = self.carmera.depth_img
            # depth = depth.view(-1, 12, 16).unsqueeze(0)
            state = self.client.getMultirotorState(self.agent_name)
            t_now = state.timestamp / 1e9
            p = state.kinematics_estimated.position
            q = state.kinematics_estimated.orientation
            _v = state.kinematics_estimated.linear_velocity
            p = torch.as_tensor([p.x_val, -p.y_val, -p.z_val])
            
            duration = t_now - t_begin
            if not done_flag:
                traveled_distance += torch.norm(p - last_p).item()
                traveled_time = duration
            last_p = p
            v[0] = torch.as_tensor([_v.x_val, -_v.y_val, -_v.z_val])
            q = torch.as_tensor([q.w_val, q.x_val, -q.y_val, -q.z_val])
            R[0] = quaternion_to_matrix(q)
            if not done_flag and torch.norm(p_target[0][:-1] - p[:-1]) < 1:
                if self.waypoints:
                    x, y, z = self.waypoints.pop(0)
                    p_target = torch.as_tensor([x, -y, -z])
                else:
                    print(f"{self.agent_name} arrived in {duration}s!")
                    done_flag = True
                    # self.client.moveToPositionAsync(*self.target_pos, 0.5, vehicle_name=self.agent_name)
                    if done_flag:
                        t_end = t_now + 0.5
            
            # 1. 目标速度计算
            # 计算目标速度向量，通过目标位置与当前位置的差值得到
            target_v = p_target - last_p
            # 计算目标速度向量的L2范数（欧几里得范数），保持维度不变
            target_v_norm = torch.norm(target_v, 2, -1, keepdim=True)
            # 将目标速度向量归一化，然后乘以限制后的目标速度大小
            # 通过clamp_max将速度范数限制在args.target_speed以内，实现速度限制功能
            target_v = target_v / target_v_norm * target_v_norm.clamp_max(self.target_speed)
            
            # 2. 坐标系转换（世界系转机体系）
            # 克隆原始旋转矩阵用于环境变换
            env_R = R.clone()

            """
            这一段可以注释掉
            """
            fwd = R[:, :, 0].clone()
            up = torch.zeros_like(fwd)
            fwd[:, 2] = 0
            up[:, 2] = 1
            fwd = fwd / torch.norm(fwd, 2, -1, keepdim=True)
            
            R = torch.stack([fwd, torch.cross(up, fwd), up], -1)

            """
            以上这一段可以注释掉
            """

            # state = [torch.squeeze(target_v[:, None] @ R, 1), R[:, 2], extra]
            # 计算局部坐标系下的速度
            local_v = torch.squeeze(v[:, None] @ R, 1)
            local_target_v = torch.squeeze(target_v[:, None] @ R, 1)
            self.render_depth()
            # print(local_v.size())
            # print(target_v.size())
            # 确保init_vel参数具有requires_grad属性
            init_vel_tensor = local_target_v.clone().detach().requires_grad_(True)
            # init_vel_tensor = local_v.clone().detach().requires_grad_(True)
            
            v_setpoint = solve_numerical_opt_velocity_softplus(
                self.depth_img, 
                self.u, 
                local_target_v, 
                init_vel=init_vel_tensor, 
                margin=3, 
                alpha=0.1, 
                v_min=-100, 
                v_max=100, 
                lr=0.001, 
                max_iter=2000, 
                tol=1e-4
            )
            print(v_setpoint)
            v_est = local_v.clone()

            # if self.odom:
            #     state.insert(0, local_v)
            # state = torch.cat(state, -1)
            # if self.use_depth:
            #     self.render_depth()
            #     depth = self.depth_img
            #     depth *= self.r_depth_scale
            #     x = depth.clamp_(0, self.p_depth_scale) / self.p_depth_scale
            # else:
            #     x = self.carmera.dispar_img
            # 对视差图进行最大值池化降采样
            # x = F.max_pool2d(x, (args.sr, args.sr))

            # state = state.to(DEVICE)
            # action, _, hidden_state = self.policy_model(x, state, hidden_state)

            # v_setpoint, v_est, *_ = (R @ action.cpu().reshape(B, 3, -1)).unbind(-1)
            a_setpoint = v_setpoint - v_est + ctl_error
            a_setpoint[:, 2] += 9.80665

            throttle = torch.norm(a_setpoint, 2, -1)
            throttle = throttle + v_est[:, 2] * v_est[:, 2].abs() * 0.01 # 垂直速度反馈补偿

            up_vec = a_setpoint / throttle[..., None]
            forward_vec = env_R[..., 0] * 5 + target_v
            forward_vec[:, 2] = (forward_vec[:, 0] * up_vec[:, 0] + forward_vec[:, 1] * up_vec[:, 1]) / -up_vec[:,2] # 保持机身坐标系的正交性
            forward_vec /= torch.norm(forward_vec, 2, -1, True)
            left_vec = torch.cross(up_vec, forward_vec)

            roll = torch.atan2(left_vec[:, 2], up_vec[:, 2])
            pitch = torch.asin(-forward_vec[:, 2])
            yaw = torch.atan2(forward_vec[:, 1], forward_vec[:, 0])

            r = roll.tolist()[0]
            p = pitch.tolist()[0]
            y = yaw.tolist()[0]
            t = throttle.tolist()[0]
            t = t / 9.8 * self.hover_thr
            self.client.moveByRollPitchYawThrottleAsync(r, p, y, t, 1, self.agent_name)

            # 碰撞检测
            collision_info = self.client.simGetCollisionInfo(self.agent_name)
            if collision_info.has_collided:
                # has_collided.add(collision_info.object_name)
                print(f"{self.agent_name} collide with {collision_info.object_name}!")
                # break
            kk_end = time()

            # clockspeed = duration / (time() - t_begin_real)
            # self.monitor_rate.hz = self.rate.hz = 15 * clockspeed
            # self.rate.sleep()
            # print(self.rate.hz)
            print(1/((kk_end-kk_s)*SIM_CLOCK_SPEED))

    




if __name__ == "__main__":
    drone = Drone(
        # env_ip='192.168.1.12', 
        # port=41452, 
        env_ip='0.0.0.0', 
        port=41451,
        agent_name='drone_1', 
        odom_flag=ODOM_FLAG, 
        camera_name='0', 
        policy_model_path=P_MODEL_PATH, 
        decoder_weights_path=R_MODEL_PATH,
        use_depth=USE_DEPTH,
        r_depth_scale=R_DEPTH_SCALE,
        p_depth_scale=P_DEPTH_SCALE,
        hover_thr=HOVER_THR,
        target_speed=TARGET_SPEED,
        margin=MARGIN
        )
    
    


    wp = WP
    drone.init_drone()
    drone.init_task(wp=wp)
    # drone.diff_render()
    drone.action()
    # drone.monitor()
    # drone.main_process(wp)

    # drone = Drone_diffplanner(env_ip='0.0.0.0', 
    #     port=41451,
    #     agent_name='drone_1', 
    #     odom_flag=ODOM_FLAG, 
    #     camera_name='0', 
    #     policy_model_path=P_MODEL_PATH, 
    #     decoder_weights_path=R_MODEL_PATH,
    #     use_depth=USE_DEPTH,
    #     r_depth_scale=R_DEPTH_SCALE,
    #     p_depth_scale=P_DEPTH_SCALE,
    #     hover_thr=HOVER_THR,
    #     target_speed=TARGET_SPEED,
    #     margin=MARGIN)

    # wp = WP
    # drone.init_drone()
    # drone.init_task(wp=wp)
    # drone.action()
    
