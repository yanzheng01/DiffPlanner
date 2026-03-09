import airsim
from PIL import Image
from utils import Rate
import numpy as np
import torch
import io

from cfg import *
import matplotlib.pyplot as plt

import torch.nn.functional as F

from utils import gray_to_rgb

class Monitor():
    def __init__(self):
        self.client = airsim.MultirotorClient(ip=ENV_IP, port=ENV_PORT)
        self.client.confirmConnection()
        self.camera_name = "front_center_custom"  # 选择相机（需从可用列表中选）
        self.rate = Rate(15)
        self.dispar_v = None
        self.depth_v = None
        self.rgb_v = None
        self.depth_thresh = 100
        self.rgb_img = None
        self.dispar_img = None
        self.depth_img = None
        self.eoa_pp = None
        self.eff_collide_distance = None
        self.eff_collide_distance_depthv = None

    def render_depth_use_nn(self):

        pass

    def render_dispar_use_nn(self):
        pass

    def render_dispar(self):
        response= self.client.simGetImages([
            airsim.ImageRequest(self.camera_name, airsim.ImageType.DisparityNormalized, True)
        ])
        data = response[0]
        img = airsim.list_to_2d_float_array(data.image_data_float, data.width, data.height)
        img = Image.fromarray(img).resize((16, 12))
        img = np.array(img) + 0.1
        # img = img / img.max() * 255
        self.dispar_img = img
        
    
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
        self.depth_img = img / self.depth_thresh
    
    def render_rgb(self):
        rgb_response = self.client.simGetImage(
                        camera_name=self.camera_name,
                        image_type=airsim.ImageType.Scene
                    )
        #print(rgb_response)
        rgb_img = airsim.string_to_uint8_array(rgb_response)
        rgb_img = Image.open(io.BytesIO(rgb_img.tobytes()))
        rgb_img = rgb_img.resize((64, 48))
        rgb_img = np.array(rgb_img)
        if rgb_img.shape[2] == 4:
            rgb_img = rgb_img[:, :, :3]
        elif rgb_img.shape[2] == 1:
            rgb_img = np.repeat(rgb_img, 3, axis=2)
        self.rgb_img = rgb_img
    
    def diff_render(self):
        dispars = []
        depths = []
        rgbs = []
        for _ in range(2):
            self.render_dispar()
            self.render_depth()
            self.render_rgb()
            dispars.append(self.dispar_img)
            depths.append(self.depth_img)
            rgbs.append(self.rgb_img)
            self.rate.sleep()
        dispars = torch.tensor(np.array(dispars), device=DEVICE)
        depths = torch.tensor(np.array(depths), device=DEVICE)
        rgbs = torch.tensor(np.array(rgbs), device=DEVICE)
        self.dispar_v = dispars.unsqueeze(0).diff(dim=1)
        self.depth_v = -depths.unsqueeze(0).diff(dim=1)
        self.rgb_v = rgbs.unsqueeze(0).diff(dim=1)

    def effect_obj_affinity_with_dispar(self):
        x1 = torch.tensor(self.depth_img, device=DEVICE).unsqueeze(0).unsqueeze(0) * 32.0
        x = torch.mul(x1, self.depth_v)
        x = F.softplus(x)
        self.eoa_pp = x

    def effect_obj_collide_with_depth(self):
        margin = 0.3 / self.depth_thresh
        v = torch.tensor(self.depth_v, device=DEVICE).unsqueeze(0).unsqueeze(0)
        distance = torch.tensor(self.depth_img, device=DEVICE).unsqueeze(0).unsqueeze(0)
        self.eff_collide_distance = F.softplus((margin-distance))
        self.eff_collide_distance_depthv = F.softplus(v*(margin-distance))

        
        


    
    def show(self):
        plt.ion()  # Turn on matplotlib interactive mode
        fig = plt.figure(figsize=(10, 8))
        ax0 = fig.add_subplot(3, 3, 1)
        ax1 = fig.add_subplot(3, 3, 2)
        ax2 = fig.add_subplot(3, 3, 3)
        ax3 = fig.add_subplot(3, 3, 4)  # RGB image
        ax4 = fig.add_subplot(3, 3, 5)  # Depth image
        ax5 = fig.add_subplot(3, 3, 6)  # Disparity image
        ax6 = fig.add_subplot(3, 3, 7)
        ax7 = fig.add_subplot(3, 3, 8)
        ax8 = fig.add_subplot(3, 3, 9)
        # Adding titles to subplots
        ax3.set_title("DisparV")
        ax4.set_title("DepthV")
        ax5.set_title("RGBV")
        
        frame_count = 0

        while True:
            # flag = input()
            # if flag == 'q':
            #     break
            self.diff_render()
            self.effect_obj_affinity_with_dispar()
            self.effect_obj_collide_with_depth()
            
            ax0.clear()
            ax0.imshow(self.dispar_img, cmap='gray')
            ax1.clear()
            ax1.imshow(self.depth_img, cmap='gray')
            ax2.clear()
            ax2.imshow(self.rgb_img)
            ax3.clear()
            ax3.imshow(self.dispar_v.squeeze().cpu().numpy(), cmap='gray')
            ax4.clear()
            depth_v_np =  self.depth_v.squeeze().cpu().numpy()
            depth_v_np += 1
            depth_v_np *= 255.0 / 2
            depth_v_np.clip(0, 255).astype(np.uint8)
            ax4.imshow(depth_v_np.clip(0, 255).astype(np.uint8))
            # ax5.clear()
            # ax5.imshow(self.rgb_v.squeeze().cpu().numpy())
            # ax6.clear()
            # ax6.imshow(self.eoa_pp.squeeze().cpu().numpy(), cmap='gray')
            ax7.clear()
            ax7.imshow(self.eff_collide_distance.squeeze().cpu().numpy(), cmap='gray')
            ax8.clear()
            ax8.imshow(self.eff_collide_distance_depthv.squeeze().cpu().numpy(), cmap='gray')
            



            plt.pause(0.001)
            


if __name__ == '__main__':
    monitor = Monitor()
    monitor.show()