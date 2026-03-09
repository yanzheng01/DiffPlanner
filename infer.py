import torch
import airsim
import numpy as np
import io
from PIL import Image

from model import Decoder, rgb_stem
from cfg import DEVICE, R_DEPTH_SCALE

# import matplotlib.pyplot as plt




# decoder = Decoder(z_dim=50, rgb_stem=rgb_stem, hidden_dim=400)
# # z = torch.zeros(batch_size, 50, device=DEVICE)
# # print(decoder)

# decoder.load_state_dict(torch.load('decoder_weights.pt', map_location='cpu'))
# decoder.to(DEVICE)

class CarmeraRgbDepthRender:
    def __init__(
            self, 
            client, 
            camera_name, 
            z_dim=50, 
            rgb_stem=rgb_stem, 
            hedden_dim=400, 
            decoder_weights_path='decoder_weights.pt',
            r_depth_scale= R_DEPTH_SCALE):
        self.client = client
        self.camera_name = camera_name
        self.z_dim = z_dim
        self.z = torch.zeros(1, self.z_dim, device=DEVICE)
        self.rgb_stem = rgb_stem
        self.hidden_dim = hedden_dim
        self.decoder_weights_path = decoder_weights_path
        self.init_decoder()
        self.rgb_img = None
        self.depth_img = None
        self.dispar_img = None
        self.r_depth_scale = r_depth_scale
        self.dispar_v = None
        self.depth_v = None

    def init_decoder(self):
        self.decoder = Decoder(z_dim=self.z_dim, rgb_stem=self.rgb_stem, hidden_dim=self.hidden_dim)
        self.decoder.load_state_dict(torch.load(self.decoder_weights_path, map_location='cpu'))
        self.decoder.to(DEVICE)
        self.decoder.eval()

    def render_rgb(self):
        rgb_response = self.client.simGetImage(
                        camera_name=self.camera_name,
                        image_type=airsim.ImageType.Scene
                    )
        rgb_img = airsim.string_to_uint8_array(rgb_response)
        rgb_img = Image.open(io.BytesIO(rgb_img.tobytes()))
        rgb_img = rgb_img.resize((64, 48))
        rgb_img = np.array(rgb_img)
        if rgb_img.shape[2] == 4:
            self.rgb_img = rgb_img[:, :, :3]
        elif rgb_img.shape[2] == 1:
            self.rgb_img = np.repeat(rgb_img, 3, axis=2)
        self.rgb_img = torch.tensor(self.rgb_img, dtype=torch.float32).permute(2, 0, 1) / 255.0

    def render_depth(self):
        x = self.rgb_img.unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            x = self.decoder(self.z, x)
        self.depth_img = x.view(-1, 12, 16).unsqueeze(0)
    
    def render_dispar(self):
        x = self.depth_img * self.r_depth_scale
        self.dispar_img = 9 / x.clamp_(0.3, 72) - 0.6


    def render(self):
        self.render_rgb()
        self.render_depth()
        self.render_dispar()

    def diff_render(self):
        dispars = []
        depths = []
        for _ in range(2):
            self.render()
            dispars.append(self.dispar_img)
            depths.append(self.depth_img)
        dispars = torch.cat(dispars, dim=1)
        depths = torch.cat(depths, dim=1)
        self.dispar_v = dispars.diff(dim=1)
        self.depth_v = depths.diff(dim=1)

        
    
# def infer(rgb):
#     decoder.eval()
#     with torch.no_grad():
#         batch_size = rgb.size(0)
        
#         img_param = decoder(z, rgb)
#     return img_param


# def render_depth(client, camera_name):
#     rgb_response = client.simGetImage(
#                     camera_name=camera_name,
#                     image_type=airsim.ImageType.Scene
#                 )
#     #print(rgb_response)
#     rgb_img = airsim.string_to_uint8_array(rgb_response)
#     rgb_img = Image.open(io.BytesIO(rgb_img.tobytes()))
#     rgb_img = rgb_img.resize((64, 48))
#     rgb_img = np.array(rgb_img)
#     if rgb_img.shape[2] == 4:
#         rgb_img = rgb_img[:, :, :3]
#     elif rgb_img.shape[2] == 1:
#         rgb_img = np.repeat(rgb_img, 3, axis=2)
#     x = torch.tensor(rgb_img, dtype=torch.float32).permute(2, 0, 1) / 255.0
#     # x = x.unsqueeze(0)  # Add batch dimension
#     img = infer(x.unsqueeze(0).to(DEVICE))
#     # depth_img2d = img.view(12*sr, 16*sr).cpu

#     return img

if __name__ == "__main__":
    # import io
    client = airsim.MultirotorClient(ip='192.168.1.2', port=41452) # 连接AirSim仿真环境
    client.confirmConnection()
    client.reset()
    carmer = CarmeraRgbDepthRender(client, camera_name="0")

    depth_img = carmer.render()
    print(depth_img)

    # fig = plt.figure()
    # plt.imshow(depth_img.view(12,16).cpu(), cmap='gray')
    # plt.show()
