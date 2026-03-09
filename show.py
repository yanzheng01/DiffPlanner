import cv2
import os

def accelerate_video(input_path, output_path, speed_up_factor=20):
    """
    使用cv2将视频加速指定倍数（核心：跳帧读取）
    :param input_path: 输入视频文件路径
    :param output_path: 输出加速视频的路径
    :param speed_up_factor: 加速倍数，默认20倍
    """
    # 检查输入文件是否存在
    if not os.path.exists(input_path):
        print(f"错误：输入文件 {input_path} 不存在！")
        return
    
    # 打开原视频
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        print("错误：无法打开输入视频文件！")
        return
    
    # 获取原视频核心属性
    fps = cap.get(cv2.CAP_PROP_FPS)          # 原视频帧率（关键：输出需保持一致）
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))   # 视频宽度
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))  # 视频高度
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))  # 总帧数
    
    print(f"原视频信息：帧率={fps:.2f}，分辨率={width}x{height}，总帧数={total_frames}")
    
    # 设置视频编码格式（不同系统适配）
    # Windows系统用DIVX，Linux/Mac用XVID（取消对应注释）
    fourcc = cv2.VideoWriter_fourcc(*'DIVX')
    # fourcc = cv2.VideoWriter_fourcc(*'XVID')
    
    # 创建视频写入器（帧率与原视频一致，保证加速倍数准确）
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    if not out.isOpened():
        print("错误：无法创建视频写入器！请检查编码格式或输出路径。")
        cap.release()
        return
    
    # 跳帧读取并写入（步长=加速倍数）
    frame_idx = 0  # 当前帧索引
    while frame_idx < total_frames:
        # 定位到指定帧（高效跳帧，避免逐帧遍历）
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        
        # 读取失败（如到视频末尾）则退出
        if not ret:
            break
        
        # 写入当前帧到输出视频
        out.write(frame)
        
        # 跳20帧（核心：实现20倍加速）
        frame_idx += speed_up_factor
        
        # 打印处理进度（可选）
        progress = (frame_idx / total_frames) * 100
        print(f"处理进度：{progress:.1f}%", end='\r')
    
    # 必须释放资源，否则视频文件会损坏
    cap.release()
    out.release()
    cv2.destroyAllWindows()
    
    # 计算时长，验证加速效果
    original_duration = total_frames / fps
    accelerated_duration = (total_frames / speed_up_factor) / fps
    print(f"\n处理完成！")
    print(f"原视频时长：{original_duration:.2f} 秒")
    print(f"20倍加速后时长：{accelerated_duration:.2f} 秒")
    print(f"加速视频已保存至：{output_path}")

# 示例调用（替换为你的视频路径）
if __name__ == "__main__":
    input_video = "input.mp4"   # 你的输入视频路径
    output_video = "output_20x.mp4"  # 加速后的输出路径
    accelerate_video(input_video, output_video, speed_up_factor=10)