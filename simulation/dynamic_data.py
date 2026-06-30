import matplotlib.pyplot as plt
import matplotlib.animation as animation
import numpy as np

def animate_single_channel(data_dict, figsize=(12, 6), save_path=None, interval=50):
    """
    动态绘制单通道电压-时间图
    
    参数：
    data_dict : dict
        包含两个键的字典：
        - 'data' : numpy.ndarray, 形状为 [n_samples, 1] 的电压数据
        - 'time' : numpy.ndarray, 形状为 [n_samples,] 的时间数据
    figsize : tuple, 可选
        画布尺寸，默认 (12, 6)
    save_path : str, 可选
        保存路径（支持.gif和.mp4格式），默认不保存
    interval : int, 可选
        帧间隔时间（毫秒），默认50
    """
    # 数据校验
    assert 'data' in data_dict and 'time' in data_dict, "字典需包含'data'和'time'"
    data = data_dict['data'].flatten()
    time = data_dict['time'].flatten()
    assert len(data) == len(time), "数据和时间长度不一致"

    # 初始化画布
    fig, ax = plt.subplots(figsize=figsize)
    
    # 设置坐标轴范围和样式
    y_min, y_max = data.min(), data.max()
    x_min, x_max = time.min(), time.max()
    ax.set_xlim(x_min - 0.01*(x_max-x_min), x_max + 0.01*(x_max-x_min))
    ax.set_ylim(y_min - 0.1*(y_max-y_min), y_max + 0.1*(y_max-y_min))
    ax.set_xlabel('Time (s)', fontsize=38)
    ax.set_ylabel('Taxel Output (kPa)', fontsize=38)
    ax.tick_params(axis='both', labelsize=38)
    [spine.set_linewidth(5) for spine in ax.spines.values()]
    
    # 创建曲线对象
    line, = ax.plot([], [], lw=5, color='#2c7bb6', label='Channel 1')
    # ax.legend(fontsize=38)
    plt.tight_layout()

    # 动画函数
    def init():
        line.set_data([], [])
        return line,
    
    def update(frame):
        line.set_data(time[:frame], data[:frame])
        return line,

    # 智能帧数控制（最多500帧）
    total_frames = len(time)
    step = max(1, total_frames // 500)
    frames = range(0, total_frames, step)

    # 生成动画
    ani = animation.FuncAnimation(
        fig, update, frames=frames, init_func=init,
        blit=True, interval=interval, repeat=False
    )

    # 保存或显示
    if save_path:
        writer = 'ffmpeg' if save_path.endswith('.mp4') else 'imagemagick'
        ani.save(save_path, writer=writer, fps=30)
    else:
        plt.show()

    plt.close()
    return ani

import pickle
def load_pkl(file_path):
    """
    读取给定路径下的 .pkl 文件。
    
    参数:
        file_path (str): .pkl 文件的路径。
        
    返回:
        数据 (object): 从 .pkl 文件中加载的对象。
        
    异常:
        FileNotFoundError: 如果文件不存在会抛出此异常。
        pickle.UnpicklingError: 如果解序列化过程出错会抛出此异常。
    """
    try:
        with open(file_path, 'rb') as file:
            data = pickle.load(file)
        return data
    except FileNotFoundError:
        print(f"错误：找不到路径为 {file_path} 的文件。")
        raise
    except pickle.UnpicklingError as e:
        print(f"错误：无法解序列化文件 {file_path}。")
        raise e  

def simple_filter(data, filter_type='lowpass', **params):
    """
    简单滤波函数
    
    参数：
    data : numpy.ndarray
        输入的一维数据序列
    filter_type : str
        滤波类型，可选 'lowpass'(低通滤波) 或 'moving_average'(移动平均)
    **params : 
        - lowpass: 需提供 alpha (滤波系数, 0 < alpha < 1)
        - moving_average: 需提供 window_size (窗口大小, 奇数)

    返回：
    filtered_data : numpy.ndarray
        滤波后的数据，与输入同维度
    """
    assert data.ndim == 1, "输入数据必须为一维数组"
    
    if filter_type == 'lowpass':
        alpha = params.get('alpha', 0.2)
        return _lowpass_filter(data, alpha)
    
    elif filter_type == 'moving_average':
        window_size = params.get('window_size', 5)
        return _moving_average(data, window_size)
    
    else:
        raise ValueError("不支持的滤波类型，请选择 'lowpass' 或 'moving_average'")

def _lowpass_filter(data, alpha=0.2):
    """一阶低通滤波器 (IIR滤波器)"""
    filtered = np.zeros_like(data)
    filtered[0] = data[0]
    for i in range(1, len(data)):
        filtered[i] = alpha * data[i] + (1 - alpha) * filtered[i-1]
    return filtered

def _moving_average(data, window_size=5):
    """滑动平均滤波器 (FIR滤波器)"""
    # 自动调整窗口为奇数
    window_size = window_size if window_size % 2 else window_size + 1
    half_win = window_size // 2
    
    # 边界填充处理
    padded = np.pad(data, (half_win, half_win), mode='edge')
    
    # 计算卷积
    window = np.ones(window_size) / window_size
    filtered = np.convolve(padded, window, mode='valid')
    
    # 确保输出长度一致
    return filtered[:len(data)]

# 使用示例
if __name__ == '__main__':
    data1 = load_pkl('viedo/base.pkl')
    data2 = load_pkl('viedo/0.8g.pkl')
    length = data1['data'].shape[0]
    data2['data'] = data2['data'][:length]
    data2['time'] = data2['time'][:length]
    data1['data'] = data1['data'] - data2['data']
    new_data = data2['data'] - data1['data']
    new_data = simple_filter(new_data, 'moving_average', window_size=31)
    data1_data = simple_filter(-data1['data'], 'moving_average', window_size=31)
    data_dict = {
        'data': data1_data,
        'time': data1['time']
    }
    animate_single_channel(data_dict, save_path='animation.gif')