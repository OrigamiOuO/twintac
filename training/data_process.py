import matplotlib.pyplot as plt
import numpy as np
import pickle
from scipy.interpolate import interp1d
import os
from scipy.interpolate import Rbf

def load_pkl(pkl_path):
    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)
        return data

def save_pkl(data, file_path):
    with open(file_path, 'wb') as file:
        pickle.dump(data, file)

# 辅助函数：可视化以array格式保存的8个触觉数据
def visualize_tac(tac_data, show_result = False, save_path = False):
    time_steps = tac_data.shape[0]  # 获取时间步长
    num_features = tac_data.shape[1]  # 获取特征数量（8个）

    # 计算所有数据中的最大值和最小值
    data_min = -0.5
    data_max = np.max(tac_data)
    
    # 计算统一的纵坐标范围（变化最大的数值范围的两倍）
    y_range = (data_max - data_min) * 2
    y_min = data_min - y_range / 4
    y_max = data_max + y_range / 4

    # 创建子图
    fig, axes = plt.subplots(num_features, 1, figsize=(10, 20))
    
    # 如果只有一个子图，axes 将不是数组，需要转换为数组以便统一处理
    if num_features == 1:
        axes = [axes]

    # 遍历每个特征并绘制图像
    for i in range(num_features):
        axes[i].plot(np.arange(time_steps), tac_data[:, i], label=f'Feature {i+1}')
        axes[i].set_xlabel('Time (t)')
        axes[i].set_ylabel('Value (v)')
        axes[i].set_title(f'Feature {i+1} over Time')
        axes[i].set_ylim(y_min, y_max)  # 设置统一的纵坐标范围
        axes[i].legend()
        axes[i].grid(True)

    plt.tight_layout()
    if save_path != False:
        plt.savefig(save_path)
        plt.close()  # 关闭当前图形
    
    if show_result:
        plt.show()

# 辅助函数：绘制两种规格的8维触觉数据图像在一张图标中
def visualize_2_tac(tac_data1, tac_data2, show_result=False, save_path=False):
    # 获取时间步长和特征数量
    time_steps = tac_data1.shape[0]
    num_features = tac_data1.shape[1]

    # 计算 tac_data1 的最大值和最小值
    data1_min = np.min(tac_data1)
    data1_max = np.max(tac_data1)
    
    # 计算 tac_data2 的最大值和最小值
    data2_min = np.min(tac_data2)
    data2_max = np.max(tac_data2)
    
    # 计算统一的横坐标范围
    x_range = np.arange(time_steps)

    # 创建子图
    fig, axes = plt.subplots(num_features, 1, figsize=(10, 20))
    
    # 如果只有一个子图，axes 将不是数组，需要转换为数组以便统一处理
    if num_features == 1:
        axes = [axes]

    # 遍历每个特征并绘制图像
    for i in range(num_features):
        # 左侧 y 轴（tac_data1）
        ax1 = axes[i]
        ax1.plot(x_range, tac_data1[:, i], color='blue', label=f'Feature {i+1} (sim_data)')
        ax1.set_xlabel('Time (t)')
        ax1.set_ylabel('Value (v) - pre_data', color='blue')
        ax1.set_title(f'Feature {i+1} over Time')
        ax1.set_ylim(data1_min, data1_max)  # 设置 tac_data1 的纵坐标范围
        ax1.tick_params(axis='y', labelcolor='blue')
        ax1.legend(loc='upper left')
        ax1.grid(True)
        
        # 右侧 y 轴（tac_data2）
        ax2 = ax1.twinx()
        ax2.plot(x_range, tac_data2[:, i], color='red', label=f'Feature {i+1} (real_data)')
        ax2.set_ylabel('Value (v) - tac_data', color='red')
        ax2.set_ylim(data2_min, data2_max)  # 设置 tac_data2 的纵坐标范围
        ax2.tick_params(axis='y', labelcolor='red')
        ax2.legend(loc='upper right')

    plt.tight_layout()
    if save_path != False:
        plt.savefig(save_path)
    
    if show_result:
        plt.show()
    else:
        plt.close(fig)

# ## 用于绘制单幅图像
#     # 获取时间步长和特征数量
#     time_steps = tac_data1.shape[0]
#     num_features = tac_data1.shape[1]

#     # 检查是否有足够的数据来绘制第四个子图
#     if num_features < 4:
#         print("Error: Not enough features to plot the 4th subplot.")
#         return
    
#     # 计算第四个子图的数据范围
#     data1_min = np.min(tac_data1[:, 3])
#     data1_max = np.max(tac_data1[:, 3])
#     data2_min = np.min(tac_data2[:, 3])
#     data2_max = np.max(tac_data2[:, 3])
    
#     # 计算统一的横坐标范围
#     x_range = np.arange(time_steps)

#     # 设置全局字体大小
#     font_size = 28  # 根据需要调整字体大小

#     # 创建仅包含第四个子图的图表
#     fig, ax1 = plt.subplots(figsize=(20, 6))  # 调整尺寸以适应更大的字体

#     # 左侧 y 轴（tac_data1）
#     ax1.plot(x_range, tac_data1[:, 3], color='blue')  # 移除了label参数
#     ax1.set_xlabel('Time (t)', fontsize=font_size)
#     ax1.set_ylabel('Value (MPa) - pre_data', color='blue', fontsize=font_size)
#     # ax1.set_title('Feature 4 over Time', fontsize=font_size + 2)  # 标题字体稍大一些
#     ax1.set_ylim(data1_min, data1_max)  # 设置 tac_data1 的纵坐标范围
#     ax1.tick_params(axis='y', labelcolor='blue', labelsize=font_size)
#     ax1.grid(True)
#     ax1.tick_params(axis='x', labelsize=font_size)
    
#     # 右侧 y 轴（tac_data2）
#     ax2 = ax1.twinx()
#     ax2.plot(x_range, tac_data2[:, 3], color='red')  # 移除了label参数
#     ax2.set_ylabel('Value (MPa) - real_data', color='red', fontsize=font_size)
#     ax2.set_ylim(data2_min, data2_max)  # 设置 tac_data2 的纵坐标范围
#     ax2.tick_params(axis='y', labelcolor='red', labelsize=font_size)

#     plt.tight_layout()
#     if save_path != False:
#         plt.savefig(save_path)
    
#     if show_result:
#         plt.show()
#     else:
#         plt.close(fig)

# 辅助函数：绘制三种规格的8维触觉数据图像在一张图标中
def visualize_3_tac(sim_Rowdata, sim_Predata, real_data, show_result=False, save_path=False):
    # 获取时间步长和特征数量
    time_steps = sim_Rowdata.shape[0]
    num_features = sim_Rowdata.shape[1]

    # 计算 tac_data1 的最大值和最小值
    data_min = np.min(sim_Predata)
    data_max = np.max(sim_Predata)
    
    # 计算统一的横坐标范围
    x_range = np.arange(time_steps)

    # 创建子图
    fig, axes = plt.subplots(num_features, 1, figsize=(10, 20), sharex=True)
    

    # 遍历每个特征并绘制图像
    for i in range(num_features):
        # 左侧 y 轴（tac_data1）
        ax1 = axes[i]
        ax1.plot(x_range, sim_Rowdata[:, i], color='blue', label=f'Feature {i+1} (sim_Rowdata)')
        ax1.plot(x_range, sim_Predata[:, i], color='red', label=f'Feature {i+1} (sim_Predata)')
        ax1.plot(x_range, real_data[:, i], color='green', label=f'Feature {i+1} (real_data)')

        ax1.set_ylim(data_min, data_max)

        ax1.legend()
        ax1.grid(True)
        

    plt.tight_layout()
    if save_path != False:
        plt.savefig(save_path)
    
    if show_result:
        plt.show()
    else:
        plt.close(fig)

class DynamicArrayVisualizer:
    def __init__(self, initial_array, kernel_size=1.0, vmin=None, vmax=None, save_path=None):
        # 验证输入有效性
        if len(initial_array) != 8:
            raise ValueError("必须输入8个数据点的数组")
        
        # 形状参数（根据新要求调整）
        self.rect_width = 20   # 矩形x轴长度
        self.rect_height = 23  # 矩形y轴高度
        self.circle_center = (self.rect_width/2, self.rect_height)  # 半圆圆心中点
        self.circle_radius = 10  # 按用户需求设定半径
        self.kernel_size = kernel_size

        # 新增颜色范围参数
        self.vmin = vmin
        self.vmax = vmax

        # 数据点坐标（保持原始位置）
        self.data_points = np.array([
            [4,9], [10,9], [16,9],    # 底部三列
            [4,17], [10,17], [16,17], # 中间层
            [7,25], [13,25]          # 顶部层（应与高度匹配）
        ])
        
        # 创建网格坐标（关键先行步骤）
        x = np.linspace(0, self.rect_width, 400)
        y_max = self.rect_height + self.circle_radius
        y = np.linspace(0, y_max, 600) 
        self.xi, self.yi = np.meshgrid(x, y)  # 生成坐标网格
        

        self.Z = np.full(self.xi.shape, np.nan)  # 必须在此处初始化

        # 创建区域掩模 （优化后的计算方式）
        # 矩形区域条件
        in_rectangle = (self.xi >= 0) & (self.xi <= self.rect_width) & \
                      (self.yi >= 0) & (self.yi <= self.rect_height)
        
        # 半圆区域条件（使用向量化计算）
        dx = self.xi - self.circle_center[0]
        dy = self.yi - self.circle_center[1]
        in_circle = (dx**2 + dy**2 <= self.circle_radius**2) & \
                   (self.yi >= self.rect_height)
        
        self.mask = in_rectangle | in_circle
        
        # 初始化图形参数
        self.fig, self.ax = plt.subplots(figsize=(8, 10))
        # 修改坐标轴设置
        self.ax.set(
            xlim=(0, self.rect_width), 
            ylim=(0, y_max),
            aspect='equal',
            xticks=[],       # 隐藏x轴刻度
            yticks=[],       # 隐藏y轴刻度
            frame_on=False   # 关闭坐标轴边框
        )
        
        # 颜色映射设置
        self.cmap = plt.cm.viridis.copy()
        self.cmap.set_bad(alpha=0)  # 无效区域透明化
        
        # 修改imshow调用，传入vmin和vmax
        self.heatmap = self.ax.imshow(
            self.Z,
            extent=[0, self.rect_width, 0, y_max],
            origin='lower',
            cmap=self.cmap,
            interpolation='bilinear',
            vmin=self.vmin,  # 新增参数
            vmax=self.vmax   # 新增参数
        )
        # plt.colorbar(self.heatmap, ax=self.ax)
        
        self.update(initial_array, save_path)
        
    def update(self, new_array, save_path= None):
        # 验证输入有效性
        if len(new_array) != 8:
            raise ValueError("需要输入8个元素的数据")
        
        # 创建插值器
        rbf = Rbf(
            self.data_points[:,0], 
            self.data_points[:,1], 
            new_array,
            function='gaussian',
            epsilon=self.kernel_size
        )
        
        # 过滤有效区域坐标
        valid_x = self.xi[self.mask]
        valid_y = self.yi[self.mask]
        
        # 执行插值运算
        self.Z[self.mask] = rbf(valid_x, valid_y)
        self.Z[~self.mask] = np.nan
        
        # 更新数据后，仅在未指定vmin/vmax时自动调整范围
        self.heatmap.set_data(self.Z)
        if self.vmin is None and self.vmax is None:
            self.heatmap.autoscale()
        if save_path:
            plt.savefig(save_path)
        # plt.pause(0.01)

    def destroy(self):
        plt.close(self.fig, bbox_inches='tight', pad_inches=0)

# 1d插值函数，用于将reality samples插值重采样成和simulation samples数据同样长度
def interpolate_array(input_array, aim_length):
    original_length, num_columns = input_array.shape
    interpolation_functions = []
    
    for i in range(num_columns):
        interp_func = interp1d(np.linspace(0, 1, original_length), input_array[:, i], kind='linear')
        interpolation_functions.append(interp_func)
    
    resampled_array = np.zeros((aim_length, num_columns))
    
    for i in range(num_columns):
        resampled_array[:, i] = interpolation_functions[i](np.linspace(0, 1, aim_length))
    
    return resampled_array

# 输入重采样好后的realarray并转换成和仿真中一样的顺序
def realOrder_2_simOrder(real_array):
    righet_order = [2, 1, 0, 5, 4, 3, 7, 6]
    return real_array[:, righet_order]

# MAIN:对比原始的仿真和现实中的训练数据
def mathch_vis_realANDsim(real_path, sim_path, output_root):
   
    for sim_file_name in os.listdir(sim_path):
        sample_id = sim_file_name.split('.')[0] # get number in 'x.pkl'

        # real_data
        real_data = load_pkl(os.path.join(real_path, f'{sample_id}.pkl'))['data'][23:-4]
        real_length = real_data.shape[0]
        real_data = realOrder_2_simOrder(real_data)

        # sim_data
        sim_data = load_pkl(os.path.join(sim_path, sim_file_name))
        sim_data = np.array([frame['tet_stress'][0] for frame in sim_data]) # 0 mean env 0       
        sim_length = sim_data.shape[0]
        sim_data = interpolate_array(sim_data, real_length)

        print(f'real data len:{real_length}, sim data len:{sim_length}')

        # save vis output
        save_vis_root = os.path.join(output_root, 'vis')
        if not os.path.exists(save_vis_root):
            os.makedirs(save_vis_root)
        save_vis_path = os.path.join(save_vis_root, f'{sample_id}.png')

        visualize_2_tac(sim_data, real_data, show_result=False, save_path=save_vis_path)
        
        # save to pkl
        save_data_root = os.path.join(output_root, 'data')
        if not os.path.exists(save_data_root):
            os.makedirs(save_data_root)   
        result_file = os.path.join(save_data_root, f'{sample_id}.pkl')
        output_result = {
                         'real': real_data,
                         'simulation': sim_data
                         }
        save_pkl(output_result, result_file)

# 绘制一段时间序列下所有对照好的sim pre数据和reality数据的热力图
def vis_time_series_data(pre_data_path, real_data_path, out_root):

    real_data = load_pkl(real_data_path)['data'][23:-4]
    real_data = realOrder_2_simOrder(real_data)
    real_length = real_data.shape[0]

    sim_data = load_pkl(pre_data_path)
    sim_data = interpolate_array(sim_data, real_length)

    if not os.path.exists(out_root):
        os.makedirs(out_root)
    
    vmin = np.min(real_data)
    vmax = np.max(real_data)

    real_save_path = os.path.join(out_root, f'real_{0}.png')
    sim_save_path = os.path.join(out_root, f'sim_{0}.png')

    real_vis = DynamicArrayVisualizer(real_data[0], kernel_size=3.5, vmin=vmin, vmax=vmax, save_path=real_save_path)
    sim_vis = DynamicArrayVisualizer(sim_data[0], kernel_size=3.5, vmin=vmin, vmax=vmax, save_path=sim_save_path)

    for frame_idx in range(real_length):
        
        real_save_path = os.path.join(out_root, f'real_{frame_idx}.png')
        sim_save_path = os.path.join(out_root, f'sim_{frame_idx}.png')

        real_vis.update(real_data[frame_idx], real_save_path)
        sim_vis.update(sim_data[frame_idx], sim_save_path)

# MAIN:匹配仿真和现实中多个indenter目录下的所有文件并且保存网络的训练数据道指定目录
def mathch_vis_ALLindenter_realANDsim(real_root, sim_root, output_root):
    '''
        real_root: real_root/1.xxx, real_root/2.xxx
        sim_root: 同上
    '''
    train_id = 0
    for indenter in os.listdir(real_root):
        indenter_path = os.path.join(real_root, indenter)
        for file_name in os.listdir(indenter_path):
            sample_id = int(file_name[:-4])
            real_file_path = os.path.join(indenter_path, file_name)
            sim_file_name = os.path.join(sim_root, indenter, file_name)
            
            # real data
            real_data = load_pkl(real_file_path)['data'][23:-4]
            real_length = real_data.shape[0]
            real_data = realOrder_2_simOrder(real_data)

            # sim data
            sim_data = load_pkl(sim_file_name)
            sim_data = np.array([frame['tet_stress'][0] for frame in sim_data])
            sim_data = interpolate_array(sim_data, real_length)

            # save vis output
            # save_vis_root = os.path.join(output_root, 'vis', indenter)
            # if not os.path.exists(save_vis_root):
            #     os.makedirs(save_vis_root)
            # save_vis_path = os.path.join(save_vis_root, f'{sample_id}.png')
            # visualize_2_tac(sim_data, real_data, show_result=False, save_path=save_vis_path)

            # save train data
            save_train_root = os.path.join(output_root, 'data')
            train_id += 1
            if not os.path.exists(save_train_root):
                os.makedirs(save_train_root)
            save_train_path = os.path.join(save_train_root, f'{train_id}.pkl')    
            save_data = {
                            'real': real_data,
                            'simulation': sim_data
            }
            save_pkl(save_data, save_train_path)

            print(f'{indenter}_{sample_id}: ok')

# MAIN:对比仿真数据的预测数据和现实中的训练数据
def vis_preANDreal(pre_data_root, train_data_root, output_root):
    for train_data_name in os.listdir(train_data_root):
        sample_id = train_data_name.split('.')[0]

        # real data load
        real_data = load_pkl(os.path.join(train_data_root, train_data_name))['real']
        real_length = real_data.shape[0]

        # sim row data load
        sim_data = load_pkl(os.path.join(train_data_root, train_data_name))['simulation']

        # sim pre data load
        pre_data_path = os.path.join(pre_data_root, f'{sample_id}.pkl')
        pre_data = load_pkl(pre_data_path)
        pre_data = interpolate_array(pre_data, real_length)

        # vis match result
        save_vis_path = os.path.join(output_root, f'{sample_id}.png')
        visualize_3_tac(sim_Rowdata=sim_data, sim_Predata=pre_data, real_data=real_data, show_result=False, save_path=save_vis_path)

# 可视化所有预测出来的数据和其对照的现实数据
def vis_ALL_preANDreal(pre_data_root, real_data_root, output_root):
    '''
        pre_data_root: root/1.xxx, root/2.xxx
    '''
    for indenter in os.listdir(pre_data_root):
        indenter_path = os.path.join(pre_data_root, indenter)
        # if indenter != '4_Big_triangle':
        #     continue
        for file_name in os.listdir(indenter_path):
            sample_id = int(file_name[:-4])

            real_path = os.path.join(real_data_root, indenter, file_name)
            real_data = load_pkl(real_path)['data'][23:-4]
            real_data = realOrder_2_simOrder(real_data)
            real_length = real_data.shape[0]

            pre_path = os.path.join(indenter_path, file_name)
            pre_data = load_pkl(pre_path)
            pre_data = interpolate_array(pre_data, real_length)


            # save vis output
            save_rbf_root = os.path.join(output_root, 'rbf', indenter)
            if not os.path.exists(save_rbf_root):
                os.makedirs(save_rbf_root)

            save_vis_sim_path = os.path.join(save_rbf_root, f'{sample_id}_sim.png')
            save_vis_real_path = os.path.join(save_rbf_root, f'{sample_id}_real.png')

            max_frame_idx = np.unravel_index(np.argmax(pre_data), pre_data.shape)[0]       
            # DynamicArrayVisualizer(pre_data[max_frame_idx], kernel_size=3.5, vmin=0, vmax=np.max(pre_data[max_frame_idx]), save_path=save_vis_sim_path)
            # DynamicArrayVisualizer(real_data[max_frame_idx], kernel_size=3.5, vmin=0, vmax=np.max(pre_data[max_frame_idx]), save_path=save_vis_real_path)

            # 原本用于绘制对比图的
            save_vis_root = os.path.join(output_root, 'wave', indenter)
            save_vis_path = os.path.join(save_vis_root, f'{sample_id}.png')
            visualize_2_tac(pre_data, real_data, show_result=False, save_path=save_vis_path)    


# 绘制现实中单个触觉图像
def vis_one_real_data(real_root):
    real_data = load_pkl(real_root)['data']
    real_data = realOrder_2_simOrder(real_data)
    visualize_tac(tac_data=real_data, show_result=True)

# MAIN: 处理并可视化一个路径下所有indenter的现实数据
def vis_real_data(real_root, result_root):
    for indenter_name in os.listdir(real_root):
        indenter_path = os.path.join(real_root, indenter_name)
        if os.path.isdir(indenter_path):
            
            for idx, real_file_name in enumerate(os.listdir(indenter_path)):
                sample_id = str(real_file_name.split('.')[0])

                # real_data
                real_data = load_pkl(os.path.join(indenter_path, f'{sample_id}.pkl'))['data'][25:]
                real_data = realOrder_2_simOrder(real_data)

                # save vis path
                save_vis_path = os.path.join(result_root, 'vis', indenter_name)
                if not os.path.exists(save_vis_path):
                    os.makedirs(save_vis_path)

                # save data path
                save_data_path = os.path.join(result_root, 'data', indenter_name)
                if not os.path.exists(save_data_path):
                    os.makedirs(save_data_path)

                # save vis output
                savePNG_path = os.path.join(save_vis_path, f'{sample_id}.png')
                visualize_tac(real_data, show_result=False, save_path=savePNG_path)

                # save to pkl
                savePKL_path = os.path.join(save_data_path, f'{sample_id}.pkl')
                save_pkl(real_data, savePKL_path)

                print(f'{indenter_name}: {idx} ok')

# 可视化一个路径下所有indenter的仿真数据的预测数据indenter的数据
def vis_pre_data(row_pre_root, out_root):

    for indenter_name in os.listdir(row_pre_root):
        indenter_path = os.path.join(row_pre_root, indenter_name)

        if os.path.isdir(indenter_path):

            # save path
            save_root = os.path.join(out_root, indenter_name)
            if not os.path.exists(save_root):
                os.makedirs(save_root)

            for sim_file_name in os.listdir(indenter_path):
                sample_id = str(sim_file_name.split('.')[0])

                sim_data= load_pkl(os.path.join(indenter_path, sim_file_name))

                # save vis output
                savePNG_path = os.path.join(save_root, f'{sample_id}.png')
                visualize_tac(sim_data, show_result=False, save_path=savePNG_path)
                print(f'{indenter_name}: {sample_id} ok')

# 可视化一个路径下所有仿真中的原始数据
def vis_sim_data(sim_root, out_root):

    for indenter_name in os.listdir(sim_root):
        indenter_path = os.path.join(sim_root, indenter_name)

        if os.path.isdir(indenter_path):

            # save path
            save_root = os.path.join(out_root, indenter_name)
            if not os.path.exists(save_root):
                os.makedirs(save_root)

            for sim_file_name in os.listdir(indenter_path):
                sample_id = str(sim_file_name.split('.')[0])

                sim_data= load_pkl(os.path.join(indenter_path, sim_file_name))
                sim_data = np.array([frame['tet_stress'][0] for frame in sim_data])

                # save vis output
                savePNG_path = os.path.join(save_root, f'{sample_id}.png')
                visualize_tac(sim_data, show_result=False, save_path=savePNG_path)
                print(f'{indenter_name}: {sample_id} ok')

def minus_file_name(file_root, number):
    for filename in os.listdir(file_root):
        file_id = int(filename[:-4])
        new_id = file_id - number
        new_file_name = os.path.join(file_root, f'{new_id}.pkl')
        old_file_name = os.path.join(file_root, f'{file_id}.pkl')

        os.rename(old_file_name, new_file_name)

def process_duplicate_timestamps(time_arr, data_arr):
    """处理重复时间戳并生成有效时间轴
    
    参数：
    time_arr : 原始时间数组（可能存在重复）
    data_arr : 对应的数据数组
    
    返回：
    (corrected_time, valid_data) 处理后的时间与数据
    """
    # 计算最小时间单位（基于原始数据精度）
    time_diff = np.diff(time_arr)
    min_interval = np.min(time_diff[time_diff > 0])
    epsilon = min_interval * 1e-6  # 微调量为最小间隔的百万分之一
    
    # 创建修正后的时间轴
    corrected_time = time_arr.copy().astype(np.float64)
    for i in range(1, len(corrected_time)):
        if corrected_time[i] <= corrected_time[i-1]:
            # 添加递增微调量
            corrected_time[i] = corrected_time[i-1] + epsilon
    
    diff = np.diff(corrected_time)
    # 验证修正结果
    return corrected_time, data_arr

def moving_average_filter(data, window_size):
    """
    实现一个简单的移动平均滤波器。
    
    参数:
    data: 输入的numpy数组。
    window_size: 滤波窗口大小。这个值应该是奇数以保证对称性。
    
    返回:
    numpy数组，经过滤波后的数据。
    """
    if window_size < 1:
        raise ValueError("Window size must be at least 1.")
    if window_size % 2 == 0:
        raise ValueError("Window size should be an odd number for symmetry.")
        
    # 边缘填充，使得边缘处也能计算平均值
    padding_size = window_size // 2
    padded_data = np.pad(data, padding_size, mode='edge')
    
    # 使用numpy的convolve函数实现卷积操作，完成移动平均滤波
    weights = np.ones(window_size) / window_size
    filtered_data = np.convolve(padded_data, weights, mode='valid')
    
    return filtered_data

def plot_dual_axis(tac_data, ft_data, output_path):
    # 数据预处理（保持不变）
    tac_data_aim = tac_data['data'][:, 5]
    tac_data_aim = tac_data_aim - tac_data_aim[0]
    ft_data['data'] = -(ft_data['data'] + 12002.4128814846)/98875
    ft_data['data'] = moving_average_filter(ft_data['data'], 117)
    ft_time, ft_values = process_duplicate_timestamps(
        ft_data['time'], ft_data['data'])
    
    tac_time, tac_values = process_duplicate_timestamps(
        tac_data['time'], tac_data_aim)
    
    # 插值计算（保持不变）
    interp_fn = interp1d(ft_time, ft_values,
                        kind='linear',
                        fill_value="extrapolate",
                        assume_sorted=True)
    ft_resampled = interp_fn(tac_time)[:-2]
    
    # 可视化输出
    fig, ax1 = plt.subplots(figsize=(12, 6))
    
    # 主坐标轴（触觉数据）
    ax1.plot(tac_time[:-2], tac_values[:-2], 
            color='blue', 
            label='Taxel Output(kPa)',
            linewidth=5)  # 加粗触觉数据曲线
    ax1.set_xlabel('Time (s)', fontsize=34)  # 设置X轴标签及其字体大小
    ax1.set_xlim([0, 7])
    
    # 设置左侧Y轴刻度字体大小和范围
    ax1.tick_params(axis='y', labelsize=34, color='blue', width=2)  # 加粗Y轴刻度线
    ax1.tick_params(axis='x', labelsize=34, width=2)  # 加粗X轴刻度线
    ax1.set_ylim([-0.5, 4])  # 设置左侧Y轴范围
    for label in ax1.get_yticklabels():
        label.set_color('blue')  # 设置每个刻度标签的颜色为蓝色
    
    # 加粗主坐标轴边框
    for axis in ['top', 'bottom', 'left', 'right']:
        ax1.spines[axis].set_linewidth(2)
    
    # 副坐标轴（力扭矩数据）
    ax2 = ax1.twinx()
    ax2.plot(tac_time[:-2], ft_resampled, 
            color='red', 
            label='Indentation Force (N)',
            linewidth=5)  # 加粗力扭矩数据曲线
    
    # 设置右侧Y轴刻度字体大小和范围
    ax2.tick_params(axis='y', labelsize=34, color='red', width=2)  # 加粗Y轴刻度线
    ax2.set_ylim([min(ft_resampled), max(ft_resampled)])  # 设置右侧Y轴范围
    for label in ax2.get_yticklabels():
        label.set_color('red')  # 设置每个刻度标签的颜色为红色
    
    # 加粗副坐标轴边框
    for axis in ['top', 'bottom', 'left', 'right']:
        ax2.spines[axis].set_linewidth(5)
    
    # 设置X轴范围
    ax2.set_ylim([-3.95, 30])  # 设置X轴范围
    
    # 如果需要调整图例字体大小
    lines, labels = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    
    # 保存图像
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close(fig)

from sklearn.metrics import r2_score
def plot_sensitivity_curve(data_points, figsize=(10, 10), save_path='sensitivity.png'):
    """
    绘制传感器灵敏度曲线
    
    参数：
    data_points : list of lists
        包含多个[力(N), 压强(kPa)]数据点的列表
    figsize : tuple, 可选
        画布尺寸，默认 (10, 6)
    save_path : str, 可选
        图片保存路径，默认不保存
    """
    # 数据转换和验证
    try:
        forces = np.array([p[0] for p in data_points])
        pressures = np.array([p[1] for p in data_points])
    except (IndexError, ValueError) as e:
        raise ValueError("输入数据格式错误，请确保每个子列表包含两个数值") from e

    # 线性回归拟合
    coeffs = np.polyfit(forces, pressures, 1)
    slope = coeffs[0]  # 灵敏度 (kPa/N)
    intercept = coeffs[1]
    predicted = np.polyval(coeffs, forces)
    r_squared = r2_score(pressures, predicted)

    # 创建画布
    plt.figure(figsize=figsize)
    
    # 绘制实际数据点
    plt.scatter(forces, pressures, 
                c='#e41a1c', 
                s=80,
                edgecolors='k',
                label='',
                zorder=3)

    # 绘制拟合直线
    fit_line, = plt.plot(forces, predicted,
                        linestyle='--',
                        color='#377eb8',
                        linewidth=7,
                        label=f'Linear (R²={r_squared:.3f})')

    # 坐标轴设置
    plt.xlabel('Indentation Force (N)', fontsize=36, labelpad=10)
    plt.ylabel('Taxel Output (kPa)', fontsize=36, labelpad=10)
    plt.title(f'Sensitivity Curve\nSlope: {slope:.2f} kPa/N', fontsize=36, pad=20)
    
    # 动态设置坐标范围
    x_pad = 0.05 * (np.max(forces) - np.min(forces))
    y_pad = 0.05 * (np.max(pressures) - np.min(pressures))
    plt.xlim(np.min(forces)-x_pad, np.max(forces)+x_pad)
    plt.ylim(np.min(pressures)-y_pad, np.max(pressures)+y_pad)

    # 添加网格和样式
    plt.grid(True, 
            linestyle='--', 
            alpha=0.7,
            zorder=0)
    plt.gca().set_axisbelow(True)
    plt.tick_params(axis='both', which='major', labelsize=30)  # 调整这个值以改变字体大小
    # 显示图例
    plt.legend(loc='upper left', frameon=True)

    # 添加拟合公式标注
    # equation_text = f'y = {slope:.2f}x + {intercept:.2f}'
    # plt.annotate(equation_text,
    #             xy=(0.05, 0.85),
    #             xycoords='axes fraction',
    #             fontsize=12,
    #             bbox=dict(boxstyle="round", 
    #                      fc="white", 
    #                      ec="#377eb8",
    #                      alpha=0.8))

    # 保存或显示图像
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"图像已保存至: {save_path}")
    else:
        plt.tight_layout()
        plt.show()

def cal_ALL_preANDreal(pre_data_root, real_data_root):
    '''
        pre_data_root: root/1.xxx, root/2.xxx
    '''
    true_data_list = []
    pre_data_list = []

    for indenter in os.listdir(pre_data_root):
        indenter_path = os.path.join(pre_data_root, indenter)
        # if indenter != '4_Big_triangle':
        #     continue
        for file_name in os.listdir(indenter_path):
            sample_id = int(file_name[:-4])

            real_path = os.path.join(real_data_root, indenter, file_name)
            sss = load_pkl(real_path)
            real_data = load_pkl(real_path)['data'][23:-4]
            real_data = realOrder_2_simOrder(real_data)
            real_length = real_data.shape[0]

            pre_path = os.path.join(indenter_path, file_name)
            pre_data = load_pkl(pre_path)
            pre_data = interpolate_array(pre_data, real_length)

            true_data_list.append(real_data)
            pre_data_list.append(pre_data)

    results = calculate_prediction_impact(true_data_list, pre_data_list)
    print(results)


def calculate_prediction_impact(true_data_list, pred_data_list):
    """
    计算预测结果与真实值的统计指标
    
    参数：
    true_data_list : List[np.array]
        真实值列表，每个元素为形状[time_length, 8]的数组
    pred_data_list : List[np.array]
        预测值列表，每个元素为形状[time_length, 8]的数组
    
    返回：
    dict : 包含以下键的字典
        - per_sample: 每个样本的详细指标
        - overall: 整体统计指标
    """
    # 输入校验
    assert len(true_data_list) == len(pred_data_list), "输入列表长度不一致"
    
    results = {
        'per_sample': {
            'average_errors': [],
            'impacts': [],
            'max_features': []
        },
        'overall': {
            'average_error': None,
            'average_impact': None
        }
    }

    for idx, (true_arr, pred_arr) in enumerate(zip(true_data_list, pred_data_list)):
        # 维度校验
        assert true_arr.ndim == 2 and pred_arr.ndim == 2, f"样本{idx}维度错误"
        assert true_arr.shape == pred_arr.shape, f"样本{idx}形状不匹配"
        assert true_arr.shape[1] == 8, f"样本{idx}特征维度错误"

        # 步骤1：确定关键特征维度
        feature_sums = np.sum(true_arr, axis=0)  # 各特征时间维度求和
        max_feature_idx = np.argmax(feature_sums)  # 取和最大的特征索引
        
        # 步骤2：提取关键维度数据
        true_feature = true_arr[:, max_feature_idx]
        pred_feature = pred_arr[:, max_feature_idx]
        
        # 步骤3：计算平均误差
        time_length = true_arr.shape[0]
        abs_errors = np.abs(true_feature - pred_feature)
        avg_error = np.sum(abs_errors) / time_length  # 等价于MAE
        
        # 步骤4：计算影响系数
        max_true_value = np.max(true_feature)
        impact = avg_error / max_true_value if max_true_value != 0 else 0
        
        # 记录结果
        results['per_sample']['average_errors'].append(avg_error)
        results['per_sample']['impacts'].append(impact)
        results['per_sample']['max_features'].append(max_feature_idx)

    # 计算整体指标
    if len(results['per_sample']['average_errors']) > 0:
        results['overall']['average_error'] = np.mean(results['per_sample']['average_errors'])
        results['overall']['average_impact'] = np.mean(results['per_sample']['impacts'])
    
    return results

# 绘制8个点的vt图
class CurveVisualizer:
    def __init__(self, min_val=0, max_val=15, x_length=200):
        self.min_val = min_val
        self.max_val = max_val
        self.x_length = x_length
        self.current_index = 0
        
        # 创建图形和子图
        self.fig, self.axes = plt.subplots(8, 1, figsize=(10, 22))
        self.fig.tight_layout(pad=3.0)
        
        # 初始化8条曲线
        self.lines = []
        for i, ax in enumerate(self.axes):
            line, = ax.plot([], [])
            ax.set_ylim(self.min_val, self.max_val)
            ax.set_xlim(0, self.x_length)
            ax.set_ylabel(f'Ch{i+1}')
            ax.grid(True)
            self.lines.append(line)
            
        plt.ion()  # 开启交互模式
        plt.show()

    def update(self, data):
        """更新8条曲线的数据"""
        if len(data) != 8:
            raise ValueError("输入数据长度必须为8")

        # 检查是否需要重置数据
        if self.current_index >= self.x_length:
            for line in self.lines:
                line.set_xdata([])
                line.set_ydata([])
            self.current_index = 0

        # 更新每条曲线
        for i in range(8):
            x = np.append(self.lines[i].get_xdata(), self.current_index)
            y = np.append(self.lines[i].get_ydata(), data[i])
            
            # 更新绘图数据
            self.lines[i].set_xdata(x)
            self.lines[i].set_ydata(y)
            
            # 自动调整x轴范围
            self.axes[i].set_xlim(
                max(0, self.current_index - self.x_length + 10),
                max(self.current_index + 10, self.x_length)
            )

        self.current_index += 1
        
        # 重绘图形
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()

    def close(self):
        """关闭图形窗口"""
        plt.close(self.fig)

import open3d as o3d
# 绘制动态的8维数据插值图像
from scipy.interpolate import Rbf
class TactileVisualizer:
    def __init__(self, scale_factor=3, grid_size=16):
        self.scale_factor = scale_factor
        self.grid_size = grid_size

        # 定义固定的传感器坐标（x, y）
        self.X = np.array([
            [4.064, 10.287, 16.637, 4.064, 10.287, 16.637, 6.985, 13.335],
            [-10.033, -10.033, -10.033, -17.653, -17.526, -17.526, -24.892, -24.892]
        ]).T

        # 创建插值网格
        x_min, x_max = np.min(self.X[:, 0]), np.max(self.X[:, 0])
        y_min, y_max = np.min(self.X[:, 1]), np.max(self.X[:, 1])
        self.x1, self.x2 = np.meshgrid(
            np.linspace(x_min, x_max, grid_size),
            np.linspace(y_min, y_max, grid_size)
        )

        # 初始化可视化窗口
        self.vis = o3d.visualization.Visualizer()
        self.vis.create_window()

        # 初始化点云
        self.points_cloud = o3d.geometry.PointCloud()
        initial_points = np.column_stack((self.X, np.zeros(len(self.X))))
        self.points_cloud.points = o3d.utility.Vector3dVector(initial_points)

        # 初始化网格
        vertices = np.column_stack((self.x1.ravel(), self.x2.ravel(), np.zeros(self.grid_size**2)))
        triangles = []
        for i in range(self.grid_size-1):
            for j in range(self.grid_size-1):
                triangles.append([i*self.grid_size+j, i*self.grid_size+j+1, (i+1)*self.grid_size+j])
                triangles.append([(i+1)*self.grid_size+j, i*self.grid_size+j+1, (i+1)*self.grid_size+j+1])
        
        self.mesh = o3d.geometry.TriangleMesh()
        self.mesh.vertices = o3d.utility.Vector3dVector(vertices)
        self.mesh.triangles = o3d.utility.Vector3iVector(triangles)
        self.mesh.compute_vertex_normals()

        # 添加几何体到场景
        self.vis.add_geometry(self.points_cloud)
        self.vis.add_geometry(self.mesh)

    def update(self, data):
        """更新可视化数据
        Args:
            data (np.ndarray): 形状为(8,)的传感器数值数组
        """
        if len(data) != 8:
            raise ValueError("输入数据长度必须为8")

        # 计算插值曲面
        rbf = Rbf(self.X[:, 0], self.X[:, 1], data, function='thin_plate')
        z_values = rbf(self.x1, self.x2) / self.scale_factor

        # 更新点云高度
        new_points = np.column_stack((self.X, data))
        self.points_cloud.points = o3d.utility.Vector3dVector(new_points)

        # 更新网格高度
        vertices = np.column_stack((self.x1.ravel(), self.x2.ravel(), z_values.ravel()))
        self.mesh.vertices = o3d.utility.Vector3dVector(vertices)
        self.mesh.compute_vertex_normals()

        # 刷新可视化
        self.vis.update_geometry(self.points_cloud)
        self.vis.update_geometry(self.mesh)
        self.vis.poll_events()
        self.vis.update_renderer()

    def close(self):
        """关闭可视化窗口"""
        self.vis.destroy_window()

if __name__ == '__main__':

    # # # - 读取一份现实采样数据并绘制8个力的v-t图 -
    # real_data = load_pkl('Network/train_data/simple_model/reality_cylinder/test4.pkl')['data'][25:]
    # visualize_real_tac(a1, True, False)

    # # - 读取仿真中收集到的一个原始触觉数据并绘制8个数据的v-t图 -
    # simu_data = load_pkl('Sample_data/Simulation/Row_data/exp3_test/cylinder/0.pkl')
    # tac_data = np.array([frame['tet_stress'][0] for frame in simu_data]) # 0 mean env 0
    # visualize_tac(tac_data, show_result=True, save_path=False)

    # - 读取仿真中预测数据的v-t图 -
    # simu_data = load_pkl('Sample_data/Simulation/Row_data/train_test/cylinder_pre/data/cylinder/2.pkl')
    # visualize_tac(simu_data, show_result=True, save_path=False) 

    # # - 读取现实中原始数据处理的预测数据的v-t图 -
    # simu_data = load_pkl('Sample_data/Simulation/Row_data/exp3_test/cylinder/test.pkl')['data'][25:]
    # tac_data = realOrder_2_simOrder(simu_data)
    # visualize_tac(simu_data, show_result=True, save_path=False)

    # # - 绘制根据仿真值插值后的真实值数据 - 
    # sim_length = tac_data.shape[0]
    # a1 = realOrder_2_simOrder(interpolate_array(real_data, sim_length))
    # visualize_tac(a1, True, False)

    # 使用示例: 对比仿真和真实数据，生成配对训练数据
    # Usage: match real and sim data, generate paired training data
    # mathch_vis_realANDsim(real_path='data/real/1_Cylinder', sim_path='data/sim/1_Cylinder', output_root='data/paired/1_Cylinder')
    pass

    # - 对比仿真的预测数据和真实的数据 -
    # vis_preANDreal(pre_data_root='Network/MLP/train_data/data/data/1_Cylinder', train_data_root='Network/MLP/train_data/data/cylinder', output_root='Network/MLP/train_data/cylinder_realVSpreVSsim')

    # # - test model -
    # for sample_id in range(65):
    #     data_path = os.path.join('Network/train_data/simple_model/train_data/', f'{sample_id}.pkl')
    #     save_path = os.path.join('Network/train_data/simple_model/test_data/', f'{sample_id}.npy')

    #     data = load_pkl(data_path)
    #     real_data = data['real']

    #     pre_data = np.load(save_path)

    #     vis_path = os.path.join('Network/train_data/simple_model/vis_output/test_model', f'{sample_id}.png')
    #     visualize_2_tac(pre_data, real_data, show_result=False, save_path=vis_path)

    # exp3 : - 绘制出仿真中原始的数据，在不同indenter下采样结果 -
    # vis_sim_data('Sample_data/Simulation/Row_data/exp3/data', 'Sample_data/Simulation/Row_data/exp3/vis')

    # exp3 : - 绘制出仿真中预测的数据，在不同indenter下采样结果 -
    # vis_pre_data(row_pre_root='Network/train_data/exp3_pre/data', out_root='Network/train_data/exp3_pre/vis')

    # exp3 : - 绘制出现实中预测的数据，在不同indenter下采样结果 -

    # 可视化一次采样结果
    # vis_one_real_data('Sample_data/Reality/exp3/7_Big_L/0.pkl')

    # a1 = load_pkl('Sample_data/Sample_list/1_Cylinder_MLP.pkl')
    # print(a1)

    ## 用于手动处理仿真中道现实中数据匹配的小细节
    # minus_file_name('Sample_data/Simulation/Row_data/exp3/data/7_Big_L', 576)

    # 新的结合了新的采样数据的MLP原始数据处理
    # mathch_vis_ALLindenter_realANDsim(real_root='Sample_data/Reality/MLP', sim_root='Sample_data/Simulation/Row_data/exp3/data', output_root='Network/MLP/train_data')

    # 新的结合了新的采样数据的MLP预测数据和原始数据进行比对
    # vis_ALL_preANDreal(pre_data_root='Network/MLP/data/sim_pre(for_classify)', real_data_root='Sample_data/Reality/MLP', output_root='Network/exp3/train_data/vis')

    # sim_data = load_pkl('Network/exp3/train_data/sim_pre/data/3_Big_cylinder/192.pkl')
    
    # visualizer = DynamicArrayVisualizer(sim_data[0], kernel_size=3, vmin=np.min(sim_data), vmax=np.max(sim_data))
    # # plt.pause(2)  # 观察初始状态
    
    # # 更新成随机数据
    # for idx, data in enumerate(sim_data):

    #     visualizer.update(data)
    #     plt.pause(0.01)
        
    # visualizer.destroy()

    # 为实验2 仿真的性能部分绘制图像
    # vis_time_series_data(pre_data_path='Network/MLP/data/sim_pre(for_classify)/1_Cylinder/130.pkl', real_data_path='Sample_data/Reality/MLP/1_Cylinder/130.pkl', out_root='temp/try2')

    # - exp 1-1 v-t图绘制 -
    # for i in range(4):
    #     ft_data = load_pkl(f'Sample_data/calibration/ft1/ft{i}.pkl')
    #     tac_data= load_pkl(f'Sample_data/calibration/ft1/tac{i}.pkl')
    #     plot_dual_axis(tac_data=tac_data, ft_data=ft_data, output_path=f'temp/exp1/ew{i}.png')

    
    # data_list = [[0.5,3.5],[0.5,3.47],[0.5,3.64],[0.5,3.45],[0.5,3.48],
    #              [1,7.06],[1,7.07],[1,6.95],[1,7.02],[1,6.99],
    #              [1.5,10.4],[1.5,10.8],[1.5,10.8],[1.5,10.9],[1.5,11.1],
    #              [2,14.5],[2,13.85],[2,14.5],[2,14.1],[2,13.9],
    #              [2.5,18.02],[2.5,18.13],[2.5,18.03],[2.5,18.02],[2.5,18.01],
    #              ]
    # plot_sensitivity_curve(data_list)

    # # 衡量一下目前预测数据和原始数据间的准确性
    # cal_ALL_preANDreal(pre_data_root='Network/MLP/data/sim_pre(for_classify)', real_data_root='Sample_data/Reality/MLP')

    # data_test = realOrder_2_simOrder(load_pkl('Sample_data/Reality/MLP/1_Cylinder/210.pkl')['data'])
    # tac_vis = TactileVisualizer()
    # data_vis = CurveVisualizer()
    # for i in data_test:
    #     tac_vis.update(i)
    #     data_vis.update(i)
    # tac_vis.close()
    # data_vis.close()