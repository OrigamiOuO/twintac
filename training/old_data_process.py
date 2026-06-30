'''
    处理simulation和reality采集程序采集到的原始数据

    # reality
        # sensor(TAC sensor):
        读取原始数据，返回去除bias(读取数据的第0帧的值)后的插值函数
        单独的可视化脚本
        # FT sensor:
        读取原始数据，返回减去bias(手动测得)后的插值函数
        单独的可视化脚本

    # simulation
        # 原始数据格式(sample_control.py中采集的)
        0  

'''

import math
import numpy as np
from scipy.interpolate import interp1d
from scipy.optimize import minimize
import pickle
import open3d as o3d
import time 
from scipy.interpolate import Rbf
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
import tkinter as tk
import threading
import time

def process_real_FTdata(file_path, FT_bias):
    """
    处理戳杆受力数据，返回减去特定值(ftsensor bias)后的插值函数和调整后的插值结果的平均值。
    
    参数:
    file_path (str): 戳杆受力数据文件的路径。
    FT_bias (float): 需要从受力数据中减去的值。
    
    返回:
    减去bias后的插值连续函数

    """
    time_data = []
    force_data = []

    with open(file_path, 'r') as f:
        lines = f.readlines()

        # 跳过前两行
        for line in lines[2:]:
            parts = line.split(" value: ")
            time = float(parts[0])
            forces = list(map(float, parts[1].strip()[1:-1].split(", ")))
            time_data.append(time)
            force_data.append(forces[2])  # 获取第三维的Z轴受力数据

    # 转换为numpy数组
    time_data = np.array(time_data)
    force_data = np.array(force_data)

    # 检查并移除重复的时间点
    unique_indices = np.unique(time_data, return_index=True)[1]
    sorted_indices = sorted(unique_indices)
    time_data_unique = time_data[sorted_indices]
    force_data_unique = force_data[sorted_indices]

    # 创建插值函数
    interpolation_function = interp1d(time_data_unique, force_data_unique, kind='linear', fill_value='extrapolate')

    # 新的数据点
    xnew = np.linspace(time_data_unique.min(), time_data_unique.max(), num=len(time_data_unique)*10)

    # 应用插值函数得到新的y值
    ynew = interpolation_function(xnew)

    # 减去特定值
    ynew_adjusted = ynew - FT_bias

    # 求调整后的插值结果的平均值
    average_adjusted = np.mean(ynew_adjusted)

    # 返回减去特定值后的插值函数
    adjusted_interpolation_function = interp1d(xnew, ynew_adjusted, kind='linear', fill_value='extrapolate')

    return adjusted_interpolation_function, average_adjusted, time_data[-1]

def process_real_sensor_data(file_path):
    """
    处理传感器八维数据，返回插值后的函数。
    
    参数:
    file_path (str): 传感器数据文件的路径。
    
    返回:
    list: 插值后的函数列表，包含8个插值函数。
    """
    time_data = []
    sensor_data = []

    with open(file_path, 'r') as f:
        lines = f.readlines()
        
        # 跳过前两行
        for line in lines[2:]:
            parts = line.split(" value: ")
            time = float(parts[0])
            sensors = list(map(float, parts[1].strip()[1:-1].split(", ")))
            time_data.append(time)
            sensor_data.append(sensors)

    # 转换为numpy数组
    time_data = np.array(time_data)
    sensor_data = np.array(sensor_data)

    # 从每一列数据中减去第一行的值
    baseline = sensor_data[0]  # 获取第一行作为基线
    sensor_data -= baseline
    
    # 创建插值函数列表
    interpolation_functions = [interp1d(time_data, sensor_data[:, i], kind='linear', fill_value='extrapolate') for i in range(8)]

    return interpolation_functions

# === simulation data ===

def read_simu_data(file_path):
    """
    读取仿真环境数据，返回被读入内存中的数据。
    
    参数:
    file_path (str): 仿真环境数据文件的路径。
    
    返回:
    dict: 读取到的仿真数据。
    """
    with open(file_path, 'rb') as f:
        data = pickle.load(f)

    print("读取成功！")
    print("键值包括：", list(data.keys()))
    for key in data.keys():
        print(f"{key} 中帧数据数量: {len(data[key])}")
        if len(data[key]) > 0:
            print(f"{key} 第一帧中环境数据数量: {len(data[key][0])}")
            print(f"{key} 第一帧第一个元素中数据数量: {len(data[key][0][0])}")

    return data

def match_simulation_to_real(real_interp_funcs, simu_data):
    """
    将虚拟环境数据与现实环境中的插值函数对应。
    
    参数:
    real_interp_funcs (list): 包含数量和sim_data数量相等的 现实数据插值函数 
    sim_data (dict): 虚拟环境中的数据，包含'net_force'键。
    
    返回:
    list: 每个环境对应的虚拟环境时间片上最接近的现实时刻的值。
    """
    # 处理虚拟环境中的数据
    sim_net_force = np.array(simu_data)[:, :, 1] # time_idx x env_idx(1) x 1 : frame x env x force_vec

    # 提取虚拟环境中的数据
    num_time_steps = sim_net_force.shape[0] # 350
    matched_times = [[] for _ in range(len(real_interp_funcs))] # 4 x 1 list 

    sim_force_avg_lis = np.mean(sim_net_force, axis=0) # 4 x 1

    # 对于每个虚拟环境时间片
    for t in range(num_time_steps):
        # 获取当前时间片在虚拟环境中四个环境的y轴受力数据
              
        # 对于每个现实环境插值函数
        for env_idx, interp_func_tuple in enumerate(real_interp_funcs):
            sim_y_forces = sim_net_force[t, env_idx]  # 1指取y轴受力 4 x 1
            # 定义目标函数，计算误差
            interp_func = interp_func_tuple[0] # 0 is the interp func, 1 is the avg
            real_force_avg = interp_func_tuple[1]
            all_time = interp_func_tuple[2]
            sim_force_avg = sim_force_avg_lis[env_idx]

            def objective(real_time):
                # 获取现实环境的z轴受力值
                real_force_value = interp_func(real_time) * sim_force_avg/real_force_avg

                # 计算虚拟与现实之间的误差
                return np.sum((real_force_value - sim_y_forces) ** 2)

            # 设置初始猜测值（即现实数据中最接近的这一时间片的时间点，目前直接设置 = 现实时间长度 x t_idx/num_time_steps ）

            initial_guess = all_time * float(t)/float(num_time_steps)  # 可根据实际情况调整

            # 最小化目标函数以找到最佳匹配时刻
            result = minimize(objective, initial_guess)
            matched_time = result.x[0]  # 提取匹配的时刻
            matched_times[env_idx].append(matched_time)

    return matched_times

def matchTimes2pointData(matchTimes, pointFuncList):
    # matchTimes = env_idx x time_idx
    # pointFuncList = env_idx
    num_pointDatas = len(matchTimes)
    if num_pointDatas != len(pointFuncList):
        print('== ERROR ==: mathTTimes2pointData. not equale times and pointfuncs')
        return
    else:
        point_datas = []
        for env_matchTime, env_pointFunc in zip(matchTimes, pointFuncList):
            env_point_datas = []
            for time in env_matchTime:
                time_env_pointData = []
                for sensor_idx in env_pointFunc:
                    time_env_pointData.append(sensor_idx(time))
                env_point_datas.append(time_env_pointData)
            point_datas.append(env_point_datas)
        point_datas = np.array(point_datas)
        print(point_datas.shape)
        return point_datas

def save_trainData(matchSensorDatas, matchPointDatas, sensorDataPath, pointDataPath):
    # check the dimensions of the input data and save it to the file
    # input:
        # matchSensorDatas: (np.array) env x timeSteps x 8(sensor info)
        # matchPointDatas: (np.array) env x timeSteps x num_point x 4(xyz + stress)
    
    if len(matchSensorDatas) != len(matchPointDatas): # timeSteps
        if matchSensorDatas[0].shape[0] != matchPointDatas[0].shape[0]: # env

            print('error, shape fault')
            return
            
    file=open(sensorDataPath, 'wb')
    pickle.dump(matchSensorDatas,file)
    file.close()

    file=open(pointDataPath, 'wb')
    pickle.dump(matchPointDatas,file)
    file.close()
    
    print('save success')
    return

def combine_SimuForcePos(simulationData):
    # read simulation row data and return deal data
    # get the point force and point pos to build the results
    pointData_force  = np.array(simulationData['force']) # time_steps x env_idx
    pointData_force = np.expand_dims(pointData_force, axis=-1)  # time_steps x env_idx x 1
    pointData_pos = np.array(simulationData['position']) # time_steps x env_idx x 3 (xyz
    print("point_shape", pointData_force.shape)
    print("pos_shape", pointData_pos.shape)
    combined_array = np.concatenate([pointData_pos,pointData_force], axis=3) # time_steps x env_idx x 4 (fxyz)
    print("combined simulation point data info:")
    print(" == time_num: ", combined_array.shape[0])
    print(" == env_num: ", combined_array.shape[1])
    print(" == point_num: ", combined_array.shape[2])
    print(" == point_info: ", combined_array.shape[3])
    return combined_array

def train_data_prepare():
    '''
        将现实和虚拟中数据一一对应组成可以用于pytorch训练用的数据格式
        每一组输出的数据是在 一个采样点 用一种indenter 一种采样频率 一种采样采样幅值 对应的两种数据（点云和传感器信息）
        TODO 1:之后可能还有多种运动方式需要完善
        TODO 2:仍然保留一个simu data中有多个环境的可能，但目前写法就是一组real数据对应simu数据
        sensor_info + point_info

        具体实现思路：
            1.用FTsensor数据插值后的数据和simultaion中的FTsensor数据进行匹配，得到每一个simulation数据对应的现实中时间点index TODO:可能需要将匹配结果画一副图出来
            2.使用上述的index从TACsensor插值好的数据中选出对应时间点的数据
            3.使用2.中的数据和simulation中的数据一一对应好，组成一组数据存储好，这就是网络训练将要使用的一组数据
    '''
    # 目前写法是返回的数据为 一组(只有一个环境)对应的 reality data & simulation data
    force_bias_list = [942222.0159230477, 540411.9737106275, -1015743.5932499752, -1268663.022538315, 435369.21815993]
    for force_bias, indenter_name in zip(force_bias_list, ['cylinder', 'big_cylinder', 'cube', 'cube_90', 'cube_cylinder']):
        for pose_id in range(7):

            # data list
            sensor_data_list = []
            point_data_list = []
            
            # save path
            # sensor_data_path = indenter_name + '/sensor_info' + str(pose_id) + '.pkl'
            # point_data_path = indenter_name + '/point_info' + str(pose_id) + '.pkl'
            
            for sample_id, id in enumerate([['.0',1,3]]):
                # 先用 TAC data 和 simulation 中的 net_force 找出 matchTimes
                reality_FTdata = process_real_FTdata('Sample_data/Reality/' + indenter_name + '/FT' + str(pose_id) + '.' + str(sample_id + 4) + '.txt',force_bias)

                simu_path = 'Sample_data/Simulation/Deal_data/' + indenter_name + '/' + str(pose_id) + id[0] + '_fre' + str(id[2]) + '_sca' + str(id[1]) + '.pkl'
                simulation_data = read_simu_data(simu_path)

                # match times: [num_time_steps x 1], every element is a time_step
                match_times = match_simulation_to_real([reality_FTdata], simulation_data['net_force']) # [ env_idx(1) x time_idx ]
                
                real_TAC_path = 'Sample_data/Reality/' + indenter_name + '/TAC' + str(pose_id) + '.' + str(sample_id + 4)  + '.txt'
                real_Tac_interp_funcs = process_real_sensor_data(real_TAC_path)

                # 用 match_times 作为信息指导 simu data 和 TAC data 进行匹配，返回为训练用数据
   
                real_sensor_data = matchTimes2pointData(match_times, [real_Tac_interp_funcs])
                real_aim_path = indenter_name + '/sensor_info' + str(pose_id) + id[0] + '_fre' + str(id[2]) + '_sca' + str(id[1]) + '.pkl'
                simu_point_data = combine_SimuForcePos(simulation_data)
                simu_aim_path = indenter_name + '/point_info' + str(pose_id) + id[0] + '_fre' + str(id[2]) + '_sca' + str(id[1]) + '.pkl'

                # TODO: 保存的数据格式还可以写的更优雅一点
                save_real_sensro_data = real_sensor_data[0]
                save_simu_point_data = simu_point_data[:,0,::10]
                print(save_real_sensro_data.shape)
                print(save_simu_point_data.shape)
                # sensor_data_list.append(save_real_sensro_data)
                # point_data_list.append(save_simu_point_data)
                # save_trainData(save_real_sensro_data,save_simu_point_data, 'Network_training/test_data/' + real_aim_path , 'Network_training/test_data/' + simu_aim_path )
                vis_simu_real_data(save_simu_point_data, save_real_sensro_data)
                # simulation 
            # save_trainData(sensor_data_list, point_data_list, 'Network_training/test_data/' + sensor_data_path, 'Network_training/test_data/' + point_data_path)

def vis_simu_real_data(point_data, sensor_data):
    """
        input: 两个单一环境中time_idx 对应好的point和sensor信息
            sensor_data: [time_idx, point_info]
            point_data: dict, keys = ['net_force', 'force', 'position']
                ['net_force'][time_idx, env_idx] = 1 x 1
                ['force'][time_idx, env_idx, elem_idx] = 1 x 1
                ['position'][time_idx, env_idx, elem_idx] = 3 x 1
        
        开启两个窗口，逐帧(time_idx)绘制出point和sensor变化，用于可视化效果
        目前用于检验训练用数据是否对齐准确
    """
    
    # if len(point_data) != len(sensor_data):
    #     print("== vis_simu_real_data == :error, point data and sensor data time_idx not equal")

    # init for simu point
    init_points = point_data[0]
    point_vis, point_point_cloud = create_point_vis(init_points)

    # init for real TAC sensor
    init_TAC = sensor_data[0]
    TAC_vis, TAC_mesh, TAC_points = create_TAC_vis(init_TAC)

    for point, sensor in zip(point_data, sensor_data):
        update_point_vis(point_vis, point_point_cloud, point)
        TAC_delat_data = sensor - init_TAC
        update_TAC_vis(TAC_vis, TAC_mesh, TAC_points, TAC_delat_data)

def vis_real_data(sensor_data):
    # init for real TAC sensor
    init_TAC = sensor_data[0]
    TAC_vis, TAC_mesh, TAC_points = create_TAC_vis(init_TAC)

    for sensor in sensor_data:
        TAC_delat_data = sensor - init_TAC
        update_TAC_vis(TAC_vis, TAC_mesh, TAC_points, TAC_delat_data) 

def vis_2sensor_data(sensor_data1, sensor_data2):
    init_TAC1 = sensor_data1[0]
    TAC_vis1, TAC_mesh1, TAC_points1 = create_TAC_vis(init_TAC1)

    init_TAC2 = sensor_data2[0]
    TAC_vis2, TAC_mesh2, TAC_points2 = create_TAC_vis(init_TAC2)

    for sensor1, sensor2 in zip(sensor_data1, sensor_data2):
        TAC_delat_data1 = sensor1 - init_TAC1
        update_TAC_vis(TAC_vis1, TAC_mesh1, TAC_points1, TAC_delat_data1)

        TAC_delat_data2 = sensor2 - init_TAC2
        update_TAC_vis(TAC_vis2, TAC_mesh2, TAC_points2, TAC_delat_data2)

        time.sleep(0.1)

# -- main function --
def vis_two_data():
    with open("Network_training/test_data/cylinder/point_info1.0_fre3_sca1.pkl", 'rb') as f:
        simu_data = pickle.load(f)
    with open("Network_training/test_data/cylinder/sensor_info1.0_fre3_sca1.pkl", 'rb') as f:
        real_data = pickle.load(f)
    print(simu_data.shape)
    print(real_data.shape)
    vis_simu_real_data(simu_data, real_data)

def vis_predict_data():
    """
        input: [frame_idx, sensor_info]
    """
    with open("Network_training/test_data/cylinder/sensor_info2.2_fre3_sca2.pkl", 'rb') as f:
        sensor_data1 = pickle.load(f)
    with open("Network_training/test_results/processed_sensor_info1.pkl", 'rb') as f:
        sensor_data2 = pickle.load(f) 
    vis_2sensor_data(sensor_data1, sensor_data2)

def vis_function():

    with open("Network_training/test_data/cylinder/point_info1.0_fre3_sca1.pkl", 'rb') as f:
        sim_data = pickle.load(f)
    with open("Network_training/test_data/cylinder/sensor_info1.0_fre3_sca1.pkl", 'rb') as f:
        real_data = pickle.load(f)
    vis_sim_real_data2(sim_data, real_data)

# sup function
def vis_sim_real_data2(sim_data, real_data):
    # fig, ax = plt.subplots()
    # draw_axes(ax)
    # draw_geometry(ax)
    # draw_random_point(ax, 23.442, 14.525, 'circle')
    data = real_data
    fig = plt.figure(figsize=(10, 20))  # figsize是可选的，用于设置图形的大小
    
    # 循环创建8个子图
    for i in range(8):
        ax = fig.add_subplot(8, 1, i+1)  # 8行1列的第i+1个子图
        ax.plot(data[:, i], 'r-')  # 绘制第i列的数据
        ax.set_ylim(-10, 150)  # 设置每个子图的y轴范围

        # 可以设置每个子图的标题
        ax.set_title(f'Subplot {i+1}')

        # 设置x轴和y轴的标签（只在最后一个子图设置x轴标签）
        if i == 7:
            ax.set_xlabel('Index')
        ax.set_ylabel(f'Data {i+1}')

    # 调整子图之间的间距
    plt.tight_layout()

    # 显示图形
    plt.show()
    current_value_1 = 0
    global current_value
    vis, point = create_point_vis(sim_data[0])
    thread_3 = threading.Thread(target=thread_function_3)
    thread_3.start()
    
    while True:
        # if current_value_1 != current_value:
        update_point_vis(vis,point, sim_data[current_value_1])
        current_value_1 = current_value
    thread_3.join()
    # for i in sim_data:
    #     update_point_vis(vis, point, i)

current_value = 0
max_value = 350
# 第三个线程要执行的函数，创建窗口并更新数字
def thread_function_3():
    global current_value
    root = tk.Tk()
    root.title("Control Panel")

    # 创建一个标签显示当前值
    value_label = tk.Label(root, text="0", font=("Arial", 24))
    value_label.pack()
    
    def update_value(delta):
        global current_value
        new_value = current_value + delta
        if 0 <= new_value <= max_value:
            current_value = new_value
            value_label.config(text=str(current_value))
        else:
            print("Value out of range")

    # 绑定键盘事件
    def on_key_press(event):
        if event.keysym == 'Right':
            update_value(1)
        elif event.keysym == 'Left':
            update_value(-1)

    root.bind('<KeyPress>', on_key_press)

    # 启动事件循环
    root.mainloop()

def key_event(event, vis, point_cloud, data, idx):
    if event.key == 'right':
        idx[0] = (idx[0] + 1) % len(data)
    elif event.key == 'left':
        idx[0] = (idx[0] - 1) % len(data)
    update_point_vis(vis, point_cloud, data, idx[0])
    plt.title(f'Current idx: {idx[0]}')

def draw_axes(ax):
    """绘制坐标轴的正方向"""
    ax.arrow(0, 0, 40, 0, head_width=1, head_length=2, fc='black', ec='black')  # x轴
    ax.arrow(0, 0, 0, 40, head_width=1, head_length=2, fc='black', ec='black')  # y轴
    ax.set_xlim(-3, 50)
    ax.set_ylim(-3, 50)
    ax.set_aspect('equal', adjustable='datalim')

def draw_geometry(ax):
    """绘制外部和内部图形"""
    outer_rect_width = 26
    outer_rect_height = 23
    shell_thickness = 1.5
    # 外部矩形和半圆
    rect = plt.Rectangle((0, 0), outer_rect_width, outer_rect_height, fill=False, color='blue', linewidth=2)
    ax.add_patch(rect)
    theta = [math.radians(angle) for angle in range(0, 181)]
    x = [outer_rect_width / 2 * math.cos(t) + outer_rect_width / 2 for t in theta]
    y = [outer_rect_width / 2 * math.sin(t) + outer_rect_height for t in theta]
    ax.plot(x, y, color='blue', linewidth=2)

    # 内部矩形和半圆
    inner_rect_width = outer_rect_width - 2 * shell_thickness
    inner_rect_height = outer_rect_height - 1 * shell_thickness
    rect_inner = plt.Rectangle((shell_thickness, shell_thickness),
                                inner_rect_width, inner_rect_height, fill=False, color='blue', linewidth=2)
    ax.add_patch(rect_inner)
    inner_x = [(inner_rect_width / 2) * math.cos(t) + inner_rect_width / 2 + shell_thickness for t in theta]
    inner_y = [(inner_rect_width / 2) * math.sin(t) + inner_rect_height + shell_thickness for t in theta]
    ax.plot(inner_x, inner_y, color='blue', linewidth=2)

def draw_random_point(ax, x, y, shape, **kwargs):
    """绘制随机点的图形"""
    if shape == "circle":
        circle = plt.Circle((x, y), 2.5, color='red', fill=True)
        ax.add_patch(circle)
    elif shape == "triangle":
        side = kwargs.get("side", 7)
        angle = kwargs.get("angle", 0)
        vertices = []
        for i in range(3):
            theta = angle + i * 2 * math.pi / 3
            vertices.append((x + side * math.cos(theta), y + side * math.sin(theta)))
        triangle = plt.Polygon(vertices, color='red', fill=True)
        ax.add_patch(triangle)
    elif shape == "rectangle":
        short_side = kwargs.get("short_side", 5)
        long_side = kwargs.get("long_side", 8)
        angle = 0
        dx = long_side / 2
        dy = short_side / 2
        corners = [
            (-dx, -dy), (dx, -dy), (dx, dy), (-dx, dy)
        ]
        rotated_corners = [
            (x + c[0] * math.cos(angle) - c[1] * math.sin(angle),
             y + c[0] * math.sin(angle) + c[1] * math.cos(angle))
            for c in corners
        ]
        rect = plt.Polygon(rotated_corners, color='red', fill=True)
        ax.add_patch(rect)

# simulation data

def create_point_vis(init_points):
    vis = o3d.visualization.Visualizer()
    vis.create_window()

    point_cloud = o3d.geometry.PointCloud()
    initial_points = init_points[:, :3]
    initial_force = init_points[:, 3]
    initial_colors = custom_color_mapping(initial_force)
    point_cloud.points = o3d.utility.Vector3dVector(initial_points)
    point_cloud.colors = o3d.utility.Vector3dVector(initial_colors)
    vis.add_geometry(point_cloud)

    return vis, point_cloud

def update_point_vis(vis, point_cloud, new_points):
    
    points = new_points[:, :3]
    force = new_points[:, 3]
    colors = custom_color_mapping(force)

    point_cloud.points = o3d.utility.Vector3dVector(points)
    point_cloud.colors = o3d.utility.Vector3dVector(colors)

    vis.update_geometry(point_cloud)
    vis.poll_events()
    vis.update_renderer()
    time.sleep(0.1)

def custom_color_mapping(values):
    colors = np.zeros((len(values), 3))  # 初始化颜色矩阵

    for i, val in enumerate(values):
        if val <= 200:
            # 对应 0 到 200 的范围，颜色接近，可以从浅蓝色到深蓝色
            ratio = val / 200  # 正规化到 [0, 1] 之间
            colors[i] = [0.0, 0.0, 0.5 + 0.5 * ratio]  # 从浅蓝(0,0,0.5)到深蓝(0,0,1.0)
        
        elif 200 < val <= 1000:
            # 对应 200 到 1000 的范围，线性映射从蓝色到绿色
            ratio = (val - 200) / (1000 - 200)  # 正规化到 [0, 1] 之间
            colors[i] = [0.0, ratio, 1.0 - ratio]  # 从蓝(0, 0, 1)到绿(0, 1, 0)
        
        elif 1000 < val <= 20000:
            # 对应 1000 到 20000 的范围，线性映射从绿色到红色
            ratio = (val - 1000) / (20000 - 1000)  # 正规化到 [0, 1] 之间
            colors[i] = [ratio, 1.0 - ratio, 0.0]  # 从绿(0, 1, 0)到红(1, 0, 0)

    return colors

# reality data
def create_TAC_vis(init_tac):
    # 8 point init
    points_coords = np.array([
        [1, 1], [3, 1], [5, 1], [1, 3], [3, 3], [5, 3], [2, 5], [4, 5]
    ])
    points = o3d.geometry.PointCloud()
    points.points = o3d.utility.Vector3dVector(np.column_stack((points_coords, np.zeros(8))))

    # grid init
    grid_size = 25
    x = np.linspace(0, 5, grid_size)
    y = np.linspace(0, 5, grid_size)
    x, y = np.meshgrid(x, y)

    # mesh face init
    vertices = np.column_stack((x.ravel(), y.ravel(), np.zeros(grid_size * grid_size)))
    faces = []
    for i in range(grid_size - 1):
        for j in range(grid_size - 1):
            faces.append([i * grid_size + j, i * grid_size + (j + 1), (i + 1) * grid_size + j])
            faces.append([(i + 1) * grid_size + j, i * grid_size + (j + 1), (i + 1) * grid_size + (j + 1)])
    faces = np.array(faces)

    # open3d mesh
    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(vertices)
    mesh.triangles = o3d.utility.Vector3iVector(faces)
    mesh.compute_vertex_normals()

    vis = o3d.visualization.Visualizer()
    vis.create_window()
    vis.add_geometry(points)
    vis.add_geometry(mesh)

    return vis, mesh ,points

def update_TAC_vis(vis, mesh, points, delta_tac_data):
    # coords
    points_coords = np.array([
        [1, 1], [3, 1], [5, 1], [1, 3], [3, 3], [5, 3], [2, 5], [4, 5]
    ])
    grid_size = 25
    x = np.linspace(0, 5, grid_size)
    y = np.linspace(0, 5, grid_size)
    x, y = np.meshgrid(x, y)

    # scale factor
    scale_factor = 1
    # RBF

    rbf = Rbf(points_coords[:, 0], points_coords[:, 1], delta_tac_data, function='thin_plate')
    y_pred = rbf(x, y) / scale_factor

    # 更新可视化
    vertices = np.column_stack((x.ravel(), y.ravel(), y_pred.ravel()))
    mesh.vertices = o3d.utility.Vector3dVector(vertices)
    mesh.compute_vertex_normals()

    y_values = np.zeros(8)
    y_values = y_values + np.mean(y_pred)  # 为了演示，这里简单地用平均值填充 y_values
    points.points = o3d.utility.Vector3dVector(np.column_stack((points_coords, y_values)))

    vis.update_geometry(points)
    vis.update_geometry(mesh)
    vis.poll_events()
    vis.update_renderer()    

def read_pkl(filepath):
    with open(filepath, 'rb') as f:
        file = pickle.load(f)
    return file

def test_sample_data():
    for pose_id in ['0', '1', '2', '3', '4', '5', '6', '7']:
        for sample_id in ['0', '1', '2', '3']:
            sample_name = pose_id + '.' + sample_id + '.pkl'
            row_data_path = 'Sample_data/Simulation/Row_data/cylinder/' + sample_name
            row_data = read_pkl(row_data_path)
            array = np.array([elem['tet_stress'][0] for elem in row_data])
            # 确定横坐标范围
            x = np.arange(array.shape[0])  # 使用数组第一个维度的索引作为横坐标
            # 确定纵坐标范围
            y_min = array.min()
            y_max = array.max()  
            # frame_num = len(row_data)
            # 创建一个包含8个子图的图形窗口
            fig, axes = plt.subplots(8, 1, figsize=(10, 16), sharex=True, sharey=True)

            # 绘制8个折线图
            for i, ax in enumerate(axes):
                ax.plot(x, array[:, i], label=f'Line {i+1}')
                ax.set_xlim(x[0], x[-1])  # 设置横坐标范围
                ax.set_ylim(y_min, y_max)  # 设置纵坐标范围
                ax.grid(True)  # 显示网格
                ax.legend(loc='upper right')  # 显示图例

            # 调整子图之间的间距
            plt.tight_layout()

            # 显示图形
            plt.show()

            

if __name__ == '__main__':
    # test_sample_data()
    vis_two_data()
  