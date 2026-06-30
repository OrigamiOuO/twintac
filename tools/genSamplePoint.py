"""
    用于生成现实和虚拟中采样点的脚本
    生成现实中的采样点时
"""
import matplotlib.pyplot as plt
import numpy as np

# ===== 辅助函数 =====

def toReal(sample_list):
    real_sample_list =copy.deepcopy(sample_list)
    for idx, sample in enumerate(real_sample_list):
        sample['sample_place'][0] += 10.0
        sample['sample_place'][1] += 15.0

    return real_sample_list

def Simto(sample_list):
    '''
        用于将多次采样生成的sample_list转换成当前脚本可用的坐标正确，旋转正确的sim中的采样点
    '''  
    sim_sample_list = sample_list.copy()
    for idx, sample in enumerate(sim_sample_list):
        # 使原点坐标由此脚本生成点坐标更改到采样环境下坐标点
        sample['sample_place'][0] += 11.5
        sample['sample_place'][1] += 16.5

        # 更改旋转角度使其符合仿真环境
        if sample['name'] == 'triangle':
            sample['sample_place'][2] -= 60

    return sim_sample_list

import copy
def toSim(sample_list):
    '''
        用于将此脚本生成的sample_list转换成坐标正确，旋转正确的sim中的采样点

        sim中采样是从中点开始，因此x和y都要加一个bias
    '''
    sim_sample_list =copy.deepcopy(sample_list)
    for idx, sample in enumerate(sim_sample_list):
        # 使原点坐标由此脚本生成点坐标更改到采样环境下坐标点
        sample['sample_place'][0] -= 11.5
        sample['sample_place'][1] -= 16.5

        # 更改旋转角度使其符合仿真环境
        if sample['name'] == 'triangle':
            sample['sample_place'][2] += 60
        elif sample['name'] == 'cube':
            sample['sample_place'][2] += 90

    return sim_sample_list

# --- 文件处理函数 ---
import pickle

def save_list(sample_list, filename):
    with open(filename, 'wb') as pickle_file:
        pickle.dump(sample_list, pickle_file)

def read_list(aim_path):
    with open(aim_path, 'rb') as file:  # 'rb' 表示以二进制方式读取
        data = pickle.load(file)  # 使用 pickle.load() 反序列化数据
    return data

# --- 绘图函数 ---
def vis_data(aim_path):
    shape = {
        "rectangle": {
            "width": 23,
            "height": 20,
        },
        "semi_circle": {
            "radius": 11.5,
            "center_x": 23 / 2,
            "center_y": 20,
        }
    }
    
    data = read_list(aim_path)
    new_data = Simto(data)
    draw_shape(shape, new_data)

# 辅助函数：旋转多边形顶点
def rotate_vertices(vertices, center, angle):
    """
    按指定角度旋转多边形的顶点。
    
    参数：
    - vertices: 多边形顶点列表 [(x1, y1), (x2, y2), ...]
    - center: 旋转中心 (cx, cy)
    - angle: 旋转角度（以度为单位）
    
    返回：
    - 旋转后的顶点列表
    """
    cx, cy = center
    angle_rad = np.radians(angle)  # 转换为弧度
    rotated_vertices = []
    for x, y in vertices:
        dx, dy = x - cx, y - cy  # 平移到原点
        new_x = cx + (dx * np.cos(angle_rad) - dy * np.sin(angle_rad))
        new_y = cy + (dx * np.sin(angle_rad) + dy * np.cos(angle_rad))
        rotated_vertices.append((new_x, new_y))
    return rotated_vertices

from matplotlib.patches import Polygon, Circle

def draw_point(ax, sample_place, shape_type):
    '''
        在指定的位置绘制指定的图形点
        - ax: matplotlib 的轴对象
        - sample_place: list，长度为3，第1、2个元素为xy坐标，第3个为旋转角度(0-360)
        - shape_type: str，可选'cylinder', 'big_cylinder', 'triangle', 'cube', 'cube_cylinder', 
    '''
    x, y, rotation = sample_place  # 提取坐标和旋转角度
    if shape_type == 'cylinder':  # 圆形
        radius = 2.5 # 半径
        circle = Circle((x, y), radius, edgecolor='#000000', facecolor='lightblue')
        ax.add_patch(circle)

    elif shape_type == 'triangle':  # 等边三角形
        side_length = 7
        h = np.sqrt(3) / 2 * side_length  # 高度
        vertices = [
            (x - side_length / 2, y - h / 3),  # 左下角
            (x + side_length / 2, y - h / 3),  # 右下角
            (x, y + 2 * h / 3)                # 顶点
        ]
        # 旋转三角形顶点
        vertices = rotate_vertices(vertices, (x, y), sample_place[2])
        triangle = Polygon(vertices, closed=True, edgecolor='#000000', facecolor='#ACD78E')
        ax.add_patch(triangle)

    elif shape_type == 'cube':  # 矩形
        width = 5
        height = 8

        # 定义矩形四个顶点相对中心的坐标
        corners = np.array([
            [-width / 2, -height / 2],
            [width / 2, -height / 2],
            [width / 2, height / 2],
            [-width / 2, height / 2]
        ])

        # 创建旋转矩阵
        theta = np.radians(rotation)  # 将角度转换为弧度
        rotation_matrix = np.array([
            [np.cos(theta), -np.sin(theta)],
            [np.sin(theta), np.cos(theta)]
        ])

        # 应用旋转矩阵到每个顶点
        rotated_corners = np.dot(corners, rotation_matrix)

        # 将旋转后的矩形移动到指定中心位置
        rotated_corners[:, 0] += x
        rotated_corners[:, 1] += y

        # 创建矩形的多边形并填充颜色
        rectangle = Polygon(rotated_corners, closed=True, edgecolor='blue', facecolor='lightblue')
        ax.add_patch(rectangle)

    elif shape_type == 'big_cylinder':  # 更大的圆形
        radius = 5
        circle = Circle((x, y), radius, edgecolor='blue', facecolor='lightblue')
        ax.add_patch(circle)
    
def draw_shape(shape, sample_list, sensor_place = None):
    '''
        根据输入的shape来绘制出一个图像，并在指定位置画出sensor位置和采样位置
    '''
    # 提取长方形的参数
    rect_width = shape["rectangle"]["width"]
    rect_height = shape["rectangle"]["height"]
    
    # 提取半圆的参数
    semi_circle_radius = shape["semi_circle"]["radius"]
    semi_circle_center_x = shape["semi_circle"]["center_x"]
    semi_circle_center_y = shape["semi_circle"]["center_y"]
    
    # 创建一个图形和一个坐标轴
    fig, ax = plt.subplots()
    
    # 1. 画长方形
    rect = plt.Rectangle((0, 0), rect_width, rect_height, color='#BFDBEF', alpha=0.5)
    ax.add_patch(rect)
    
    # 2. 画半圆
    # 半圆的角度范围是从0到pi，因为它是一个半圆
    theta = np.linspace(0, np.pi, 100)

    x = semi_circle_center_x + semi_circle_radius * np.cos(theta)
    y = semi_circle_center_y + semi_circle_radius * np.sin(theta)
    
    ax.fill(x, y, color='#BFDBEF', alpha=0.5)
    
    # 3. 绘制 sensor_place 点 (红色圆，半径 0.5)
    if sensor_place:
        for point in sensor_place:
            ax.plot(point[0], point[1], 'ro', markersize=10)  # 'ro' 表示红色圆点，markersize 是圆点的半径

    # 4. 绘制 sample_list 点 (小圆，直径 0.1) 
    for idx, point in enumerate(sample_list):
        draw_point(ax, point['sample_place'], point['name'])
    
    # 设置坐标轴的比例，使得图形比例正确
    ax.set_aspect('equal', 'box')
    
    # 设置坐标轴范围
    ax.set_xlim(0, rect_width)
    ax.set_ylim(0, rect_height + semi_circle_radius + 1)
    # 或者可以完全移除刻度线
    ax.set_xticks([])
    ax.set_yticks([])
    # 隐藏坐标轴边框
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['bottom'].set_visible(False)
    ax.spines['left'].set_visible(False)
    # 显示图形
    # plt.show()
    plt.savefig('sample_place.png')

# ===== main 函数 =====
def gen_exp1_2_samples(shape):
    # 生成训练集所用的三角形点,均匀排布于整个传感器表面

    # 这个根据可视化结果自己调
    gap_value = 0.5 # 每一个点间的间距
    bound_value = 0 # 距离边界的距离

    sample_list = []

    # 获取长方形区域的参数
    rect_width = shape["rectangle"]["width"]
    rect_height = shape["rectangle"]["height"]
    
    # 获取半圆形区域的参数
    semi_circle_radius = shape["semi_circle"]["radius"]
    semi_circle_center_x = shape["semi_circle"]["center_x"]
    semi_circle_center_y = shape["semi_circle"]["center_y"]
    
    # 计算有效区域的宽度和高度
    effective_width = rect_width
    # 高度为矩形加圆形半径减去gap
    effective_height = rect_height + semi_circle_radius

    # 写一个新的采样点生成函数
    sample_x = bound_value
    sample_y = bound_value
    
    while(sample_y < effective_height):
        y = sample_y
        sample_x = bound_value
        while(sample_x < effective_width - bound_value):
            sample_dict = {}
            x = sample_x
            if y > rect_height:
                if ((x - semi_circle_center_x)**2 + (y - semi_circle_center_y)**2)**0.5 > semi_circle_radius - bound_value:
                    sample_x += gap_value
                    continue
            sample_dict['name'] = 'point'
            # 确定位置之后单位置循环
            sample_dict['sample_place'] = [x, y, 0.0]
            # sample_dict['fre'] = fre
            # sample_dict['sca'] = sca
            # sample_dict['time'] = 1.0
            sample_list.append(sample_dict.copy())
                        
            # 还有多种fre, sca, time要考虑
            sample_x += gap_value
        sample_y += gap_value

    # ===== 可视化出来所有采样点 =====

    sim_sample = toSim(sample_list)

    # save_list(sim_sample, 'Sample_data/Sample_list/sample_mesh.pkl')
    sample_mesh = []
    for point in sim_sample:
        sample_mesh.append(point['sample_place'][:2])
    sample_mesh = np.array(sample_mesh)
    np.save('Sample_data/Sample_list/sample_mesh.npy', sample_mesh)

# 生成实验3: 分类所需的各种数据，其中分为旋转体和非旋转体两种
def gen_exp3_datalist(forSim = True):
    sample_list = []
    # 仿真
    if forSim:
        indenter_name_list = ['1_Cylinder', '2_Middle_cylinder', '3_Big_cylinder', '4_Big_triangle', '5_Big_cube', '6_Big_X', '7_Big_L'] # '1_Big_triangle', '3_Big_L','4_Big_X', '5_Big_cube', 'cylinder', 'big_cylinder', '2_Big_cylinder'
        for indenter in indenter_name_list:
            for rotation in np.arange(0.0, 360.0, 15):
                for scale in [2.0, 3.0]:
                        for fre in [1.0, 2.0]:
                            sample_dict = {}
                            sample_dict['name'] = indenter
                            sample_dict['sample_place'] = [0.0, 0.0, rotation]
                            sample_dict['fre'] = fre
                            sample_dict['sca'] = scale
                            sample_dict['time'] = 1.0
                            sample_list.append(sample_dict.copy())

        print(f'length: {len(sample_list)}')
        save_list(sample_list, 'Sample_data/Sample_list/epx3_sim.pkl')

    # # 只生成一个，用于测试
    # sample_dict = {}
    # sample_dict['name'] = 'cylinder'
    # sample_dict['sample_place'] = [0.0, 0.0, 0.0]
    # sample_dict['fre'] = 1.0
    # sample_dict['sca'] = 2.0
    # sample_dict['time'] = 1.0
    # sample_list.append(sample_dict.copy())  

    # 现实
    else:
        indenter_name_list = ['real_sample']
        for indenter in indenter_name_list:
            for rotation in np.arange(0.0, 360.0, 72):
                for scale in [2.0, 3.0]:
                        for fre in [1.0, 2.0]:
                            sample_dict = {}
                            sample_dict['name'] = indenter
                            sample_dict['sample_place'] = [0.0, 0.0, rotation]
                            sample_dict['fre'] = fre
                            sample_dict['sca'] = scale
                            sample_dict['time'] = 1.0
                            sample_list.append(sample_dict.copy())

        print(f'length: {len(sample_list)}')
        save_list(sample_list, 'Sample_data/Sample_list/epx3_real.pkl')

# 生成训练集所用的圆形点,均匀排布于整个传感器表面
def gen_cylinder_samples(shape):
    
    sample_list = []

    # 这个根据可视化结果自己调
    gap_value = 3 # 每一个点间的间距
    bound_value = 5 # 距离边界的距离
    
    indenter_names = '1_Cylinder'
    fre_range = [1.0, 2.0, 3.0]
    sca_range = [1.0, 2.0, 3.0]

    # 获取长方形区域的参数
    rect_width = shape["rectangle"]["width"]
    rect_height = shape["rectangle"]["height"]
    
    # 获取半圆形区域的参数
    semi_circle_radius = shape["semi_circle"]["radius"]
    semi_circle_center_x = shape["semi_circle"]["center_x"]
    semi_circle_center_y = shape["semi_circle"]["center_y"]
    
    # 计算有效区域的宽度和高度
    effective_width = rect_width
    # 高度为矩形加圆形半径减去gap
    effective_height = rect_height + semi_circle_radius

    # 写一个新的采样点生成函数
    sample_x = bound_value
    sample_y = bound_value
    
    while(sample_y < effective_height):
        y = sample_y
        sample_x = bound_value
        while(sample_x < effective_width - bound_value):
            sample_dict = {}
            x = sample_x
            if y > rect_height:
                if ((x - semi_circle_center_x)**2 + (y - semi_circle_center_y)**2)**0.5 > semi_circle_radius - bound_value:
                    sample_x += gap_value
                    continue

            sample_dict['name'] = indenter_names
            # 确定位置之后单位置循环
            for rotation in [0.0]:
                for sca in sca_range:
                    for fre in fre_range:
                        sample_dict['sample_place'] = [x, y, rotation]
                        sample_dict['fre'] = fre
                        sample_dict['sca'] = sca
                        sample_dict['time'] = 1.0
                        sample_list.append(sample_dict.copy())
                        
            # 还有多种fre, sca, time要考虑
            sample_x += gap_value
        sample_y += gap_value

    # ===== 可视化出来所有采样点 =====

    draw_shape(shape, sample_list)

    # ===== 可视化出来所有采样点 =====
    sim_sample = toSim(sample_list)

    save_list(sim_sample, 'Sample_data/Sample_list/1_Cylinder_MLP.pkl')
    # save_list(sample_list, 'Sample_data/Sample_list/cylinder_real.pkl')

def gen_cylinder_validation_data(shape):
    """
        生成验证集需要使用的点,每一个点的格式如下：
    """
    sample_list = []
    # 采样的参数范围
    time_range = [0.5, 1.0] # 0.5为1/4个周期，1为1/2个周期
    fre_range = [1.0, 2.0, 3.0]
    sca_range = [1.0, 2.0, 3.0]
    indenter_names = 'cylinder'

    # 提取长方形和半圆的参数
    rect_width = shape["rectangle"]["width"]
    rect_height = shape["rectangle"]["height"]
    semi_circle_radius = shape["semi_circle"]["radius"]
    semi_circle_center_x = shape["semi_circle"]["center_x"]
    semi_circle_center_y = shape["semi_circle"]["center_y"]

    # 限定生成点范围并随机生成点
    gap_value = 3 # 离边界的距离
    x_range = rect_width - gap_value
    y_range = rect_height + semi_circle_radius - gap_value

    # 采样点个数
    num_sample = 30
    sample_num = 0

    while sample_num < num_sample:
        x_coord = np.random.uniform(gap_value, x_range)
        y_coord = np.random.uniform(gap_value, y_range)
        rotation = np.random.uniform(0, 360)
        if y_coord > rect_height:
            if ((x_coord - semi_circle_center_x)**2 + (y_coord - semi_circle_center_y)**2)**0.5 > semi_circle_radius - gap_value:
                continue

        vali_data = {}
        vali_data['name'] = indenter_names
        vali_data['fre'] = np.random.choice(fre_range)
        vali_data['time'] = np.random.choice(time_range)
        vali_data['sca'] = np.random.choice(sca_range)
        vali_data['sample_place'] = [x_coord, y_coord, 0.0]

        sample_list.append(vali_data)
        sample_num += 1

    # ===== 可视化出来所有采样点 =====

    draw_shape(shape, sample_list)

    # ===== 可视化出来所有采样点 =====
    sim_sample = toSim(sample_list)

    save_list(sim_sample, 'Sample_data/Sample_list/cylinder_vali_sim_train.pkl')
    save_list(sample_list, 'Sample_data/Sample_list/cylinder_vali_real_train.pkl')

    return vali_data

def gen_middle_cylinder_samples(shape):
    # 生成训练集所用的三角形点,均匀排布于整个传感器表面

    # 这个根据可视化结果自己调
    gap_value = 5 # 每一个点间的间距
    bound_value = 3 # 距离边界的距离

    sample_list = []

    # 获取长方形区域的参数
    rect_width = shape["rectangle"]["width"]
    rect_height = shape["rectangle"]["height"]
    
    # 获取半圆形区域的参数
    semi_circle_radius = shape["semi_circle"]["radius"]
    semi_circle_center_x = shape["semi_circle"]["center_x"]
    semi_circle_center_y = shape["semi_circle"]["center_y"]
    
    # 计算有效区域的宽度和高度
    effective_width = rect_width
    # 高度为矩形加圆形半径减去gap
    effective_height = rect_height + semi_circle_radius

    # 写一个新的采样点生成函数
    sample_x = bound_value
    sample_y = bound_value
    
    while(sample_y < effective_height):
        y = sample_y
        sample_x = bound_value
        while(sample_x < effective_width - bound_value):
            sample_dict = {}
            x = sample_x
            if y > rect_height:
                if ((x - semi_circle_center_x)**2 + (y - semi_circle_center_y)**2)**0.5 > semi_circle_radius - bound_value:
                    sample_x += gap_value
                    continue
            sample_dict['name'] = 'big_cylinder'
            # 确定位置之后单位置循环
            for rotation in [0.0]:
                for sca in [1, 2, 3]:
                    for fre in [1, 3]:
                        sample_dict['sample_place'] = [x, y, rotation]
                        sample_dict['fre'] = fre
                        sample_dict['sca'] = sca
                        sample_dict['time'] = 1.0
                        sample_list.append(sample_dict.copy())
                        
            # 还有多种fre, sca, time要考虑
            sample_x += gap_value
        sample_y += gap_value

    # ===== 可视化出来所有采样点 =====

    draw_shape(shape, sample_list)

    # ===== 可视化出来所有采样点 =====
    sim_sample = toSim(sample_list)

    # save_list(sim_sample, 'Sample_data/Sample_list/big_cylinder_sim_train.pkl')
    # save_list(sample_list, 'Sample_data/Sample_list/big_cylinder_real_train.pkl')

def gen_big_cylinder_validation_data(shape):
    """
        生成验证集需要使用的点,每一个点的格式如下：
    """
    sample_list = []
    # 采样的参数范围
    time_range = [0.5, 1.0] # 0.5为1/4个周期，1为1/2个周期
    fre_range = [1.0, 2.0, 3.0]
    sca_range = [1.0, 2.0, 3.0]
    indenter_names = 'big_cylinder'

    # 提取长方形和半圆的参数
    rect_width = shape["rectangle"]["width"]
    rect_height = shape["rectangle"]["height"]
    semi_circle_radius = shape["semi_circle"]["radius"]
    semi_circle_center_x = shape["semi_circle"]["center_x"]
    semi_circle_center_y = shape["semi_circle"]["center_y"]

    # 限定生成点范围并随机生成点
    gap_value = 6 # 离边界的距离
    x_range = rect_width - gap_value
    y_range = rect_height + semi_circle_radius - gap_value

    # 采样点个数
    num_sample = 10
    sample_num = 0

    while sample_num < num_sample:
        x_coord = np.random.uniform(gap_value, x_range)
        y_coord = np.random.uniform(gap_value, y_range)
        rotation = np.random.uniform(0, 360)
        if y_coord > rect_height:
            if ((x_coord - semi_circle_center_x)**2 + (y_coord - semi_circle_center_y)**2)**0.5 > semi_circle_radius - gap_value:
                continue

        vali_data = {}
        vali_data['name'] = indenter_names
        vali_data['fre'] = np.random.choice(fre_range)
        vali_data['time'] = np.random.choice(time_range)
        vali_data['sca'] = np.random.choice(sca_range)
        vali_data['sample_place'] = [x_coord, y_coord, 0.0]

        sample_list.append(vali_data)
        sample_num += 1

    # ===== 可视化出来所有采样点 =====

    draw_shape(shape, sample_list)

    # ===== 可视化出来所有采样点 =====
    sim_sample = toSim(sample_list)

    save_list(sim_sample, 'Sample_data/Sample_list/big_cylinder_vali_sim_train.pkl')
    save_list(sample_list, 'Sample_data/Sample_list/big_cylinder_vali_real_train.pkl')

    return vali_data

# --- 采样函数 ---
# 采样的参数范围

# --- 三角形采样点生成函数 ---
'''
    dict:
        name = ''
        sample_place = [x, y, r] # r是旋转角度，需要经过函数和现实中进行标定, z 轴值则在采样代码中标定
        fre = 
        sca = 
        time = 
'''
def gen_triangle_samples(shape):
    # 生成训练集所用的三角形点,均匀排布于整个传感器表面

    # 这个根据可视化结果自己调
    gap_value = 3.5 # 每一个点间的间距
    bound_value = 4 # 距离边界的距离

    sample_list = []

    # 获取长方形区域的参数
    rect_width = shape["rectangle"]["width"]
    rect_height = shape["rectangle"]["height"]
    
    # 获取半圆形区域的参数
    semi_circle_radius = shape["semi_circle"]["radius"]
    semi_circle_center_x = shape["semi_circle"]["center_x"]
    semi_circle_center_y = shape["semi_circle"]["center_y"]
    
    # 计算有效区域的宽度和高度
    effective_width = rect_width
    # 高度为矩形加圆形半径减去gap
    effective_height = rect_height + semi_circle_radius

    # 写一个新的采样点生成函数
    sample_x = bound_value
    sample_y = bound_value
    
    while(sample_y < effective_height):
        y = sample_y
        sample_x = bound_value
        while(sample_x < effective_width - bound_value):
            sample_dict = {}
            x = sample_x
            if y > rect_height:
                if ((x - semi_circle_center_x)**2 + (y - semi_circle_center_y)**2)**0.5 > semi_circle_radius - bound_value:
                    sample_x += gap_value
                    continue
            sample_dict['name'] = 'triangle'
            # 确定位置之后单位置循环
            for rotation in [30.0]:
                for sca in [1, 2, 3]:
                    for fre in [1, 3]:
                        sample_dict['sample_place'] = [x, y, rotation]
                        sample_dict['fre'] = fre
                        sample_dict['sca'] = sca
                        sample_dict['time'] = 1.0
                        sample_list.append(sample_dict.copy())
                        
            # 还有多种fre, sca, time要考虑
            sample_x += gap_value
        sample_y += gap_value

    # ===== 可视化出来所有采样点 =====

    draw_shape(shape, sample_list)

    # ===== 可视化出来所有采样点 =====
    sim_sample = toSim(sample_list)

    # save_list(sim_sample, 'Sample_data/Sample_list/triangle_sim_train.pkl')
    # save_list(sample_list, 'Sample_data/Sample_list/triangle_real_train.pkl')

def gen_triangle_validation_data(shape):
    """
        生成验证集需要使用的点,每一个点的格式如下：
    """
    sample_list = []
    # 采样的参数范围
    time_range = [0.5, 1.0] # 0.5为1/4个周期，1为1/2个周期
    fre_range = [1.0, 2.0, 3.0]
    sca_range = [1.0, 2.0, 3.0]
    indenter_names = 'triangle'

    # 提取长方形和半圆的参数
    rect_width = shape["rectangle"]["width"]
    rect_height = shape["rectangle"]["height"]
    semi_circle_radius = shape["semi_circle"]["radius"]
    semi_circle_center_x = shape["semi_circle"]["center_x"]
    semi_circle_center_y = shape["semi_circle"]["center_y"]

    # 限定生成点范围并随机生成点
    gap_value = 4 # 离边界的距离
    x_range = rect_width - gap_value
    y_range = rect_height + semi_circle_radius - gap_value

    # 采样点个数
    num_sample = 20
    sample_num = 0

    while sample_num < num_sample:
        x_coord = np.random.uniform(gap_value, x_range)
        y_coord = np.random.uniform(gap_value, y_range)
        rotation = np.random.uniform(0, 360)
        if y_coord > rect_height:
            if ((x_coord - semi_circle_center_x)**2 + (y_coord - semi_circle_center_y)**2)**0.5 > semi_circle_radius - gap_value:
                continue

        vali_data = {}
        vali_data['name'] = indenter_names
        vali_data['fre'] = np.random.choice(fre_range)
        vali_data['time'] = np.random.choice(time_range)
        vali_data['sca'] = np.random.choice(sca_range)
        vali_data['sample_place'] = [x_coord, y_coord, rotation]

        sample_list.append(vali_data)
        sample_num += 1

    # ===== 可视化出来所有采样点 =====

    draw_shape(shape, sample_list)

    # ===== 可视化出来所有采样点 =====
    sim_sample = toSim(sample_list)

    # save_list(sim_sample, 'Sample_data/Sample_list/triangle_vali_sim_train.pkl')
    # save_list(sample_list, 'Sample_data/Sample_list/triangle_vali_real_train.pkl')

    return vali_data

def gen_cube_samples(shape):
    # 生成训练集所用的方形点,均匀排布于整个传感器表面

    # 这个根据可视化结果自己调
    gap_value = 4 # 每一个点间的间距
    bound_value = 5 # 距离边界的距离

    sample_list = []

    # 获取长方形区域的参数
    rect_width = shape["rectangle"]["width"]
    rect_height = shape["rectangle"]["height"]
    
    # 获取半圆形区域的参数
    semi_circle_radius = shape["semi_circle"]["radius"]
    semi_circle_center_x = shape["semi_circle"]["center_x"]
    semi_circle_center_y = shape["semi_circle"]["center_y"]
    
    # 计算有效区域的宽度和高度
    effective_width = rect_width
    # 高度为矩形加圆形半径减去gap
    effective_height = rect_height + semi_circle_radius

    # 写一个新的采样点生成函数
    sample_x = bound_value
    sample_y = bound_value
    
    while(sample_y < effective_height):
        y = sample_y
        sample_x = bound_value
        while(sample_x < effective_width - bound_value):
            sample_dict = {}
            x = sample_x
            if y > rect_height:
                if ((x - semi_circle_center_x)**2 + (y - semi_circle_center_y)**2)**0.5 > semi_circle_radius - bound_value:
                    sample_x += gap_value
                    continue
            sample_dict['name'] = 'cube'

            # 确定位置之后单位置循环
            for rotation in [90.0]:
                for sca in [1, 2, 3]:
                    for fre in [1, 3]:
                        sample_dict['sample_place'] = [x, y, rotation]
                        sample_dict['fre'] = fre
                        sample_dict['sca'] = sca
                        sample_dict['time'] = 1.0
                        sample_list.append(sample_dict.copy())
            
            # break

            # 还有多种fre, sca, time要考虑
            sample_x += gap_value
        # break
        sample_y += gap_value

    # ===== 可视化出来所有采样点 =====

    draw_shape(shape, sample_list)

    # ===== 可视化出来所有采样点 =====
    sim_sample = toSim(sample_list)

    # save_list(sim_sample, 'Sample_data/Sample_list/cube_sim_train.pkl')
    # save_list(sample_list, 'Sample_data/Sample_list/cube_real_train.pkl')

def gen_cube_validation_data(shape):
    """
        生成验证集需要使用的点,每一个点的格式如下：
    """
    sample_list = []
    # 采样的参数范围
    time_range = [0.5, 1.0] # 0.5为1/4个周期，1为1/2个周期
    fre_range = [1.0, 2.0, 3.0]
    sca_range = [1.0, 2.0, 3.0]
    indenter_names = 'cube'

    # 提取长方形和半圆的参数
    rect_width = shape["rectangle"]["width"]
    rect_height = shape["rectangle"]["height"]
    semi_circle_radius = shape["semi_circle"]["radius"]
    semi_circle_center_x = shape["semi_circle"]["center_x"]
    semi_circle_center_y = shape["semi_circle"]["center_y"]

    # 限定生成点范围并随机生成点
    gap_value = 5 # 离边界的距离
    x_range = rect_width - gap_value
    y_range = rect_height + semi_circle_radius - gap_value

    # 采样点个数
    num_sample = 25
    sample_num = 0

    while sample_num < num_sample:
        x_coord = np.random.uniform(gap_value, x_range)
        y_coord = np.random.uniform(gap_value, y_range)
        rotation = np.random.uniform(0, 360)
        if y_coord > rect_height:
            if ((x_coord - semi_circle_center_x)**2 + (y_coord - semi_circle_center_y)**2)**0.5 > semi_circle_radius - gap_value:
                continue

        vali_data = {}
        vali_data['name'] = indenter_names
        vali_data['fre'] = np.random.choice(fre_range)
        vali_data['time'] = np.random.choice(time_range)
        vali_data['sca'] = np.random.choice(sca_range)
        vali_data['sample_place'] = [x_coord, y_coord, rotation]

        sample_list.append(vali_data)
        sample_num += 1

    # ===== 可视化出来所有采样点 =====

    draw_shape(shape, sample_list)

    # ===== 可视化出来所有采样点 =====
    sim_sample = toSim(sample_list)

    save_list(sim_sample, 'Sample_data/Sample_list/cube_vali_sim_train.pkl')
    save_list(sample_list, 'Sample_data/Sample_list/cube_vali_real_train.pkl')

    return vali_data

# 运动轨迹生成
time_unit = 1.0e-2  # 时间步长（秒）
max_value = 5e-4 # 每个时间步最大允许移动距离

def generate_motion_sequence(params):
    """
    生成机械臂上下运动的序列
    输入参数：
        params: 包含三个键的字典：
            - 'method': 'keepV'（匀速）或'sin'（正弦）
            - 'deepth': 最大下压深度（y轴坐标）
            - 'args': 参数（匀速时为速度v，正弦时为频率f）
    输出：
        np.array: 时间步目标位置序列
    """
    # 解析参数
    method = params.get('method', None)
    deepth = params.get('deepth', 0.0)
    args = params.get('args', 0.0)
    
    if method not in ['keepV', 'sin', 'stop']:
        raise ValueError("Invalid method. Choose 'keepV' or 'sin'.")
    
    # 生成运动序列
    if method == 'keepV':
        v = args  # 速度（单位：距离/秒）
        step = v * time_unit  # 每个时间步的移动距离
        
        # 安全检查：步长不能超过最大允许值
        if step > max_value:
            raise ValueError(f"Step size ({step}) exceeds max_value ({max_value})")
        
        # 生成匀速下压并返回的序列
        current_pos = 0.0
        motion = [current_pos]
        
        # 下压阶段
        while current_pos < deepth:
            next_pos = current_pos + step
            if next_pos > deepth:  # 防止超过目标深度
                next_pos = deepth
            motion.append(next_pos)
            current_pos = next_pos
        
        # 返回阶段
        while current_pos > 0:
            next_pos = current_pos - step
            if next_pos < 0:  # 防止低于初始位置
                next_pos = 0.0
            motion.append(next_pos)
            current_pos = next_pos
        
    elif method == 'sin':
        f = args  # 频率（Hz）
        
        # 计算总时间（半周期）
        total_time = 0.5 / f
        
        # 生成时间序列（确保包含总时间）
        t = np.arange(0, total_time + time_unit/2, time_unit)
        
        # 生成正弦序列（0 → deepth → 0）
        motion = deepth * np.sin(2 * np.pi * f * t)
        
        # 检查相邻步长是否超过限制
        diffs = np.abs(np.diff(motion))
        if np.any(diffs > max_value):
            problematic_steps = np.where(diffs > max_value)[0]
            raise ValueError(
                f"步长超过限制：步骤 {problematic_steps} 的差值为 {diffs[problematic_steps]}"
            )
    
    elif method == 'stop':
        stop_time = args
        time_idx = 0
        motion = []
        while time_idx < stop_time:
            time_idx += time_unit
            motion.append(0.0)

    # 转换为NumPy数组并检查步长
    motion = np.round(np.array(motion), 6)  # 处理浮点精度
    diffs = np.abs(np.diff(motion))
    
    # 最终安全检查
    if np.any(diffs > max_value):
        problematic_steps = np.where(diffs > max_value)[0]
        raise ValueError(
            f"最终检查失败：步骤 {problematic_steps} 的差值为 {diffs[problematic_steps]}"
        )
    
    return motion

# 可视化生成出来的机械臂y轴位移-时间函数
def draw_move_sequence(move_sequence, font_size=30, show_labels=False):
    """
    绘制机械臂运动序列
    输入参数：
        move_sequence: 机械臂运动序列(np.array 或 list)
        font_size: 字号大小（默认 30)
        show_labels: 是否显示标签和网格（默认 True)
    """
    plt.plot(move_sequence)
    plt.xlim(0, 60)
    plt.ylim(-0.001, 0.005)
    if show_labels:
        plt.title("Robot Arm Motion Sequence", fontsize=font_size)  # 标题
        plt.xlabel("Time Step", fontsize=font_size)  # x轴标签
        plt.ylabel("Position  unit:mm", fontsize=font_size)  # y轴标签
        plt.xticks(fontsize=font_size)  # x轴刻度字号
        plt.yticks(fontsize=font_size)  # y轴刻度字号
        plt.grid(True)  # 添加网格
        
    else:
        plt.xticks([])  # 去掉x轴刻度
        plt.yticks([])  # 去掉y轴刻度
        plt.xlabel('')  # 去掉x轴标签
        plt.ylabel('')  # 去掉y轴标签
        plt.title('')  # 去掉标题
        plt.grid(False)  # 关闭网格
    plt.show()

if __name__ == '__main__':
    # vis_data('Sample_data/Sample_list/triangle_vali.pkl')
    # gen_triangle_validation_data()
    # 目前的shape是一个半圆和矩形拼起来的图形
    shape = {
        "rectangle": {
            "width": 23,
            "height": 20,
        },
        "semi_circle": {
            "radius": 11.5,
            "center_x": 23 / 2,
            "center_y": 20,
        }
    }

    # 生成测试集数据
    # a1 = np.load('Sample_data/Reality/test/cylinder/test2.npy',  allow_pickle=True)
    # print(a1)

    # gen_cylinder_samples(shape)
    # gen_cylinder_validation_data(shape)

    # gen_middle_cylinder_samples(shape)
    # gen_big_cylinder_validation_data(shape)

    # gen_triangle_samples(shape)
    gen_triangle_validation_data(shape)

    # gen_cube_samples(shape)
    # gen_cube_validation_data(shape)

    # gen_exp1_2_samples(shape)

    # exp1-2
    # vali_data = {}
    # vali_data['name'] = 'cylinder'
    # vali_data['fre'] = 1.0
    # vali_data['time'] = 1.0
    # vali_data['sca'] = 1.0
    # vali_data['sample_place'] = [-3.0, -3.0, 0.0]

    # draw_shape(shape, [vali_data])

    # 生成运动路径并绘制
    # para_list = []
    # for d_id in range(3):
    #     for v_id in range(3):
    #         deepth = 0 + (d_id+1) * 0.001
    #         velocity = 0 + (v_id+1) * 0.001
    #         para_list.append(
    #             {
    #             'method': 'keepV',
    #             'deepth': deepth,
    #             'args': velocity
    #         })
    
    # path_list = []
    # for para in para_list:
    #     path_list.append(generate_motion_sequence(para))
    # # path_list = np.array(path_list)

    # save_list(path_list, 'sample_list')

    # params_sin1 = {
    #     'method': 'sin',
    #     'deepth': 0.005,
    #     'args': 0.2  # 频率 = 0.5 Hz
    # }

    # params_sin2 = {
    #     'method': 'sin',
    #     'deepth': 0.002,
    #     'args': 0.5  # 频率 = 0.5 Hz
    # }

    # params_sin3 = {
    #     'method': 'sin',
    #     'deepth': 0.0025,
    #     'args': 0.2  # 频率 = 0.5 Hz
    # }

    # params_stop1 = {
    #     'method': 'stop',
    #     # 'deepth': 0.005,
    #     'args': 1  # 频率 = 0.5 Hz
    # }

    # params_stop2 = {
    #     'method': 'stop',
    #     # 'deepth': 0.005,
    #     'args': 2.5  # 频率 = 0.5 Hz
    # }
    
    # params_stop1 = {
    #     'method': 'keepV',
    #     'deepth': 0.0025,
    #     'args': 0.01  # 频率 = 0.5 Hz
    # }

    # st1 = generate_motion_sequence(params_stop1)
    # st2 = generate_motion_sequence(params_stop2)

    # kv1 = generate_motion_sequence(params_stop1)
    # kv2 = generate_motion_sequence(params_keepV2)

    # # sin1 = generate_motion_sequence(params_sin1)
    # # sin2 = generate_motion_sequence(params_sin2)
    # sin3 = generate_motion_sequence(params_sin3)
    # new_1 = np.hstack((st1, kv1, st2, sin1, sin2, st2, kv2, ))
    # draw_move_sequence(sin3)

    # 生成实验3数据
    # gen_exp3_datalist(forSim=False)