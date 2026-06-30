'''
    用于提取出tet文件中指定位置的点的序列
    1.提取tet文件中8个传感器附近的点的位置以及压力
        方便后续在处理simulation原始数据时提取指定位置的四面体的坐标和压力大小

    2.提取传感器下表面所有点的位置以给出一个其表面的几何特征
'''

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import pickle

def read_tet_file(file_path):
    """
    读取 .tet 文件并解析点云和四面体信息。
    """
    with open(file_path, 'r') as f:
        lines = f.readlines()

    # 解析点云数量
    vertex_count = int(lines[0].strip().split(': ')[-1])

    # 解析点云数据
    vertices = []
    for line in lines[1:]:
        if line.startswith('v '):
            _, x, y, z, _ = line.strip().split()
            vertices.append([float(x), float(y), float(z)])
        elif line.strip() == '':
            break

    vertices = np.array(vertices)

    # 找到 "# Total number of tetrahedra:" 所在行
    tetrahedra_start = next(
        (i for i, line in enumerate(lines) if line.startswith('# Total number of tetrahedra:')),
    )
    # 解析四面体数据
    tetrahedra = []
    for line in lines[tetrahedra_start:]:
        if line.startswith('t '):
            tetrahedra.append([int(i) for i in line.strip().split()[1:]])

    tetrahedra = np.array(tetrahedra)

    return vertices, tetrahedra

def filter_sensor_points(vertices, centers, radius):
    """
    筛选位于多个球形区域内的点。

    Args:
        vertices: 点云数据，形状为 (N, 3)。 # N为点云中点的数量
        centers: 球形区域的中心点数组，形状为 (2, M)。# 2 为其在xy平面上的坐标，M为中心点的数量，目前是8个，也就是现实中传感器所在的8个点
        radius: 球形区域的半径  # 要在8个中心点附近提取的点的半径

    Returns:
        cluster_indices: 一个列表，每个元素是一个包含所有满足条件的点索引的列表，
                         这些点在原始点云数据中位于对应中心点的球形区域内。
    """
    cluster_indices = []  # 用于存储每个聚类中心附近的点的索引列表

    for i in range(len(centers[0])):
        center = np.array([centers[1][i], 0.014, centers[0][i]])
        distances = np.linalg.norm(vertices - center, axis=1)
        within_radius = np.where(distances <= radius)[0]
        cluster_indices.append(within_radius.tolist())  # 保存为列表

    return cluster_indices

def filter_bottom_shape(vertices, length):
    """
    筛选位于区域内下层的所有点，用于表示传感器表面的几何形状

    Args:
        vertices: 点云数据，形状为 (N, 3)。 # N为点云中点的数量
        length: 要从底边网上筛选出多少的点

    Returns:
        bottom_num: 所有臭底边的点的数量
        bottom: 所有底边点的索引
    """

    bottom = np.where(vertices[:, 1] < length)[0]
    # bottom = bottom[::1]
    bottom_num = bottom.shape[0]
    
    return bottom_num, bottom


def filter_tetrahedra_by_clusters_with_details(tetrahedra, cluster_indices):
    """
    根据多个点索引的集合，筛选出每个集合对应的四面体列表。
    每个集合内的四面体要求其所有顶点均在该集合中。
    返回包含详细信息的列表。

    Args:
        tetrahedra: 四面体数据，形状为 (M, 4)。
        cluster_indices: 一个列表，其中每个元素是有效点的索引列表。

    Returns:
        cluster_tetrahedra_details: 一个列表，与 cluster_indices 长度相同。
                                    每个元素是包含符合条件的四面体详细信息的列表，
                                    其中每个详细信息是一个字典，包含：
                                    - 'tet_indx': 当前四面体的原索引。
                                    - 'point_indices': 四面体的四个点的索引。
    """
    cluster_tetrahedra_details = []  # 存储每个聚类对应的四面体详细信息

    for valid_indices in cluster_indices:
        valid_set = set(valid_indices)  # 将索引列表转换为集合以加速查找
        cluster_details = []  # 当前聚类对应的详细四面体信息

        for i, tetra in enumerate(tetrahedra):
            if all(v in valid_set for v in tetra):  # 判断四个顶点是否都在集合中
                cluster_details.append({
                    'tet_indx': i,
                    'point_indices': tetra.tolist()  # 转换为列表格式
                })

        cluster_tetrahedra_details.append(cluster_details)

    return cluster_tetrahedra_details


def visualize_filtered_points(vertices, filtered_indices):
    """
    可视化点云，筛选出来的点用不同颜色标明

    Args:
        vertices: 原始点云数据，形状为 (N, 3)。
        filtered_indices: 筛选出的点索引列表。
    """
    # 初始化点颜色
    colors = np.full((vertices.shape[0], 4), [0.5, 0.5, 0.5, 0.5])  # 灰色，半透明
    
    # 将筛选出来的点设置为红色
    colors[filtered_indices] = [1, 0, 0, 1]  # 红色，不透明

    # 创建 3D 图形
    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection='3d')

    # 绘制点云
    ax.scatter(vertices[:, 0], vertices[:, 1], vertices[:, 2], c=colors, s=5, alpha=0.7)

    # 设置轴标签和标题
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title('Point Cloud Visualization with Filtered Points Highlighted')

    # 显示图形
    plt.show()

def save_file(data, file_path):
    """
    将 NumPy 数组保存为 .npy 文件。
    
    Args:
        data: NumPy 数组。
        file_path: 文件保存路径。
    """
    np.save(file_path, data)

# ===== main 函数 =====
def filter_tet2tetInfo():

    # 输入文件路径
    file_path = 'assets/sensor/output_tet.tet'

    tet_info = {}

    # 得出所有的传感器的中心点坐标以及传感器中心点附近四面体的索引
    centers = [
        [-6.223, 0, 6.223, -6.223, 0, 6.223, -3.302, 3.302], # 短轴上的坐标 z轴
        [7.967, 7.967, 7.967, 0.474, 0.474, 0.474, -6.892, -6.892] # 长轴上的坐标 x轴
    ]

    gap_value = -0.474 # -2.0
    for idx, center in enumerate(centers[1]):
        centers[1][idx] = center + gap_value

    radius = 3.8  # 筛选点的半径 单位 m 
    k = 0.001
    radius *= k
    centers = [[value * k for value in sublist] for sublist in centers]
    
    # 读取tet文件
    # vertices 是每一个点的位置在哪
    # tetrdhedra 是每一个四面体由哪些点组成
    vertices, tetrahedra = read_tet_file(file_path)

    # 筛选传感器中心点
    # 返回值是一个长度为len(centers)的list，其中每一个元素为筛选出来的所有point在的index
    points_indices  = filter_sensor_points(vertices, centers, radius) 

    all_points_indices = [item for sublist in points_indices for item in sublist]
    tet_info['centers_point_idx'] = points_indices

    # 筛选臭底边点
    deepth = 2.0 # 筛选点的半径 单位 m 0.3
    k = 0.001 # m -> mm
    deepth *= k
    bottom_num, bottom = filter_bottom_shape(vertices, deepth)
    print(bottom_num)
    tet_info['bottom_idx'] = bottom
    bottom_vertices = vertices[bottom]
    # np.save('3D_material/sensor/mesh/bottom_point.npy', bottom_vertices)
    # new_point = bottom.tolist() + all_points_indices
    visualize_filtered_points(vertices, all_points_indices)
    # visualize_filtered_points(vertices, bottom) # 可视化出来被筛选的指定中心的点在的所有点云的位置  


    # visualize_filtered_points(vertices, points_indices) # 可视化出来被筛选的指定中心的点在的所有点云的位置

    # # 筛选四面体
    # # 返回值是一个长度为len(centers)的list，其中每一个元素存储着这个中心点所有相关的tet_idx
    filtered_tetrahedra = filter_tetrahedra_by_clusters_with_details(tetrahedra, points_indices)
    tet_info['centers_tet_idx'] = filtered_tetrahedra
    
    # 保存tet_info
    tet_info_file = 'assets/sensor/new_tet_info.pkl' 
    with open(tet_info_file, 'wb') as f:
        pickle.dump(tet_info, f)

if __name__ == '__main__':
    filter_tet2tetInfo()