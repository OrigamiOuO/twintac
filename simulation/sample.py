# 一个用gymapi进行软体传感器和刚体接触的仿真的脚本

# 几点代码撰写层面的注意事项：
# 1.函数化and面向对象化
# 2.注意可读性
# 3.多写但别太啰嗦的注释

# 一些语法and命名上的约定：
# 1.所有函数名采用小写加_分隔语义，如create_env()
# 2.所有变量名使用驼峰命名，如hasGravity，包括作为参数时
# 3.gym句柄采用xxxHandle的命名方式，表示是由gymapi创建并可对其操作，而xxxHandle_xxx表示是控制一定物体的特殊句柄
# 4.list变量采用lis_作为变量的前缀，包含的元素命名参考变量命名
import pickle
import numpy as np
import os
import open3d as o3d
import matplotlib.pyplot as plt
import pickle
import argparse
import ast
import math

from scipy.spatial.transform import Rotation as R

from collections import Counter # 工具函数

from isaacgym import gymapi
from isaacgym import gymutil # 一个辅助gym使用的多种辅助函数库
from isaacgym import gymtorch

import torch
import torch.nn as nn
import matplotlib.pyplot as plt

# 配置参数
mlp_config = {
    'data_path': 'Network/train_data/simple_model/train_data',
    'val_ratio': 0.06,
    'batch_size': 64,
    'hidden_dim': 128,
    'num_layers': 3,
    'dropout': 0.2,
    'lr': 0.001,
    'weight_decay': 1e-4,
    'patience': 7,
    'min_lr': 1e-6,
    'factor': 0.3,
    'epochs': 200,
    'device': torch.device('cuda' if torch.cuda.is_available() else 'cpu')
}


def main(sample_list, exp3=0):
    '''
    sample_list = {'sample_id':sample_id, 
                   'indenter_name':indenter_name, 
                   'pose':indenter_pose,
                   'time':sample_time, 
                   'fre':sample_frequency, 
                   'sca':sample_scale}
    '''
    # gym api
    gym = gymapi.acquire_gym()
    sim = create_sim(gym,has_gravity=False)

    # asset option
    asset_options = set_asset_options()

    # load sensor assetsensor_urdf_dir
    sensor_urdf_dir=os.path.join("assets","sensor")
    sensor_names=["sensor"]
    assetHandle_sensor = load_assets(gym,sim,asset_options,True,sensor_urdf_dir,sensor_names)[0]

    # load indenters asset
    indenter_urdf_dir=os.path.join("assets","indenters")
    indenter_names = [sample_list['indenter_name']]

    assetHandles_indenter = load_assets(gym,sim,asset_options,False,indenter_urdf_dir,indenter_names)[0]

    # return_num1 = gym.create_asset_force_sensor(assetHandles_indenter, body_index, sensor_pose)

    # 搭建仿真场景
    aim_pose = sample_list['indenter_pose']
    scene_props = set_scene_props(num_envs=8)
    lis_envHandles,dict_actorHandles=create_scene(gym,sim,scene_props,assetHandle_sensor,assetHandles_indenter, aim_pose)

    # 创建渲染窗口并设置相机位置
    viewer,axe_geom = create_viewer(gym,sim)

    # 生成保存路径
    if exp3 == 1:
        aim_root = 'output/exp3_complex/' + indenter_name + '/'
    else:
        aim_root = 'output/MLP_complex/' + indenter_name + '/'
    aim_path = os.path.join(aim_root, f"{sample_list['sample_id']}.pkl")
    if not os.path.exists(aim_root):
        os.makedirs(aim_root)
    # print(aim_path)

    # 读取tet_info辅助渲染
    with open('assets/sensor/new_tet_info.pkl', 'rb') as file:
        tet_info = pickle.load(file)

    # 渲染采样循环
    run_sim_loop(gym, sim, viewer, lis_envHandles, dict_actorHandles, aim_path, tet_info, sample_list)

    gym.destroy_sim(sim)
    
    # del gym, sim, viewer, lis_envHandles, lis_actorHandles

def load_points(filename):
    """读取txt或pkl文件中的采样点数据"""
    file_extension = filename.split('.')[-1].lower()
    
    if file_extension == 'txt':
        points = []
        with open(filename, 'r') as f:
            for line in f:
                if line.startswith("#"):  # 跳过注释行
                    continue
                x, y = map(float, line.strip().split(','))
                points.append((x, y))
        print(f"从 {filename} 中成功读取了 {len(points)} 个采样点(txt 文件）。")
        return points
    
    elif file_extension == 'pkl':
        with open(filename, 'rb') as f:
            points = pickle.load(f)
        print(f"从 {filename} 中成功读取了 {len(points)} 个采样点(pkl 文件）。")
        return points
    
    else:
        raise ValueError("不支持的文件格式。请提供txt或pkl文件。")


# 物理引擎初始化-----------------------------------------------------------------------
def create_sim(gym, has_gravity:bool):
    """
        ***需改善 -- 仿真的参数需调整
        根据条件创建sim引擎并返回
        返回一个创建好的sim

    """  
    # 设置仿真引擎的参数
    sim_params = gymapi.SimParams()
    # 两引擎都需要的普通参数
    sim_params.dt = 1.0e-3
    
    sim_params.substeps = 10
    # sim_params.up_axis = gymapi.UP_AXIS_Y # 指定了Z轴方向为垂直方向
    sim_params.gravity = gymapi.Vec3(0.0, 0.0, 0.058) if has_gravity else gymapi.Vec3(0.0, 0.0, 0.0) # 重力
    sim_type = gymapi.SIM_FLEX
    sim_params.use_gpu_pipeline = False

    # 设置flex引擎所需参数
    # elif args.physics_engine == gymapi.SIM_FLEX:
    sim_params.flex.solver_type = 5

    sim_params.flex.dynamic_friction = 0.3 # 两接触面相对滑动时的摩擦系数
    sim_params.flex.static_friction = 0.3 # 两接触面静摩擦系数

    # 直接从biotac.py中抄的设置，注释掉的行为一些biotac中使用的参数，但我不会用
    sim_params.stress_visualization = True  # von Mises stress
    sim_params.stress_visualization_min = 1.0e4
    sim_params.stress_visualization_max = 1.0e5

    sim_params.flex.solver_type = 5  # PCR (GPU, global)
    sim_params.flex.num_outer_iterations = 2
    sim_params.flex.num_inner_iterations = 10
    sim_params.flex.relaxation = 0.75
    sim_params.flex.warm_start = 0.8
    sim_params.flex.deterministic_mode = True


    sim_params.flex.geometric_stiffness = 1.0
    # sim_params.flex.shape_collision_distance = 0.00025  # Distance to be maintained between soft bodies and other bodies or ground plane
    # sim_params.flex.shape_collision_margin = 0.0005  # Distance from rigid bodies at which to begin generating contact constraints

    sim_params.flex.shape_collision_distance = 0.0005  # Distance to be maintained between soft bodies and other bodies or ground plane
    sim_params.flex.shape_collision_margin = 0.00025  # Distance from rigid bodies at which to begin generating contact constraints
    
    sim_params.flex.friction_mode = 2  # Friction about all 3 axes (including torsional)
    # sim_params.flex.dynamic_friction = frict_coeff

    # 设置渲染设备并初始化sim引擎，这部分还需要研究
    gpu_physics = 0
    gpu_render = 0
    sim = gym.create_sim(gpu_physics, gpu_render, sim_type, sim_params)

    if sim is None:
        print("*** Failed to create sim")
        quit()
    else:
        print("======== create sim: success! ========")
  
    return sim

# 读取模型资源部分------------------------------------------------------------------------

# 设定读取参数
def set_asset_options():
    """Set asset options common to all assets."""

    options = gymapi.AssetOptions()
    options.flip_visual_attachments = False
    options.armature = 0.0
    options.thickness = 0.0
    options.linear_damping = 0.01
    options.angular_damping = 0.01
    options.default_dof_drive_mode = gymapi.DOF_MODE_POS
    options.min_particle_mass = 1e-20

    return options

def load_assets(gym, sim, options, showDetailed, assetRoot, objects):
    """
        1.读取指定路径下的指定模型文件
        2.根据参数showDetailes输出读取到的assets的所有详细信息
        3.返回一个list，其中是所有assets的handles，假设只有一个asset那格式是['asset1']
    """
    handles=[]
    options.fix_base_link = True
    options.disable_gravity = True
    
    for obj in objects:
        print("Loading asset: ",obj, " from ",assetRoot)

        handle=gym.load_asset(sim,assetRoot,obj+'.urdf',options)

        # 异常处理
        if handle is None: 
            print("*** Failed to load asset '%s'" % (obj, assetRoot))
            quit()

        # 输出读取到的assets的所有信息
        if(showDetailed):
            print_asset_info(gym,handle, obj)

        handles.append(handle)

    print("======== load ",len(handles)," assets success! ========")
    return handles

# load_assets的辅助函数，用于输出一个载入好的asset的所有信息
def print_asset_info(gym,asset:str,assetName:str):
    print("------- Asset info %s: -------" % (assetName))
    num_bodies = gym.get_asset_rigid_body_count(asset)
    num_joints = gym.get_asset_joint_count(asset)
    num_dofs = gym.get_asset_dof_count(asset)    
    print("Got %d bodies, %d joints, and %d DOFs" %
          (num_bodies, num_joints, num_dofs))
    
    # Iterate through bodies
    print("Bodies:")
    for i in range(num_bodies):
        name = gym.get_asset_rigid_body_name(asset, i)
        print(" %2d: '%s'" % (i, name))

    # Iterate through joints
    print("Joints:")
    for i in range(num_joints):
        name = gym.get_asset_joint_name(asset, i)
        type = gym.get_asset_joint_type(asset, i)
        type_name = gym.get_joint_type_string(type)
        print(" %2d: '%s' (%s)" % (i, name, type_name))

    # iterate through degrees of freedom (DOFs)
    print("DOFs:")
    for i in range(num_dofs):
        name = gym.get_asset_dof_name(asset, i)
        type = gym.get_asset_dof_type(asset, i)
        type_name = gym.get_dof_type_string(type)
        print(" %2d: '%s' (%s)" % (i, name, type_name))

# ===== 场景创建 =====
def set_scene_props(num_envs,env_dim=0.1):
    """
        用于微调创建场景时的一些参数,返回一个包含场景参数的字典
            目前只能调整场景个数以及场景间间隔
    """
    envs_per_row = int(np.ceil(np.sqrt(num_envs)))
    env_lower = gymapi.Vec3(-env_dim, 0, -env_dim)
    env_upper = gymapi.Vec3(env_dim, env_dim, env_dim)
    scene_props = {'num_envs': num_envs,
                   'per_row': envs_per_row,
                   'lower': env_lower,
                   'upper': env_upper}

    return scene_props

def create_scene(gym,sim,props,sensor_handle, indenter_handle, sample_places): 
    """
    Create scene (includes multi environments, each has 'ground plane, sensor actor, indenter actor)
        参数解释：
            lis_assetHandle:是一个装有asset句柄的list，目前这个list中只有一个indenter的asset，所以创建环境时只是以这个手指创建很多包含一根手指的环境
        
    """
    dict_actor_handle = {}
    # 地面
    plane_params=gymapi.PlaneParams()
    gym.add_ground(sim,plane_params)

    env_handle=gym.create_env(sim,props['lower'],props['upper'], props['per_row'])

    # 碰撞组设置
    collision_group = 0 # only in the same group can touch each other
    collision_filter = 1

    # add sensor
    pose=gymapi.Transform()
    pose.p = gymapi.Vec3(0.0, 5, 0.0)
    dict_actor_handle['sensor']=gym.create_actor(env_handle,sensor_handle,pose,f"sensor_{0}",collision_group,collision_filter)

    # add indenter
    pose=gymapi.Transform()
    pose_x = 0.0 + 0.001*sample_places[0]
    pose_z = 0.0 + 0.001*sample_places[1]
    pose.p = gymapi.Vec3(pose_x, 4.999, pose_z)
    pose.r = gymapi.Quat.from_euler_zyx(0, (sample_places[2]) * math.pi/180 , 0)
    dict_actor_handle['indenter']=gym.create_actor(env_handle,indenter_handle,pose,f"indenter_{0}",collision_group,collision_filter)

    sensor_num = gym.get_actor_force_sensor_count(env_handle, dict_actor_handle['indenter'])
    sensor = gym.get_actor_force_sensor(env_handle, dict_actor_handle['indenter'], 0)

    dict_actor_handle['force_sensor'] = sensor

    # set indenter actor DOF properties
    dof_props = gym.get_actor_dof_properties(env_handle, dict_actor_handle['indenter'])
    dof_props["driveMode"].fill(gymapi.DOF_MODE_POS)
    dof_props["stiffness"].fill(5000.0)
    dof_props["damping"].fill(100.0)
    gym.set_actor_dof_properties(env_handle, dict_actor_handle['indenter'], dof_props)

    return [env_handle],dict_actor_handle


# ===== 渲染窗口及相机设置 =====
"""
    目前只是简单地设置了渲染的窗口大小精度以及相机的位置 -- ! --需调整
"""
def create_viewer(gym, sim):
    """
        渲染窗口及相机参数设置
    """
    camera_props = gymapi.CameraProperties()

    camera_props.width = 1920
    camera_props.height = 1080
    viewer = gym.create_viewer(sim, camera_props)
    if viewer is None:
        print("*** Failed to create viewer")
        quit()
    # cam_pos = gymapi.Vec3(0.02, 4.98, 0.02)
    cam_pos = gymapi.Vec3(-0.05, 4.96, 0.0)
    cam_target=gymapi.Vec3(0.0, 4.99, 0.0)

    gym.viewer_camera_look_at(viewer, None, cam_pos, cam_target)

    axes_geom = gymutil.AxesGeometry(0.1)

    return viewer, axes_geom

# ===== indenter 控制部分 =====
def set_indenter_state(gym,envs,actors,ctrl_states):
    for env, state in zip(envs,ctrl_states):
        gym.set_actor_dof_position_targets(env, actors['indenter'], state['ctrl_target'])

def reset_indenter_state(gym,envs,indenters,indent_target,indent_dist):
    pass

def set_ctrl_target(gym, envs, indenters, ctrl_target, indent_dist, indent_steps):
    """Set the controller targets for the next indentation increment."""

    return ctrl_target


# # ===== 力学量提取 =====
# def extract_results(gym, sim, envs, particle_states):

#     # 将每一帧的1.有限元位置 2.传感器总合力 3.每一点的张力以一个字典的形式返回
#     results = {}

#     results['nodal_coords'] = extract_nodal_coords(gym=gym, 
#                                                     sim=sim, 
#                                                     particle_states=particle_states)  # (num_env x num_nodes x 3)
    
#     results['elem_indices'],results['elem_stresses'] = extract_elem_stresses(gym=gym,
#                                                          sim=sim,
#                                                          envs=envs)  # (num_env x num_elems)
    
#     return results

# def extract_nodal_coords(gym, sim, particle_states):
#     # 提取每个环境中所有点的位置信息
#     # == RETURN FORMAT ==: nodal_coords[env_index][local_node_index] = position(3x1 numpy.array)
#     gym.refresh_particle_state_tensor(sim)
#     num_envs = gym.get_env_count(sim)
#     num_particles = len(particle_states)
#     num_particles_per_env = int(num_particles /  num_envs)
#     nodal_coords = np.zeros((num_envs, num_particles_per_env, 3))
#     for global_particle_index, particle_state in enumerate(particle_states):
#         pos = particle_state[:3]
#         env_index = global_particle_index // num_particles_per_env
#         local_particle_index = global_particle_index % num_particles_per_env
#         nodal_coords[env_index][local_particle_index] = pos.numpy()
    
#     return nodal_coords


# def extract_elem_stresses(gym, sim, envs):
#     # store the indices and row stresses matrix of each element(tetrahedra)
#     # == RETURN FORMAT ==: indices[4*tet_index: 4*tet_index + 4] = tet_indices (4x1 list)
#     # == RETURN FORMAT ==: stresses[env_index][local_tet_index] = stress (3x3 Matrix)

#     (indices, stresses) = gym.get_sim_tetrahedra(sim)
    
#     num_envs = gym.get_env_count(sim)
#     num_tets = len(stresses)
#     num_tets_per_env = int(num_tets / num_envs)
#     all_stresses = []

#     for env_index, env in enumerate(envs):
#         # Get tet range (start, count) for BioTac
#         tet_range = gym.get_actor_tetrahedra_range(env, 0, 0)

#     all_stresses.append(stresses[tet_range.start:(tet_range.start + tet_range.count)])
        
#     return indices,all_stresses
    
# ======== 新的版本，只提取传感器八个点周围的力学信息 ========


def new_extract_results(gym, sim, envs, particle_states, tet_info):

    """
        center idx 为从1到8
        tet_info['centers_point_idx'][center_idx] = list
        tet_info['centers_tet_idx'][center_idx] = [elem_idxs1, elem_idxs2, ...]
    """
    results = {}

    # extract tet bottom point pos
    # results['bottom_point'] = extract_bottom_point(gym, sim, particle_states, tet_info)

    # extract tet pos
    # results['centers_pos'] = extract_centers_pos(gym, sim, particle_states, tet_info)

    # extract tet idx
    results['tet_stress'] = extract_tet_stress(gym, sim, envs, tet_info)

    return results

def extract_bottom_point(gym, sim, particle_states, tet_info):
    """
        get all the bottom point( not tet!!! )
        output:
            all_envs_bottom_pos[env_idx][point_idx] = [x, y, z]
    """
    all_envs_bottom_pos = []

    num_envs = gym.get_env_count(sim)
    gym.refresh_particle_state_tensor(sim)
    num_particles = len(particle_states)
    num_env_paritlce_num = num_particles/num_envs
    
    for env_idx in range(num_envs):
        print(f"!!!!!!!!!!!!!!!!!env_idx{env_idx}!!!!!!!!!!!!!!!!!!")
        env_bottom_pos = []
        point_idx_bias = int(num_env_paritlce_num * env_idx)
        for bottom_idx in tet_info['bottom_idx']:
            bottom_pos = particle_states[point_idx_bias+bottom_idx][:3].numpy().copy()
            bottom_pos[1] = bottom_pos[1] - 4.985
            env_bottom_pos.append(bottom_pos)
        all_envs_bottom_pos.append(env_bottom_pos)

    return all_envs_bottom_pos

def extract_centers_pos(gym, sim, particle_states, tet_info):
    """
        output:
            tets_poses[env_idx][tet_idx] = [x, y, z]
    """
    all_envs_tets = []
    
    num_envs = gym.get_env_count(sim)
    gym.refresh_particle_state_tensor(sim)
    num_particles = len(particle_states)
    num_env_paritlce_num = num_particles/num_envs
    
    for env_idx in range(num_envs):
        env_centers_pos = []
        point_idx_bias = int(num_env_paritlce_num * env_idx)
        for center in tet_info['centers_point_idx']:
            center_pos = np.zeros(3)
            for point_idx in center:
                center_pos += particle_states[point_idx_bias+point_idx][:3].numpy()
            center_pos /= len(center)
            env_centers_pos.append(center_pos)
        all_envs_tets.append(env_centers_pos)
        
    return all_envs_tets

def extract_tet_stress(gym, sim, envs, tet_info):
    """
        input:
        output:
            tets_stress[env_idx][tet_idx] = stress(3x3 Matrix)
    """
    (indices, stresses) = gym.get_sim_tetrahedra(sim)
    num_envs = gym.get_env_count(sim)

    all_stress = []
    
    for env_idx in range(num_envs):
        env_stress = []
        tet_range = gym.get_actor_tetrahedra_range(envs[env_idx], 0, 0)
        for center in tet_info['centers_tet_idx']:
            all_tet_stress = []
            for tet in center:
                all_tet_stress.append(stresses[tet['tet_indx']+tet_range.start]) 

            # calculate the stress
            all_tet_stress = np.array(all_tet_stress)
            stresses_array = np.array([
                [
                    [stress.x.x, stress.y.x, stress.z.x],
                    [stress.x.y, stress.y.y, stress.z.y],
                    [stress.x.z, stress.y.z, stress.z.z]
                ]
                for stress in all_tet_stress # 0: env 1
            ])
            sxx = stresses_array[:, 0, 0]
            syy = stresses_array[:, 1, 1]
            szz = stresses_array[:, 2, 2]
            sxy = stresses_array[:, 0, 1]
            syz = stresses_array[:, 1, 2]
            szx = stresses_array[:, 2, 0]

            stress_von_mises = np.sqrt(0.5 * (
                (sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2 +
                6 * (sxy ** 2 + syz ** 2 + szx ** 2)
            ))

            env_stress.append(stress_von_mises.mean()/1000)
        all_stress.append(env_stress)

    # print("tet stress shape :",all_tet_stress.shape)
    return all_stress

""" 将提取出的results写入硬盘 """
def export_results(results, filepath):
    results_temp = results[ : : 3]
    print("== RESULTS EXPORT == : len of results is: ",len(results))

    # 写入到文件
    with open(filepath, 'wb') as f:
        pickle.dump(results_temp, f)

def reset_indenter_place(gym, envs, indenter_actors, indenter_aim_places):
    for env, actor in zip(envs,indenter_actors):
        result = gym.get_actor_rigid_body_states(env, actor['indenter'], gymapi.STATE_POS)

        print(result[0][0][0])
        result[0][0][0][0] = 0.001*indenter_aim_places[0]
        result[0][0][0][2] = 0.001*indenter_aim_places[1]

        # gym.set_actor_rigid_body_states(env, actor['indenter'],result,  gymapi.STATE_POS)

def indenter_process(ctrl_mode, ctrl_paraments, ctrl_states, flag):
    if ctrl_mode == 'certainForce':
        # update the ctrl_state ctrl_traget according to the ctrl mode
        for index, ctrl_state in enumerate(ctrl_states):
            if ctrl_paraments[index][1]>=0.062 and ctrl_state['state']==0:
                ctrl_state['state']=1
                ctrl_state['ctrl_target']=0
                ctrl_state['wait_time']=10 # dont know how long
            elif ctrl_state['state']==1 and ctrl_state['wait_time']>0:
                ctrl_state['ctrl_target']=0
                ctrl_state['wait_time']-=1
                if ctrl_state['wait_time']==0:
                    ctrl_state['state']=2
            elif ctrl_state['state']==2:
                ctrl_state['ctrl_target']=-0.0003
            else:
                ctrl_state['ctrl_target']=0.0003

    elif ctrl_mode == 'SinMove':
        # start when the indenter touching sensor but no stress
        # the ctrl_para is [times, frequency, scale]
        try:
            move_times = ctrl_paraments['time']
            move_frequency = ctrl_paraments['frequency']
            move_scale = 0.001 * ctrl_paraments['scale']  # unit: meter -> mm
            move_velocity = ctrl_paraments['vel']

        except:
            print("== ERROR == : set ctrl target fault, error control paraments")
            exit()

        for ctrl_state in ctrl_states:
            ctrl_state['move_time'] += 5e-3

            phase = move_frequency * ctrl_state['move_time']

            if phase <= move_times * np.pi:  # Within the specified duration    
                Dx = move_scale * np.sin(phase) - ctrl_state['ctrl_target']
                ctrl_state['ctrl_target'] = move_scale * np.sin(phase)
                # print(ctrl_state['ctrl_target'])

            else:
                ctrl_state['ctrl_target'] = 0.00
                flag[0] = 1


# ===== 渲染循环 =====

def run_sim_loop(gym, sim, viewer, envs, actors, results_path, tet_info, sample_list, Output = True):

    results=[]
    
    # particle state tensor
    particle_state_tensor = gymtorch.wrap_tensor(gym.acquire_particle_state_tensor(sim))
    gym.refresh_particle_state_tensor(sim)

    # indenter运动控制代码
    ctrl_mode = 'SinMove'
    ctrl_para = {'time':sample_list['time'], 'frequency':sample_list['fre'], 'scale': sample_list['sca'], 'vel':0}

    init_indenterState = {'state':0, 'start_time':'', 'ctrl_target':0.00, 'move_time':0.00, 'wait_time':''} # 0 init state -> 1 wait state -> 2 re state
    lis_ctrl_state=[init_indenterState.copy() for _ in range(len(envs))]

    flag = [0]

    tac_vis = TactileVisualizer()
    tac_data_vis = CurveVisualizer(min_val=0, max_val=15, x_length=750)


    while not gym.query_viewer_has_closed(viewer):
        gym.simulate(sim)
        gym.fetch_results(sim, True)
        gym.step_graphics(sim)
        gym.draw_viewer(viewer, sim, False)
        gym.sync_frame_time(sim)

        frame_results = new_extract_results(gym,sim,envs,particle_state_tensor, tet_info)
        indenter_process(ctrl_mode,ctrl_para,lis_ctrl_state, flag)
        set_indenter_state(gym,envs,actors,lis_ctrl_state)
        results.append(frame_results)
        
        # ========== 插入可视化最底层点云的代码 ==============

        output = mlp_predict_single_frame('Network/MLP/model/best_mlp.pth', np.array(frame_results['tet_stress'][0]))

        print(output)
        tac_data_vis.update(output)
        tac_vis.update(output)
        # ========== 上上上 插入调用训练好的模型的代码 上上上 ==============
        
        if flag[0] == 1:
            # plotter.close()
            # np.array(temp_diff)
            # np.save('Sample_data/Training/output/test_diff2.npy', temp_diff)
            pass
            # break


    gym.simulate(sim)
    gym.fetch_results(sim, True)
    gym.step_graphics(sim)
    gym.draw_viewer(viewer, sim, True)
    gym.sync_frame_time(sim)
    gym.clear_lines(viewer)
    tac_vis.close()
    tac_data_vis.close()
    # Clean up
    for env in envs:
        gym.destroy_env(env)
    gym.destroy_viewer(viewer)

    if Output:
        # TODO: 按照方便数据对齐的形势将simulation中的数据输出保存
        export_results(results,results_path)

    del results
    del particle_state_tensor
    print("== FINISHED == ")

# ========== NetWork Training ==============

class FrameMLP(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        input_dim = 8
        output_dim = 8
        
        # 动态创建隐藏层
        for _ in range(mlp_config['num_layers']):
            layers.append(nn.Linear(input_dim, mlp_config['hidden_dim']))
            layers.append(nn.BatchNorm1d(mlp_config['hidden_dim']))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(mlp_config['dropout']))
            input_dim = mlp_config['hidden_dim']
        
        self.feature_extractor = nn.Sequential(*layers)
        self.final_layer = nn.Linear(input_dim, output_dim)
        
    def forward(self, x):
        features = self.feature_extractor(x)
        return self.final_layer(features)

def mlp_predict_single_frame(model_path, input_frame, device='auto'):
    """
    简化版单帧预测函数
    参数：
    model : 加载好的MLP模型实例
    input_frame : numpy数组，形状为[8]
    
    返回：
    output_frame : numpy数组，形状为[8]
    """
    # 转换输入格式
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # 加载保存的配置
    checkpoint = torch.load(model_path, map_location=device)
    
    # 初始化模型
    model = FrameMLP()
    model.load_state_dict(checkpoint['model_state'])
    model.to(device)
    model.eval()

    input_tensor = torch.from_numpy(input_frame.astype(np.float32)).unsqueeze(0)
    
    # 自动检测模型设备
    device = next(model.parameters()).device
    input_tensor = input_tensor.to(device)
    
    # 预测
    model.eval()
    with torch.no_grad():
        output_tensor = model(input_tensor)
    
    # 转换输出格式
    return output_tensor.squeeze(0).cpu().numpy()

# ========== Visulize ==========
# 用于绘制出3d柱状图的类
class Point3DVisualizer:
    
    def __init__(self, isReal):
        """
        初始化绘图窗口，绘制初始状态下的 8 个柱状图，z 值均为 0。
        xy 平面上放置柱体的坐标:
        (0,0), (0,3), (0,6), (3,0), (3,3), (3,6), (6,1.5), (6,4.5)
        """
        self.fig = plt.figure()
        self.ax = self.fig.add_subplot(111, projection='3d')

        # 柱体的初始坐标（z轴初始值为0）
        self.x = np.array([-6.223, 0, 6.223, -6.223, 0, 6.223, -3.302, 3.302])
        self.y = np.array([7.967,7.967, 7.967, 0.474, 0.474, 0.474, -6.892, -6.892])
        self.z = np.zeros(8)
        self.dx = 0.5  # 柱体的宽度（x轴方向）
        self.dy = 0.5  # 柱体的宽度（y轴方向）

        # z轴范围设置为类属性，默认范围为 0~10，可以根据需要修改
        if isReal:
            self.zlim = [-5, 50]
        else:
            self.zlim = [-10, 20000]

        # 初始化绘图窗口
        self._plot_initial_bars()
        plt.show(block=False)  # 非阻塞模式

    def _plot_initial_bars(self):
        """
        内部方法，绘制初始柱状图。
        """
        self.ax.clear()
        colors = plt.cm.jet(np.linspace(0, 1, 8))  # 不同的颜色
        self.ax.bar3d(self.x, self.y, np.zeros_like(self.z), self.dx, self.dy, self.z, color=colors)
        self.ax.set_xlabel('X Axis')
        self.ax.set_ylabel('Y Axis')
        self.ax.set_zlabel('Z Axis')

        # 设置坐标轴范围
        self.ax.set_xlim(-10, 10)
        self.ax.set_ylim(10, -10)
        self.ax.set_zlim(self.zlim[0], self.zlim[1])
        plt.draw()
        plt.pause(0.01)

    def update_z_values(self, z_values):
        """
        更新 8 个柱体的 z 轴高度。
        :param z_values: 长度为 8 的 numpy 数组，表示新的 z 值
        """
        if len(z_values) != 8:
            raise ValueError("z_values must be a numpy array of length 8")
        
        self.z = z_values  # 更新 z 轴高度
        self._plot_initial_bars()
        plt.draw()
        plt.pause(0.01)

    def close(self):
        """
        关闭绘图窗口。
        """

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

# 绘制8个点的vt图
class CurveVisualizer:
    def __init__(self, min_val=0, max_val=40, x_length=100):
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

# 绘制动态点云
class DynamicPointCloudVisualizer:
    def __init__(self, point_cloud):
        """
        初始化方法
        参数:
            point_cloud: [N, 3] 的点云数据数组，表示初始点云
        """
        self.point_cloud = np.array(point_cloud)
        self.fig = plt.figure()
        self.ax = self.fig.add_subplot(111, projection='3d')
        self.scatter = None
        self._initialize_plot()

    def _initialize_plot(self):
        """初始化点云的绘制窗口"""
        self.ax.set_title("Dynamic Point Cloud Visualization")
        self.ax.set_xlabel("X")
        self.ax.set_ylabel("Y")
        self.ax.set_zlabel("Z")
        self.ax.set_xlim(np.min(self.point_cloud[:, 0]), np.max(self.point_cloud[:, 0]))
        self.ax.set_ylim(0.0, 0.023)
        self.ax.set_zlim(np.min(self.point_cloud[:, 2]), np.max(self.point_cloud[:, 2]))

        # self.ax.set_xlim(-0.020, 0.020)
        # self.ax.set_ylim(0.0, 0.015)
        # self.ax.set_zlim(-0.015, 0.015)
        # 绘制初始点云
        self.scatter = self.ax.scatter(self.point_cloud[:, 0],
                                        self.point_cloud[:, 1],
                                        self.point_cloud[:, 2],
                                        c='b', marker='o')
        plt.ion()  # 打开交互模式
        plt.show()

    def update(self, new_point_cloud):
        """
        更新方法，更新点云的状态
        参数:
            new_point_cloud: [N, 3] 的点云数据数组，表示更新后的点云位置
        """
        self.point_cloud = np.array(new_point_cloud)

        # 清空之前的点云并重新绘制
        self.scatter.remove()
        self.scatter = self.ax.scatter(self.point_cloud[:, 0],
                                        self.point_cloud[:, 1],
                                        self.point_cloud[:, 2],
                                        c='b', marker='o')
        # 刷新绘图窗口
        plt.draw()
        plt.pause(0.01)

    def close(self):
        """
        结束方法，关闭绘图窗口
        """
        plt.close(self.fig)

def parse_list(string):
    """
    解析命令行输入的字符串为Python列表。
    """
    return ast.literal_eval(string)

if __name__ == "__main__":
    '''
        目前只接受一个场景内的采样，即输入只有一个位置，输出也只有一个
    '''
    parser = argparse.ArgumentParser(description='你的程序描述')

    parser.add_argument('--sample_id', default= '1.1', type=str, help='Sample pose id')
    parser.add_argument('--sample_method',  default= 'Sinmove', type=str, help='Sample method')
    parser.add_argument('--indenter_name', default= 'cube', type=str, help='Sample indenter name')
    parser.add_argument('--pose', default= [-3.5, -11.5, -35], type=parse_list, help='Poses list(xzr) for each pose')
    parser.add_argument('--time', default= 5, type=float, help='Sample time')
    parser.add_argument('--scale', default= 3, type=float, help='Sample scale')
    parser.add_argument('--frequency', default= 2, type=float, help='Sample frequency')
    parser.add_argument('--exp3', default= True, type=bool, help='Is sample for exp3')

    # parse the args
    args = parser.parse_args()
    sample_id = args.sample_id
    sample_method = args.sample_method
    indenter_name = args.indenter_name
    indenter_pose = args.pose
    
    sample_time = args.time
    sample_scale = args.scale
    sample_frequency = args.frequency
    exp3 = args.exp3

    print('== sample paraments ==')

    sample_list = {'sample_id':sample_id,
                   'indenter_name':indenter_name,
                   'indenter_pose':indenter_pose,
                   'time':sample_time,
                   'fre':sample_frequency,
                   'sca':sample_scale}

    # print(sample_list)

    main(sample_list, exp3)