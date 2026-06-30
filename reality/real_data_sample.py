"""
   to be graceful !!!
包含三个部分：
    1.机械臂的操作部分
    2.tactile sensor的数据采集部分
    3.ft sensor的数据采集部分

"""
#   y_delta = np.sin(3*dt)*3
import numpy as np
import threading
import signal
# import keyboard
import time
import socket
import struct
import queue
import serial
import sys
import math

import datetime
import random
import traceback

# import open3d as o3d
# from scipy.interpolate import Rbf
# import serial

from xarm.wrapper import XArmAPI

stop_event = threading.Event()

# to sample for Wu`s work
signal_event = threading.Event()

sleep_time = 1 # 单位 秒

class RobotMain(object):
    """Robot Main Class"""
    def __init__(self, robot, p_init = None, **kwargs):
        # **kwargs为关键字参数，可以在创建时将多余的(a="",b="")形式的参数存储起来
        self.alive = True
        self._arm = robot
        self._ignore_exit_state = False
        self._tcp_speed = 10
        self._tcp_acc = 200
        self._angle_speed = 20
        self._angle_acc = 500
        self._vars = {}
        self._funcs = {}
        self._robot_init()

        self.data = {}
        self.length = 0.0

        try:
            self._tcp_speed = 200
            self._tcp_acc = 10000
            if p_init != None:
                code=self.arm.set_position(*p_init, speed=self._tcp_speed, mvacc=self._tcp_acc, radius=-1.0,is_radian=False,wait=True)
                if not self._check_code(code, 'set_position'):
                    return
        except Exception as e:
            self.pprint('MainException: {}'.format(e))
        finally:
            self._arm.set_mode(1) # 0 position 1 servp
            self._arm.set_state(0)

        self.xarm_thread=threading.Thread(target=self.xarm_loop,args=['SinMove']) # SinMove, certainForce
        # print("INIT(1/3): == xarm thread ==")
    # Robot init

    def _robot_init(self):
        self._arm.clean_warn()
        self._arm.clean_error()
        self._arm.motion_enable(True)
        self._arm.set_mode(0)
        self._arm.set_state(0)
        time.sleep(1)
        self._arm.register_error_warn_changed_callback(self._error_warn_changed_callback)
        self._arm.register_state_changed_callback(self._state_changed_callback)

    # Register error/warn changed callback
    def _error_warn_changed_callback(self, data):
        if data and data['error_code'] != 0:
            self.alive = False
            self.pprint('err={}, quit'.format(data['error_code']))
            self._arm.release_error_warn_changed_callback(self._error_warn_changed_callback)

    # Register state changed callback
    def _state_changed_callback(self, data):
        if not self._ignore_exit_state and data and data['state'] == 4:
            self.alive = False
            self.pprint('state=4, quit')
            self._arm.release_state_changed_callback(self._state_changed_callback)

    def _check_code(self, code, label):
        if not self.is_alive or code != 0:
            self.alive = False
            ret1 = self._arm.get_state()
            ret2 = self._arm.get_err_warn_code()
            self.pprint('{}, code={}, connected={}, state={}, error={}, ret1={}. ret2={}'.format(label, code, self._arm.connected, self._arm.state, self._arm.error_code, ret1, ret2))
        return self.is_alive

    @staticmethod
    def pprint(*args, **kwargs):
        try:
            stack_tuple = traceback.extract_stack(limit=2)[0]
            print('[{}][{}] {}'.format(time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(time.time())), stack_tuple[1], ' '.join(map(str, args))))
        except:
            print(*args, **kwargs)

    @property
    def arm(self):
        return self._arm

    @property
    def VARS(self):
        return self._vars

    @property
    def FUNCS(self):
        return self._funcs

    @property
    def is_alive(self):
        if self.alive and self._arm.connected and self._arm.error_code == 0:
            if self._ignore_exit_state:
                return True
            if self._arm.state == 5:
                cnt = 0
                while self._arm.state == 5 and cnt < 5:
                    cnt += 1
                    time.sleep(0.1)
            return self._arm.state < 4
        else:
            return False

    def move_arm(self, aim_pos):
        self._arm.set_mode(0) # 0 position 1 servp
        self._arm.set_state(0)        
        code=self.arm.set_position(*aim_pos, speed=self._tcp_speed, mvacc=self._tcp_acc, radius=-1.0,is_radian=False,wait=True)
        if not self._check_code(code, 'set_position'):
            print(f"move arm faile : {code}")
            
        self._arm.set_mode(1) # 0 position 1 servp
        self._arm.set_state(0)
        print("move arm success")

    def xarm_loop(self, touch_method, move_args=None):
        '''
            总采样循环：
            method只有KeepReceive,即按压过程中一直接受信号,同时采样只进行一个定频定幅简谐运动
            目前只更改frequency, scale, tims
        '''
        #   paraments check
        self.data = {}
        self.length = 0.0
               
        if touch_method == "SinMove":
            # 指定初始位置紧贴传感器平面，以初始位置为0点进行简谐运动
            code, pose_init = self._arm.get_position()

            frequency = move_args[0]
            scale = move_args[1]
            times = move_args[2]

            start_time = time.time()
            dt = time.time()-start_time

            while self.arm.connected and self.arm.state != 4 and not stop_event.is_set() and frequency * dt < (times * np.pi):
                # update position  
                dt = time.time()-start_time
                z_delta=scale*np.sin(frequency*dt)
                # row_delta = 60*np.sin(dt)
                mvpose=pose_init.copy()
                mvpose[2] -= z_delta

                # send order
                code = self.arm.set_servo_cartesian(mvpose)
                if not self._check_code(code, 'set_servo_cartesian'):
                    return

                # time sleep
                time.sleep(0.01)
                
            # stop_event.set()       
            
        elif touch_method == "certainForce":
            # 初始位置不贴着传感器，而是一直向下按压直到达到指定力的大小（力的大小还未确定）
            code, pose_init = self._arm.get_position()

            self.data['time'] = []
            self.data['value'] = []

            sleep_time = move_args[0]

            signal_event.clear()

            start_time = time.time()
            mvpose = pose_init.copy()
            init_pose = pose_init.copy()
            z_delta=0.01   # !!!! 这里之后可以考虑用一个统一的参数列表 !!!!
            paused_time=0
            while self.arm.connected and self.arm.state != 4 and not stop_event.is_set():
                # update position  
                dt = time.time()-start_time
                if not signal_event.is_set():
                    mvpose[2] -= z_delta
                    self.length += z_delta
                elif paused_time < sleep_time:
                    # 没有被暂停过
                    paused_time+=0.01
                elif paused_time >= sleep_time:
                    # 已经达到指定暂停时间
                    mvpose[2] += z_delta
                    if mvpose[2] >= init_pose[2]:
                        signal_event.clear()
                        break

                # order sending
                code = self.arm.set_servo_cartesian(mvpose)
                if not self._check_code(code, 'set_servo_cartesian'):
                    return     

                time.sleep(0.01)
            stop_event.set()

        elif touch_method == 'diy_orbit':
            code, pose_init = self._arm.get_position()

            self.data['time'] = []
            self.data['value'] = []
            self.length = 0
            start_time = time.time()
            
            dt = time.time()-start_time

            # an X(t) = 2sin(2t)
            while self.arm.connected and self.arm.state != 4 and 1 * dt < np.pi:
                # update position  
                dt = time.time()-start_time
                z_delta=2*np.sin(2*dt)
                mvpose=pose_init.copy()
                mvpose[2] -= z_delta
                self.data['time'].append(time.time() - start_time)
                self.length += z_delta
                self.data['value'].append(self.length)

                # send order
                code = self.arm.set_servo_cartesian(mvpose)
                if not self._check_code(code, 'set_servo_cartesian'):
                    return

                # time sleep
                time.sleep(0.01)

            # an X(t) = 2sin(2t)
            start_time = time.time()
            dt = time.time() - start_time
            while self.arm.connected and self.arm.state != 4 and 1 * dt < np.pi:
                # update position  
                dt = time.time()-start_time
                z_delta=2*np.sin(2*dt)
                mvpose=pose_init.copy()
                mvpose[2] -= z_delta
                self.data['time'].append(time.time() - start_time)
                self.length += z_delta
                self.data['value'].append(self.length)

                # send order
                code = self.arm.set_servo_cartesian(mvpose)
                if not self._check_code(code, 'set_servo_cartesian'):
                    return

                # time sleep
                time.sleep(0.01)  

            time.sleep(2)

            # an X(t) = 4sin(1t)
            start_time = time.time()
            dt = time.time() - start_time
            while self.arm.connected and self.arm.state != 4 and 1 * dt < np.pi:
                # update position  
                dt = time.time() - start_time
                z_delta=4*np.sin(1*dt)
                mvpose=pose_init.copy()
                mvpose[2] -= z_delta
                self.data['time'].append(time.time() - start_time)
                self.length += z_delta
                self.data['value'].append(self.length)
                # send order
                code = self.arm.set_servo_cartesian(mvpose)
                if not self._check_code(code, 'set_servo_cartesian'):
                    return

                # time sleep
                time.sleep(0.01)
            
            time.sleep(2)
            stop_event.set()     

    def creat_xarm_thread(self,move_method, move_args=None):
        self.xarm_thread = threading.Thread(target=self.xarm_loop, args=[move_method, move_args, ])

    # Robot Main Run
    def run(self):
        # print("BEGIN(1/3): == xarm thread ==")
        self.xarm_thread.start()

    def shut_down(self):
        self.xarm_thread.join()
        # print(self.length)
        self.data['value'] = np.array(self.data['value'])
        self.data['time'] = np.array(self.data['time'])
        return self.data
        # print("END(1/3): == xarm thread ==")

        
        
PORT = 49152
FT_IPaddress="192.168.1.1"
class FTsensor_controller:
    def __init__(self, method, force_boundary):
        '''
            name 是文件在path下的大文件夹路径
            id是这次采样的序号，在小文件夹下的id
        '''
        if method not in ["Send&Receive","Average&Signal","KeepReceive"]:
            raise ValueError(f"ERROR: == FTsensor thread == : Invalid input method {method}")
        self.FT_thread=threading.Thread(target=self.send_and_receive_thread,args=[method, force_boundary])
        self.data = {}
        # print("INIT(2/3): == FTsensor thread ==")

    def create_request(self,order="begin",num_samples=0):
        header=0x1234

        if order=="begin":
            cmd_code=2
        elif order=="end":
            cmd_code=0

        return struct.pack("!HHI",header,cmd_code,num_samples)

    def parse_response(self,data):
        FTData = list(struct.unpack("!6i", data[12:]))
        return FTData
    
    def collect_data(self,sock):
        try:
            response, _ = sock.recvfrom(36)
            data = self.parse_response(response)
        except socket.timeout:
            print("ERROR: == FTsensor thread == : Timeout occurred, no data received.")

        return data

    def calculate_average(self,samples):
        averages = [sum(col) / len(samples) for col in zip(*samples)]
        return averages

    def send_and_receive_thread(self,method, force_boundary):

        self.data['data'] = []
        self.data['time'] = []

        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.bind(('', PORT))
        sock.settimeout(5)

        num_sample_map={
            "KeepReceive":0,
            "Send&Receive":1,
            "Average&Signal":10
        }
        # print("== FTsensor thread == : use method :",method," num_sample is ",num_sample_map[method])
        if force_boundary == 0.0:
            # file=open(save_path, "w")
            # file.write(f"method : {method}\t num_sample is {num_sample_map[method]}\n")
            # 不再使用txt进行数据保存
            pass

        request = self.create_request(order="begin",num_samples=num_sample_map[method])
        try:
            sock.sendto(request, (FT_IPaddress, PORT))

            start_time = time.time()

            # if force_boundary == 0.0:
            #     file.write(f"begin time is {start_time}\n")

            while not stop_event.is_set():

                if method=="KeepReceive":
                    sample=self.collect_data(sock)

                    self.data['time'].append(time.time() - start_time)
                    self.data['data'].append(sample)
                    # print(sample)

                    if sample[2] <= force_boundary and not signal_event.is_set():
                        # 到达指定受力限制
                        print(f"Arrive boundary {force_boundary}")
                        signal_event.set()

                # if method=="Send&Receive":
                #     sample=self.collect_data(sock)
                #     # timestamp = time.time()-start_time
                #     timestamp = datetime.datetime.now()
                #     if force_boundary == 0.0:
                #         file.write(f"{timestamp} value: {sample}\n")
                #     time.sleep(0.001)
                #     sock.sendto(request, (FT_IPaddress, PORT))

                # elif method=="Average&Signal":
                #     # calculte the average until reach the aim force
                #     samples=[]
                #     for i in range(10):
                #         samples.append(self.collect_data(sock))
                #     sample_average=self.calculate_average(samples)
                #     if not signal_event.is_set():
                #         print(sample_average[2])
                #     if sample_average[2]<=force_boundary:
                #         if not signal_event.is_set():
                #             print("Arrive boundary")
                #         signal_event.set()
                        
                #     timestamp = datetime.datetime.now()
                #     if force_boundary == 0.0:
                #         file.write(f"{timestamp} average value: {sample_average}\n")
                #     # time.sleep(0.01) 
                #     time.sleep(0.001)
                #     sock.sendto(request, (FT_IPaddress, PORT)) 

        except Exception as e:
            print(f"ERROR: == FTsensor thread == : Error in send_and_receive_thread: {e}")                  
        finally:
            request = self.create_request(order="end")
            sock.sendto(request, (FT_IPaddress, PORT))
            time.sleep(0.5)
            sock.close()

    def run(self):
        # print("BEGIN(2/3): == FTsensor thread ==")
        self.FT_thread.start()
        
    def shut_down(self):
        self.FT_thread.join()
        self.data['data'] = np.array(self.data['data'])
        self.data['time'] = np.array(self.data['time'])
        return self.data
        # print("END(2/3): == FTsensor thread ==")

class TACsensor_controller:
    """
        和触觉传感器沟通交换的类
        主要方法：
            1.和传感器串口建立连接
            2.在调用receive_stream()方法后单开一个线程开始接受传感器信息流，默认将其记录在内存中，并每隔1秒输出一次平均值
            3.调用shut_down()函数后结束2.中进程，并根据参数决定是否要将内存中的信息流输出or记录成指定路径下的文件
            4.初始化函数中更改参数，已经建立好后无法再更改

    """
    def __init__(self):
        self.ser=serial.Serial('COM4', 921600)
        self.loop_thread=threading.Thread(target=self.read_serial_loop,args=[])

        print("INIT(3/3): == TACsensor thread ==")

    def read_serial_loop(self):
        self.data = {}
        self.data['data'] = []
        self.data['time'] = []

        try:
            start_time = time.time()
            
            while not stop_event.is_set(): 
                line=self.ser.readline()
                timestamp = time.time()-start_time
                data_list = [float(val) for val in line.split()]
                
                if len(data_list)!=8:
                    # invalid input
                    continue

                self.data['data'].append(data_list)
                self.data['time'].append(timestamp)
       
        except Exception as e:
            print("ERROR: == TACsensor thread == : {e}",e)
        finally:
            self.ser.close()
                
    def run(self):
        print("BEGIN(3/3): == TACsensor thread ==")
        self.loop_thread.start()

    def shut_down(self):
        self.loop_thread.join()
        self.data['time'] = np.array(self.data['time'])
        self.data['data'] = np.array(self.data['data'])
        print("END(3/3): == TACsensor thread ==")
        return self.data
        

def handle_keyboard_interrupt(signum, frame):
    print("!!! KeyboardInterrupt !!! : begin to end")
    stop_event.set()  

import pickle
def read_pkl(filepath):
    with open(filepath, 'rb') as f:
        file = pickle.load(f)
    return file

def sample_with_sample_list(sample_list_path):
    '''
        sample_list格式
        dict:
            indenter_name = ''
            sample_place = [x, y, r]
            fre = 
            sca = 
            time = 
    '''

    # 多线程处理程序手动终止所需
    signal.signal(signal.SIGINT, handle_keyboard_interrupt)
    init_pos = [98.7, -422.7, 166.2, 180, 0.1, -45.2]

    arm = XArmAPI('192.168.1.200', baud_checkset=False)
    robot_main = RobotMain(init_pos,arm)

    # 文件再Sample下的目录
    name = 'sample_data\\reality\\vali\\cube'

    sample_list = read_pkl(sample_list_path)
    move_methods = ['SinMove',]
    
    for idx, sample in enumerate(sample_list):
        idx = idx
        print(idx)
        move_args=[]
        move_args.append(sample['fre'])
        move_args.append(sample['sca'])
        move_args.append(sample['time']) # 暂且不改变采样次数

        # 移动到指定采样点
        sample_place = toRobot(sample['sample_place'])
        robot_main.move_arm(sample_place)

        # 等待键盘点击
        # keyboard_input=input("wait to begin")

        time.sleep(1.0)
        this_id = str(idx) + '.' 
        robot_main.creat_xarm_thread('SinMove',move_args)
        TACsensor = TACsensor_controller(this_id,name)

        time.sleep(2.0)

        robot_main.run()
        TACsensor.run()

        while not stop_event.is_set():
            time.sleep(0.01)

        robot_main.shut_down()
        TACsensor.shut_down()

        robot_main.move_arm(init_pos)
        time.sleep(1.0)
        stop_event.clear()

def toRobot(sample_place):
    # 根据sample_place的值生成机械臂坐标下的位置矢量
    # sample_place = [x, y, r]
    # 目前的基准参数 
    # x轴 短轴 94.5 - 124 宽 26
    # y轴 长轴 -344.0 - -304.7 长 36
    # z轴 -139.5为刚好接触 负方向为向下
    # 旋转轴 164 负方向为正方向

    real_place = [0.0, 0.0, 0.0, 180.0, 0.1, 0.0]

    # xy方向上还要考虑边框厚度
    real_place[0] = 72.5 + 1.5 + sample_place[0]
    real_place[1] = -448.7 + 1.5 + sample_place[1]
    real_place[2] = 155

    real_place[5] = -45.2 + sample_place[2]
    return real_place

def yatao_sample():

    # # 校准所用代码
    # signal.signal(signal.SIGINT, handle_keyboard_interrupt)
    # FTsensor = FTsensor_controller("KeepReceive" ,'bias' ,0 ,'reality')
    # FTsensor.run()
    # while not stop_event.is_set():
    #     time.sleep(0.01)
    # FTsensor.shut_down()

    # init_pos = [-150.8, -430.4, -230.0, 0.0, 0.0, 180.0]
    arm = XArmAPI('192.168.1.200', baud_checkset=False)
    
    robot_main = RobotMain(arm)
    this_id = '0'
    name = '.0'
    force = 9
    force = (-1) * force * 10000 / 0.00980665 + (1966990.8805124299)
    FTsensor = FTsensor_controller("KeepReceive",this_id,force,name)
    robot_main.creat_xarm_thread('certainForce',[7])

    robot_main.run()
    FTsensor.run()

    # --- thread loop ---
    while not stop_event.is_set():
        time.sleep(0.01)

    # --- end all the thread ---
    robot_main.shut_down()
    FTsensor.shut_down()

# 只采样TAC sensor数据
def sample_byU():
    # sample init
    TACsensor = TACsensor_controller()
    # buffer time
    time.sleep(2.0)

    print('开始测试')
    TACsensor.run()
    start_time = time.time()

    while time.time() - start_time <= 5.0:
        time.sleep(0.01)

    # sample end
    stop_event.set()
    tac_final = TACsensor.shut_down()

    tac_final['data'] = tac_final['data'] - tac_final['data'][0]

    with open('sample_data\\exp1-2\\test\\X.pkl', 'wb') as file:
        # 将对象 data 序列化并写入到文件中
        pickle.dump(tac_final, file)

# 没有FT sensor参与情况下在当前位置进行采样
def sample_aimPlace():
    # 机械臂线程初始化
    robot_main = RobotMain(XArmAPI('192.168.1.200', baud_checkset=False))

    # Tac Init
    TACsensor = TACsensor_controller()

    # Tac sensor calibration
    time.sleep(2)
    start_time = time.time()
    TACsensor.run()
    while time.time() - start_time <= 3:
        time.sleep(0.01)
    stop_event.set()
    tac_calibration_data = TACsensor.shut_down()
    tac_calibration = tac_calibration_data['data'].mean(axis=0)
    stop_event.clear()

    # sample init
    TACsensor = TACsensor_controller()
    move_args=[]
    move_args.append(1.0) # frequency
    move_args.append(1.0) # scale
    move_args.append(1.0) # time
    robot_main.creat_xarm_thread('SinMove', move_args)

    # buffer time
    time.sleep(2.0)

    TACsensor.run()
    start_time = time.time()
    time.sleep(1.0)
    robot_main.run()

    while time.time() - start_time <= 8.0:
        time.sleep(0.01)

    # sample end
    stop_event.set()
    tac_final = TACsensor.shut_down()

    tac_final['data'] = tac_final['data'] - tac_calibration

    with open('sample_data\\exp1-2\\tac_cube1.pkl', 'wb') as file:
        # 将对象 data 序列化并写入到文件中
        pickle.dump(tac_final, file)

# 正式版使用，在一次采样过程中拟合FT和TAC间的相关性
def sample_with_aim_list(force):
    # 多线程处理程序手动终止所需
    # signal.signal(signal.SIGINT, handle_keyboard_interrupt)
    arm = XArmAPI('192.168.1.200', baud_checkset=False)
    robot_main = RobotMain(arm) # with no init p5

    FTsensor = FTsensor_controller("KeepReceive", 0.0)  
    TACsensor = TACsensor_controller()

    # FT sensor calibration
    start_time = time.time()
    FTsensor.run()
    while time.time() - start_time <= 3:
        time.sleep(0.01)
    stop_event.set()
    ft_calibration_data = FTsensor.shut_down()
    force_calibration = ft_calibration_data['data'].mean(axis=0)[2]
    stop_event.clear()
    print('FT cali over')

    # Tac sensor calibration
    time.sleep(2)
    start_time = time.time()
    TACsensor.run()
    while time.time() - start_time <= 3:
        time.sleep(0.01)
    stop_event.set()
    tac_calibration_data = TACsensor.shut_down()
    tac_calibration = tac_calibration_data['data'].mean(axis=0)
    stop_event.clear()
    print("TAC cali over")

    # 校准完毕，正式采样
    TACsensor = TACsensor_controller()
    force = (-1) * force * 10000 / 0.00980665 + (force_calibration)
    FTsensor = FTsensor_controller("KeepReceive", force)
    robot_main.creat_xarm_thread('certainForce',[1]) # 括号内为停留时间
    time.sleep(2.0)

    TACsensor.run()
    FTsensor.run()
    robot_main.run()
    
    while not stop_event.is_set():
        time.sleep(0.01)

    ft_final = FTsensor.shut_down()
    tac_final = TACsensor.shut_down()

    ft_final['data'] = (ft_final['data'][:, 2] - force_calibration) * 10000 / 0.00980665
    tac_final['data'] = tac_final['data'] - tac_calibration
    print(tac_final['data'].max())

# 正式版使用，了解
def sample_FT_and_TAC():
    arm = XArmAPI('192.168.1.200', baud_checkset=False)
    robot_main = RobotMain(arm) # with no init p5

    stop_event.clear()
    signal_event.clear()


# 正式版使用
def sample_with_force(sample_place_id):
    '''
        在一个指定位置进行多次采样，每次用不同的力按压到指定位置后停止，收集力与按压深度的关系
    '''
    arm = XArmAPI('192.168.1.200', baud_checkset=False)
    robot_main = RobotMain(arm) # with no init p5
    FT_data_path = 'FT_sensor'
    certain_force_data_path = FT_data_path + '/certain_force/'
    robot_mv_data_path = 'Robot/'

    # 指定力的大小
    for sample_id, force in enumerate([1]): # 修改力的大小
        stop_event.clear()
        signal_event.clear()
        # 先校准
        
        certain_force_path = certain_force_data_path + str(sample_id) + '.pkl'
        # calibration_data_path = calibration_data_dir + str(sample_id) + '.pkl'
        FTsensor = FTsensor_controller("KeepReceive", 0.0)

        # 采五秒钟数据进行校准
        start_time = time.time()
        FTsensor.run()
        while time.time() - start_time <= 3:
            time.sleep(0.01)
        stop_event.set()
        ft_data = FTsensor.shut_down()
        ft_force_data = np.array(ft_data['data'])
        # with open(calibration_data_path, 'wb') as file:
        #     # 将对象 data 序列化并写入到文件中
        #     pickle.dump(ft_data, file)
        force_calibration = ft_force_data.mean(axis=0)[2]
        print(force_calibration)
        force = (-1) * force * 10000 / 0.00980665 + (force_calibration)

        # 开始使用校准完后的力进行机械臂测力过程
        stop_event.clear()

        robot_main.creat_xarm_thread('certainForce',[1]) # 5 停留时间
        FTsensor = FTsensor_controller("KeepReceive", force)
        robot_main.run()
        FTsensor.run()
        while not stop_event.is_set():
            time.sleep(0.01)

        # --- end all the thread ---
        robot_mv_data = robot_main.shut_down()
        sample_ft_data = FTsensor.shut_down()
        robot_data_path = robot_mv_data_path + str(sample_id) + '.pkl'
        # with open(robot_data_path, 'wb') as file:
        #     # 将对象 data 序列化并写入到文件中
        #     pickle.dump(sample_ft_data, file)

        # with open(certain_force_path, 'wb') as file:
        #     # 将对象 data 序列化并写入到文件中
        #     pickle.dump(sample_ft_data, file)    
        # print("robot move:",length)


def sample_with_AIM_path():
    # 机械臂线程初始化
    robot_main = RobotMain(XArmAPI('192.168.1.200', baud_checkset=False))

    # Tac Init
    TACsensor = TACsensor_controller()

    # Tac sensor calibration
    time.sleep(2)
    start_time = time.time()
    TACsensor.run()
    while time.time() - start_time <= 3:
        time.sleep(0.01)
    stop_event.set()
    tac_calibration_data = TACsensor.shut_down()
    tac_calibration = tac_calibration_data['data'].mean(axis=0)
    stop_event.clear()

    # sample init
    TACsensor = TACsensor_controller()

    robot_main.creat_xarm_thread('diy_orbit')

    # buffer time
    time.sleep(2.0)

    TACsensor.run()
    start_time = time.time()
    time.sleep(1.0)
    robot_main.run()
    while not stop_event.is_set():
        time.sleep(0.01)

    tac_final = TACsensor.shut_down()

    tac_final['data'] = tac_final['data'] - tac_calibration

    robot_data = robot_main.shut_down()

    aim_npy = tac_final['data']
    print(aim_npy.max())
    np.save('sample_data\\exp2\\orbit2_TAC.npy', aim_npy)
    
    # with open('sample_data\\exp2\\orbit2_TAC.pkl', 'wb') as file:
    #     # 将对象 data 序列化并写入到文件中
    #     pickle.dump(tac_final, file)
    # with open('sample_data\\exp2\\orbit2_Robot.pkl', 'wb') as file:
    #     pickle.dump(robot_data, file)

if __name__=="__main__":
    # calibration_point_sample()
    # yatao_sample()
    # sample_with_force(0.5)
    # sample_with_aim_list(2.5)

    # exp1-2
    # sample_aimPlace()

    # 测试一下超分的作用，收集数据
    # sample_byU()
   sample_with_AIM_path()