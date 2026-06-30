import subprocess
import os
import sys


def run_cpp_executable(cpp_exec_path, arg_list):
    """
    调用C++编译的可执行文件并处理输出
    
    :param cpp_exec_path: C++可执行文件的路径
    :param arg_list: 传递给可执行文件的参数列表
    """
    try:
        process = subprocess.Popen([cpp_exec_path] + arg_list, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        stdout, stderr = process.communicate()
        
        if process.returncode == 0:
            print("可执行文件运行成功")
            print("输出内容：", stdout)
        else:
            print("可执行文件运行失败")
            print("错误信息：", stderr)
            
    except FileNotFoundError:
        print(f"文件未找到：请确保{cpp_exec_path}路径正确")
    except Exception as e:
        print(f"运行时发生错误：{e}")


if __name__ == "__main__":
    # 示例使用
    cpp_executable_path = "tool_scripts/fTetWild/build/FloatTetwild_bin"
    arg1 = "-i" + "3D_material/sensor/mesh/0-2.STL"
    arg2 = "-o" + "/home/origami/Coding/github/DatadrivenSensor/3D_material/sensor_complex/row_msh/"
    arg3 = "-l 0.05"
    arg4 = "-e 0.001"

    arguments = [arg1, arg2, arg3]
    run_cpp_executable(cpp_executable_path, arguments)