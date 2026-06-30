import subprocess
import re
import sys

def filter_output(output):
    """
    过滤输出，去除无意义的字符，保留有意义的字符串。
    根据你的需求，可以自定义这个函数。
    """
    # 假设无意义的字符是连续的数字
    meaningful_output = re.sub(r'\d+', '', output)
    return meaningful_output

def run_script(script_path, input_datas):
    """
    执行指定的Python脚本，并传递输入数据。
    捕获输出，并过滤后保存。
    """
    python_interpreter_path = sys.executable  # 使用当前 Python 解释器
    try:
        # 执行脚本，捕获输出
        result = subprocess.run([python_interpreter_path, script_path] + input_datas.split(), 
                                text=True, capture_output=True, check=True)
        print(result.stdout)
    except subprocess.CalledProcessError as e:
        print(f"Error: {e.stderr}")
    except Exception as e:
        print(f"An error occurred: {e}")

def list_to_string(lst):
    # 使用 join 方法将列表中的元素转换为字符串，并用逗号连接
    result = '[' + ','.join(map(str, lst)) + ']'
    return result

import pickle
def read_pkl(filepath):
    with open(filepath, 'rb') as f:
        file = pickle.load(f)
    return file

def sample_with_file(sample_file_path, aim_idx = -1, exp3 = False, complex_model = False):
    """
        dict:
            indenter_name = ''
            sample_place = [x, y, r] # r是旋转角度，需要经过函数和现实中进行标定, z 轴值则在采样代码中标定
            fre = 
            sca = 
            time = 

    """
    if complex_model:
        script_path = "simulation/sample_getMoreInfo.py"
    else:
        script_path = 'simulation/sample.py'

    sample_list = read_pkl(sample_file_path)
    
    if aim_idx != -1:
        sample = sample_list[aim_idx]
        sample_idx = str(aim_idx)
        indenter_name = sample['name']

        pose = list_to_string(sample['sample_place'])
        aim_fre = str(sample['fre'])
        aim_sca = str(sample['sca'])
        aim_time = str(sample['time'])

        input_data = ' --indenter_name ' + '7_Big_L' + ' --pose ' + pose + ' --sample_id ' + sample_idx +' --frequency ' + aim_fre + ' --scale ' + aim_sca + ' --time ' + aim_time 
        run_script(script_path, input_data)
    else:
        for idx, sample in enumerate(sample_list):

            sample_idx = str(idx)
            indenter_name = '7_Big_L' # !!!!!!!!!!!!!!!!!!!!

            pose = list_to_string(sample['sample_place'])
            aim_fre = str(sample['fre'])
            aim_sca = str(sample['sca'])
            aim_time = str(sample['time'])

            if exp3:
                input_data = ' --indenter_name ' + indenter_name + ' --pose ' + pose + ' --sample_id ' + sample_idx +' --frequency ' + aim_fre + ' --scale ' + aim_sca + ' --time ' + aim_time + ' --exp3' + ' 1'
            else:
                input_data = ' --indenter_name ' + indenter_name + ' --pose ' + pose + ' --sample_id ' + sample_idx +' --frequency ' + aim_fre + ' --scale ' + aim_sca + ' --time ' + aim_time
            run_script(script_path, input_data)

            print(f"finish: {idx}/{len(sample_list)}")

if __name__ == "__main__":
    # # MLP:sample for all the indenter
    # aim_path = 'example/sample_list/1_Cylinder_MLP.pkl'
    # sample_with_file(aim_path, exp3=False, complex_model=True)

    # # EXP3: Sim sample for all the indenter
    # aim_path = 'example/sample_list/epx3_sim.pkl'
    # sample_with_file(aim_path, exp3=True, complex_model=False)

    # EXP3: single sample
    aim_path = 'example/sample_list/epx3_real.pkl'
    sample_with_file(aim_path, exp3=False, complex_model=False, aim_idx=14)

    # - 为实验三单独采样一次 -
    # exp3_data_path = 'Sample_data/Sample_list/cylinder_test.pkl'
    # sample_with_file(exp3_data_path, exp3=False)
    
    # a1 = read_pkl('Sample_data/Sample_list/epx3_list.pkl')
    # print(a1)