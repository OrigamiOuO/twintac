'''
    提取mesh文件中的tet信息
    
    用法:
        python msh2tet.py <input.msh> <output.tet>
'''
import meshio
import sys
import os


def convert_msh_to_tet(input_path, output_path):
    """将 .msh 文件转换为 .tet 文件"""
    mesh = meshio.read(input_path)
    node_coords = mesh.points
    tetrahedra = mesh.cells[0].data

    with open(output_path, 'w') as output_file:
        output_file.write(f'# Total number of vertices: {len(node_coords)}\n')
        for coord in node_coords:
            output_file.write(f'v {coord[0]} {coord[1]} {coord[2]} 0\n')
        output_file.write('\n')
        output_file.write(f'# Total number of tetrahedra: {len(tetrahedra)}\n')
        for tet in tetrahedra:
            output_file.write(f't {tet[0]} {tet[1]} {tet[2]} {tet[3]}\n')
    
    print(f"转换完成: {input_path} -> {output_path}")


if __name__ == "__main__":
    if len(sys.argv) >= 3:
        convert_msh_to_tet(sys.argv[1], sys.argv[2])
    else:
        # 默认路径 (向后兼容)
        default_input = '3D_material/sensor_complex/row_msh/_.msh'
        default_output = '3D_material/sensor_complex/mesh/jiji_tet.tet'
        if os.path.exists(default_input):
            convert_msh_to_tet(default_input, default_output)
        else:
            print(f"用法: python msh2tet.py <input.msh> <output.tet>")
            print(f"默认文件未找到: {default_input}")