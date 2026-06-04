#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TDEP/VASP 声子模式分类器 (LA/TA/LO/TO)
--------------------------------------------------
本脚本利用 TDEP 的计算结果，在长波极限下 (q -> 0) 将声子模式严谨地分类为
声学支 (LA/TA) 和 光学支 (LO/TO/红外非活性)。

特性：
- 自动兼容【极性材料(考虑劈裂)】和【非极性材料(不考虑劈裂)】。
- 若无 infile.lotosplitting，自动切换为纯几何位移投影算法。
- 支持手动 q 点选择与手动无劈裂模式控制。
"""

import h5py
import numpy as np
import argparse
import sys
import os

def parse_arguments():
    parser = argparse.ArgumentParser(description="基于 TDEP 计算结果，将声子模式分类为 LA/TA/LO/TO。")
    parser.add_argument("-hdf5", type=str, default="outfile.dispersion_relations.hdf5",
                        help="TDEP色散关系 HDF5 文件的路径")
    parser.add_argument("-loto", type=str, default="infile.lotosplitting",
                        help="包含玻恩有效电荷的文件路径")
    parser.add_argument("-tol", type=float, default=0.85,
                        help="纵向模式认定的投影比例阈值 (默认: 0.85)")
    
    # 手动选择 q 点的开关
    parser.add_argument("--manual", action="store_true",
                        help="开启手动指定 q 点索引的模式 (默认自动寻找最接近 Gamma 的非零 q 点)")
    parser.add_argument("-qindex", type=int, default=1,
                        help="手动模式下指定的 q 点索引")
    
    # 强制不考虑劈裂的开关
    parser.add_argument("--no-split", action="store_true",
                        help="强制开启【无劈裂模式】(适用于非极性材料，如单质硅、金属，或未计算NAC的情况)")
    
    return parser.parse_args()

def read_born_charges(filename, num_atoms):
    """从 infile.lotosplitting 中读取玻恩有效电荷张量 (Z*)"""
    Z_star = np.zeros((num_atoms, 3, 3))
    try:
        with open(filename, "r") as f:
            lines = f.readlines()
            lines = lines[3:] 
            for i in range(num_atoms):
                for j in range(3):
                    row = [float(x) for x in lines[i*3 + j].split()]
                    Z_star[i, j, :] = row
        print(f"✅ [信息] 成功从 '{filename}' 读取到玻恩有效电荷。")
    except Exception as e:
        print(f"❌ [错误] 解析 '{filename}' 失败: {e}。将回退到单位张量。")
        for i in range(num_atoms):
            Z_star[i] = np.eye(3)
    return Z_star

def main():
    args = parse_arguments()
    
    # 1. 读取 HDF5 数据
    try:
        with h5py.File(args.hdf5, 'r') as f:
            q_vectors = f['q_vector'][:]
            frequencies = f['frequencies'][:]
            eig_re = f['eigenvectors_re'][:]
            eig_im = f['eigenvectors_im'][:]
    except Exception as e:
        print(f"❌ [致命错误] 无法读取 HDF5 文件 '{args.hdf5}': {e}")
        sys.exit(1)

    # 2. 动态确定系统尺寸
    num_qpoints = q_vectors.shape[0]
    num_modes = frequencies.shape[1]
    num_atoms = eig_re.shape[2] // 3 
    
    print(f"ℹ️ [系统信息] 检测到当前体系包含: {num_atoms} 个原子，共 {num_modes} 条声子支。")

    # 3. 确定运行模式：极性(考虑劈裂) vs 非极性(不考虑劈裂)
    loto_exists = os.path.exists(args.loto)
    
    if args.no_split:
        print("ℹ️ [运行模式] 用户指定了 `--no-split`，已强制开启【无劈裂/非极性模式】。")
        print("             将采用纯几何位移投影算法进行分类。")
        is_polar = False
    elif not loto_exists:
        print(f"ℹ️ [运行模式] 未检测到有效电荷文件 '{args.loto}'。")
        print("             系统已自动切换为【无劈裂/非极性模式】。将采用纯几何位移投影算法。")
        is_polar = False
    else:
        print(f"ℹ️ [运行模式] 检测到有效电荷文件 '{args.loto}'，已开启【考虑劈裂/极性模式】。")
        Z_star = read_born_charges(args.loto, num_atoms)
        is_polar = True

    # 4. 寻找合适的 q 点 (自动 vs 手动)
    if not args.manual:
        norms = np.linalg.norm(q_vectors, axis=1)
        valid_q_indices = np.where((norms > 1e-5) & (norms < 0.1))[0]
        if len(valid_q_indices) == 0:
            print("⚠️ [警告] 未在 Gamma 点附近找到合适的 q 点。将回退到索引 1。")
            q_index = 1 if num_qpoints > 1 else 0
        else:
            q_index = valid_q_indices[0]
        print(f"ℹ️ [q点选取] 自动模式：已选择第 {q_index} 个 q 点。")
    else:
        q_index = args.qindex
        if q_index < 0 or q_index >= num_qpoints:
            print(f"❌ [致命错误] 手动指定的 q 点索引 {q_index} 超出范围 (0 到 {num_qpoints - 1})。")
            sys.exit(1)
        print(f"ℹ️ [q点选取] 手动模式：使用用户指定的 q 点索引 {q_index}。")

    q_vec = q_vectors[q_index]
    q_norm = np.linalg.norm(q_vec)
    
    if q_norm < 1e-8:
        print("❌ [致命错误] 所选 q 点是绝对 Gamma 点 (0, 0, 0)，在此点处声子的传播方向没有定义。")
        sys.exit(1)
        
    q_dir = q_vec / q_norm
    print(f"       选取的 q 点坐标: {q_vec}")
    print(f"       波矢传播方向 q_dir: {q_dir}\n")

    # 5. 提取并重构所选 q 点处的特征矢量
    freqs = frequencies[q_index]
    eigenvectors = eig_re[q_index] + 1j * eig_im[q_index] 
    eigenvectors = eigenvectors.reshape(num_modes, num_atoms, 3)

    # 6. 分类并输出结果
    header = f"{'模式编号':<6} | {'频率 (THz)':<12} | {'投影比例':<12} | {'声子支分类':<18}"
    print(header)
    print("-" * 55)

    for mode in range(num_modes):
        freq = freqs[mode]
        eig_j = eigenvectors[mode]
        
        # ----------------------------------------------------
        # 模式一：【无劈裂模式】(纯几何投影，适用于非极性材料或声学支)
        # ----------------------------------------------------
        if not is_polar or mode < 3:
            # 使用平方投影占比算法，完美规避质心不动导致的位移求和归零问题
            numerator = 0.0
            denominator = 0.0
            for kappa in range(num_atoms):
                u_k = eig_j[kappa]
                numerator += np.abs(np.dot(u_k, q_dir))**2
                denominator += np.sum(np.abs(u_k)**2)
                
            ratio = numerator / denominator if denominator > 1e-8 else 0.0
            proj_str = f"{ratio:.4f}"
            
            if mode < 3:
                prefix = "LA" if ratio > args.tol else ("TA" if ratio < (1.0 - args.tol) else "混合声学支")
                mode_type = f"{prefix} (声学支)"
            else:
                prefix = "LO" if ratio > args.tol else ("TO" if ratio < (1.0 - args.tol) else "混合光学支")
                mode_type = f"{prefix} (几何分类)"
                
        # ----------------------------------------------------
        # 模式二：【考虑劈裂模式】(极性材料的光学支，基于偶极矩极化投影)
        # ----------------------------------------------------
        else:
            P_j = np.zeros(3, dtype=complex)
            for kappa in range(num_atoms):
                P_j += np.dot(Z_star[kappa], eig_j[kappa])
                
            P_vector_mag = np.linalg.norm(P_j)
            
            if P_vector_mag < 1e-4:
                proj_str = "无偶极矩 (N/A)"
                mode_type = "红外非活性 / 拉曼"
            else:
                P_parallel_val = np.abs(np.dot(P_j, q_dir))
                ratio = P_parallel_val / P_vector_mag
                proj_str = f"{ratio:.4f}"
                
                if ratio > args.tol:
                    mode_type = "LO (纵向光学支)"
                elif ratio < (1.0 - args.tol):
                    mode_type = "TO (横向光学支)"
                else:
                    mode_type = "混合光学支"

        print(f"{mode+1:<8d} | {freq:<12.4f} | {proj_str:<12} | {mode_type:<18}")

    print("-" * 55)
    print("说明提示：")
    print("- 投影比例 -> 1.0 表示振动/极化方向平行于声子传播方向 (纵向模式 LO / LA)。")
    print("- 投影比例 -> 0.0 表示振动/极化方向垂直于声子传播方向 (横向模式 TO / TA)。")
    if is_polar:
        print("- 红外非活性 / 拉曼：该光学振动未引起宏观偶极矩变化，不参与 LO-TO 劈裂。")
    else:
        print("- 当前处于【无劈裂/非极性模式】，所有分类基于原子几何振动方向。")

if __name__ == "__main__":
    main()