import h5py
import numpy as np

num_atoms = 10
num_modes = 30

# ==========================================
# 1. 读取 infile.lotosplitting 中的玻恩有效电荷 (Z*)
# ==========================================
Z_star = np.zeros((num_atoms, 3, 3))
try:
    with open("infile.lotosplitting", "r") as f_bec:
        lines = f_bec.readlines()
        lines = lines[3:] 
        for i in range(num_atoms):
            for j in range(3):
                row = [float(x) for x in lines[i*3 + j].split()]
                Z_star[i, j, :] = row
    print("✅ 成功从 infile.lotosplitting 读取到玻恩有效电荷 (Z*)。\n")
except Exception as e:
    print(f"⚠️ 读取 infile.lotosplitting 失败 ({e})。请检查文件。\n")

# ==========================================
# 2. 读取 HDF5 数据
# ==========================================
with h5py.File('outfile.dispersion_relations.hdf5', 'r') as f:
    q_vectors = f['q_vector'][:]
    frequencies = f['frequencies'][:]
    eig_re = f['eigenvectors_re'][:]
    eig_im = f['eigenvectors_im'][:]

# ==========================================
# 3. 寻找靠近 Gamma 点的极小位移 q 点
# ==========================================
q_index = 1
q_vec = q_vectors[q_index]
q_dir = q_vec / np.linalg.norm(q_vec)  # 归一化为单位方向向量

print(f"📍 分析的 q 点坐标: {q_vec}")
print(f"📐 波矢(q)传播方向: {q_dir}\n")

freqs = frequencies[q_index]
eigenvectors = eig_re[q_index] + 1j * eig_im[q_index] 
eigenvectors = eigenvectors.reshape(num_modes, num_atoms, 3)

# ==========================================
# 4. 分别判定 声学支 (Acoustic) 和 光学支 (Optical)
# ==========================================
print(f"{'Mode':<6} | {'Freq (THz)':<12} | {'Projection':<12} | {'Type':<18}")
print("-" * 55)

for mode in range(num_modes):
    freq = freqs[mode]
    eig_j = eigenvectors[mode]
    
    # ----------------------------------------------------
    # A. 声学支判定 (前3条支) -> 使用整体晶格位移方向
    # ----------------------------------------------------
    if mode < 3:
        # 声学支的特征是所有原子往同一个方向跑，计算平均位移矢量
        u_avg = np.sum(eig_j, axis=0) 
        u_vector_mag = np.linalg.norm(u_avg)
        
        if u_vector_mag < 1e-5:
            ratio = 0.0
        else:
            u_parallel_val = np.abs(np.dot(u_avg, q_dir))
            ratio = u_parallel_val / u_vector_mag
            
        proj_str = f"{ratio:.4f}"
        
        if ratio > 0.85:
            mode_type = "LA (纵向声学)"
        elif ratio < 0.15:
            mode_type = "TA (横向声学)"
        else:
            mode_type = "Mixed Acoustic"
            
    # ----------------------------------------------------
    # B. 光学支判定 (后27条支) -> 使用宏观偶极矩 (Z* x 位移)
    # ----------------------------------------------------
    else:
        P_j = np.zeros(3, dtype=complex)
        for kappa in range(num_atoms):
            p_kappa = np.dot(Z_star[kappa], eig_j[kappa])
            P_j += p_kappa
            
        P_vector_mag = np.linalg.norm(P_j)
        
        if P_vector_mag < 1e-3:
            proj_str = "N/A"
            mode_type = "Silent / Raman"
        else:
            P_parallel_val = np.abs(np.dot(P_j, q_dir))
            ratio = P_parallel_val / P_vector_mag
            proj_str = f"{ratio:.4f}"
            
            if ratio > 0.85:
                mode_type = "LO (纵向光学)"
            elif ratio < 0.15:
                mode_type = "TO (横向光学)"
            else:
                mode_type = "Mixed Optical"

    print(f"{mode+1:<6d} | {freq:<12.4f} | {proj_str:<12} | {mode_type:<18}")

print("-" * 55)