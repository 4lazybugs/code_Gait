import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from itertools import cycle
import matplotlib
matplotlib.use('Agg')  # 비GUI 백엔드 사용 (Qt 버전 충돌 방지)
import os
from patient_data import patient_num, idx2week

def load_and_chunk_excel(filepath):
    df = pd.read_excel(filepath, engine='openpyxl', header=0, index_col=0)
    
    chunks = [
        df.iloc[i : i + 8]
        for i in range(0, len(df), 8)
    ]
    return chunks

if __name__ == "__main__":
    target = "dataset/sample_trajs.xlsx"
    chunks = load_and_chunk_excel(target)

    # 평균 및 표준편차 불러오기
mean_hip_ang   = pd.read_excel('dataset/ref_ang.xlsx', sheet_name='mean_hip').values.flatten()
std_hip_ang    = pd.read_excel('dataset/ref_ang.xlsx', sheet_name='std_hip').values.flatten()
mean_knee_ang  = pd.read_excel('dataset/ref_ang.xlsx', sheet_name='mean_knee').values.flatten()
std_knee_ang   = pd.read_excel('dataset/ref_ang.xlsx', sheet_name='std_knee').values.flatten()
mean_ankle_ang = pd.read_excel('dataset/ref_ang.xlsx', sheet_name='mean_ankle').values.flatten()
std_ankle_ang  = pd.read_excel('dataset/ref_ang.xlsx', sheet_name='std_ankle').values.flatten()

mean_hip_avel   = pd.read_excel('dataset/ref_avel.xlsx', sheet_name='mean_hip_velocity').values.flatten()
mean_knee_avel    = pd.read_excel('dataset/ref_avel.xlsx', sheet_name='mean_knee_velocity').values.flatten()
mean_ankle_avel  = pd.read_excel('dataset/ref_avel.xlsx', sheet_name='mean_ankle_velocity').values.flatten()

# 전역 데이터
mean_full_ang = {'Hip': mean_hip_ang, 'Knee': mean_knee_ang, 'Ankle': mean_ankle_ang}
mean_full_avel = {'Hip': mean_hip_avel, 'Knee': mean_knee_avel, 'Ankle': mean_ankle_avel}
std_full_ang  = {'Hip': std_hip_ang,  'Knee': std_knee_ang,  'Ankle': std_ankle_ang}
mean_idx  = np.linspace(0, 100, mean_hip_ang.size, endpoint=False)

row_idxs = list(range(0,8))
joint_list = ['Hip', 'Knee', 'Ankle']

patient_num = [f"patient{n}" for n in patient_num]+ [f"{k:02d}_{n}" for k in range(1, 6) for n in patient_num]
patient_dic = {num: idx for idx, num in enumerate(patient_num)}

# 3) 각 chunk 순회
for pid, chunk in zip(patient_num, chunks):
    for joint in joint_list:
        fig, ax = plt.subplots(figsize=(10, 6))
        drew = False

        # 평균 및 표준편차 플롯
        ax.plot(mean_idx, mean_full_ang[joint], '--k', lw=2, label='mean angle')
        #ax.plot(mean_idx, 10*mean_full_avel[joint], '--k', lw=2, label='mean angle')
        
        ax.fill_between(
            mean_idx,
            mean_full_ang[joint] - 2 * std_full_ang[joint],
            mean_full_ang[joint] + 2 * std_full_ang[joint],
            color='gray', alpha=0.3, label='±2 SD'
        )
        
        

        colors = cycle(plt.rcParams['axes.prop_cycle'].by_key()['color'])
        chunk_row_idxs = list(range(chunk.shape[0]))

        for p_week_idx in chunk_row_idxs:
            if joint == 'Hip':
                target_traj = chunk.iloc[p_week_idx].values[0:100]
                #target_traj = chunk.iloc[p_week_idx].values[300:400]
            elif joint == 'Knee':
                target_traj = chunk.iloc[p_week_idx].values[100:200]
                #target_traj = chunk.iloc[p_week_idx].values[400:500]
            else:  # Ankle
                target_traj = chunk.iloc[p_week_idx].values[200:300]
                #target_traj = chunk.iloc[p_week_idx].values[500:600]

            color = next(colors)
            p_week = idx2week[p_week_idx]
            ax.plot(target_traj, '-', lw=2, color=color,
                    label=f'{pid}_week_{p_week:02d}')

            drew = True

        if not drew:
            plt.close(fig)
            continue

        ax.set_title(f'<Sample {pid} – {joint}>')
        ax.set_xlabel('Sample')
        ax.set_ylabel('Angle')
        ax.grid(True)
        ax.legend()
        plt.tight_layout()

        base = 'visualize/saved_figs_sample'
        os.makedirs(base, exist_ok=True)
        save_path = os.path.join(base, f'sample_{pid}_{joint}.png')
        plt.savefig(save_path, dpi=300)
