#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Oct  4 13:36:23 2024

@author: howard
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Feb 28 16:38:04 2024

@author: gmkim
"""
from torch.masked import masked_tensor, as_masked_tensor
import warnings
import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from tslearn.preprocessing import TimeSeriesScalerMeanVariance
import torch
from torch.utils.data import Dataset, DataLoader, random_split


class CustomDataset(Dataset):
    def __init__(self, time_series, labels, mask):
        self.time_series = time_series
        self.labels = labels
        self.mask = mask
        print(f"Time series shape: {self.time_series.shape}")
        print(f"Mask shape: {self.mask.shape}")

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        # time_series = self.time_series[idx]
        # label = self.labels[idx]
        # mask = self.mask[idx]
        unique_values = torch.unique(self.mask[idx])
        # print(f"Unique values in mask for index {idx}: {unique_values}")
        return self.time_series[idx], self.labels[idx], self.mask[idx]
    

def get_long_loader(args):
    # 데이터 로드
    if args.mode == 'sample':
        dataset_dir = "../dataset/sample_trajs.xlsx"
        df_total = pd.read_excel(dataset_dir, engine='openpyxl', sheet_name='Sheet1', header=0)
        df_angle_2 = df_total.rename(columns={'Unnamed: 0':'name'})
        df_total = df_total.drop('Unnamed: 0', axis=1)
    
    else:
        raw_ang = "../../trajs/raw/masking_total_data_intp.xlsx"
        raw_avel = "../../trajs/raw/masking_total_avel_intp.xlsx"
        ang = raw_ang
        avel = raw_avel

        filename_angle = ang
        df_angle = pd.read_excel(filename_angle, engine='openpyxl', sheet_name='Sheet1', header=0)
        df_angle_2 = df_angle.rename(columns={'Unnamed: 0':'name'})
        df_angle = df_angle.drop('Unnamed: 0', axis=1)
        filename_vel = avel
        df_vel = pd.read_excel(filename_vel, engine='openpyxl', sheet_name='Sheet1', header=0)
        df_vel = df_vel.drop('Unnamed: 0', axis=1)
        df_total = pd.concat([df_angle, df_vel], axis=1)
        #df_total = df_angle

    # 결측치를 특정 값으로 대체 및 마스크 생성
    df_total = df_total.fillna(999)  # NaN을 999로 대체
    tensor_data = torch.tensor(df_total.values, dtype=torch.float)

    X_scaled = TimeSeriesScalerMeanVariance().fit_transform(tensor_data.cpu().numpy())
    print(tensor_data)
    print("df_angle_2")
    print(df_angle_2)
    print("X_scaled")
    print(X_scaled)
    # 데이터 구조 조정
    df_angle_re = pd.DataFrame()
    array_lst = []

    for i in range(int(X_scaled.shape[0] / 8)):
        X_new = X_scaled[8 * i:8 * i + 8]
        X_newt = X_new.transpose()
        array_lst.append(X_newt)
        
        df_angle_target = df_angle_2.iloc[8 * i]
        df_angle_re = pd.concat([df_angle_re, df_angle_target], axis=1)
    print("df_angle_target")
    print(df_angle_target)
    df_angle_re = df_angle_re.transpose()
    df_angle_re = df_angle_re.reset_index(drop=True)
    df_angle_re['name'] = df_angle_re['name'].str.split('_').str[0]

    X_re = np.concatenate(array_lst, axis=0)
    X_re = np.transpose(X_re, (0, 2, 1))

    # 레이블 생성 및 데이터셋 생성
    shape = X_re.shape
    y = np.arange(1, shape[0] + 1)
    y = LabelEncoder().fit_transform(y)
    assert y.min() == 0

    # 마스크도 동일한 형식으로 준비
    # mask = np.repeat(mask.cpu().numpy(), repeats=8, axis=0)
    # mask = mask[:, None, :]  # 차원 맞추기
    # 마스크도 동일한 형식으로 준비
    # mask = mask.repeat_interleave(8, dim=0)  # 마스크를 8배 복제하여 데이터의 행과 일치시킴
    # mask = mask[:, None, :]  # 차원 맞추기 (배치, 채널, 시계열 길이)
    # mask = mask.to(dtype=torch.float)  # 이미 텐서 형태이므로, float 타입으로 유지
    mask = np.where(X_re != 0, 1, 0).astype(float)
    mask = torch.tensor(mask, dtype=torch.float)  # 텐서로 변환
    
    # 데이터셋 생성 시 마스크 추가
    trainset = CustomDataset(torch.tensor(X_re, dtype=torch.float), y, mask)
    # trainset = CustomDataset(X_re, y, mask)
    print(trainset)
    # 데이터프레임 결합
    data_y = pd.DataFrame(y, columns=['label'])
    data_y = pd.concat([df_angle_re['name'], data_y], axis=1)

    return trainset, X_re, data_y