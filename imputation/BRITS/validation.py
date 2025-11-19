import pandas as pd
import numpy as np
import torch

from imputation.BRITS_2D import BRITS
from data_preprocessing.pre_processor import DataPreprocessor
from data_postprocessing.post_processor import DataPostprocessor

if __name__ == "__main__":
    ###################################################
    # 1) 데이터 전처리 ###################################
    ###################################################
    pre = DataPreprocessor(
        filt_file="dataset/sample_missing_trajs.xlsx"
    )
    
    pre.data2chunk()
    pre.save(reshaped_path="dataset/sample_missing_trajs_reshaped_for_BRITS.xlsx")

    # NOTE: 여기 경로/파일명은 네 환경에 맞게 조정
    filename_in = "dataset/sample_missing_trajs_reshaped_for_BRITS.xlsx"
    excel_file = pd.ExcelFile(filename_in)

    ###################################################
    # 2) Imputation (학습) ##############################
    ###################################################
    # 2)-1 모든 시트 읽어서 dict에 저장 (인덱스/컬럼 보존)
    dfs = {}
    for sheet in excel_file.sheet_names:
        df = pd.read_excel(filename_in, sheet_name=sheet, header=0, index_col=0)
        df = df.T  # (seq_len, features)
        dfs[sheet] = df.astype(float)

    # 2)-2 훈련용 배열 하나로 합치기: shape = (n_patients, seq_len, input_size)
    data_list = [df.values for df in dfs.values()]
    X_all = np.stack(data_list, axis=0)   # (n_patients, seq_len, n_features)
    print("X_all shape:", X_all.shape)

    # 2)-3 BRITS 모델 생성 & 전체 환자 데이터로 학습
    n_features = X_all.shape[2]
    hidden_size = 64
    num_layers = 4
    dropout = 0.2

    model = BRITS(input_size=n_features,
                  hidden_size=hidden_size,
                  num_layers=num_layers,
                  dropout=dropout)
    print("Training device:", model.device)
    model.fit(X_all, num_epochs=20000, lr=5e-3)

    ###################################################
    # 2)-4 Masked RMSE 평가 (BRITS 논문 방식: 10% 마스킹)
    ###################################################
    # 아이디어:
    # - 원래 관측된 값 중 10%를 랜덤으로 NaN으로 가림 (fake missing)
    # - 그걸 BRITS로 impute
    # - 가렸던 위치(eval_mask=True)에 대해서만 RMSE 계산

    mask_ratio = 0.10  # 10% masking
    rng = np.random.default_rng(42)  # 재현성

    # 원본 데이터 (GT)
    X_orig = X_all.copy()                          # (N, T, D)
    observed_mask = ~np.isnan(X_orig)             # True = 원래 관측값

    # 관측값 중 일부를 랜덤 선택해서 10%만 마스킹
    random_vals = rng.random(size=X_orig.shape)
    eval_mask = (random_vals < mask_ratio) & observed_mask

    # 평가용 입력: eval_mask 위치를 NaN으로 가린 버전
    X_eval = X_orig.copy()
    X_eval[eval_mask] = np.nan

    # BRITS로 imputation
    X_hat = np.zeros_like(X_orig)
    sheet_names = list(dfs.keys())

    for i, sheet in enumerate(sheet_names):
        df_template = dfs[sheet]  # 인덱스/컬럼 틀
        # i번째 환자의 마스킹된 데이터를 DataFrame으로 생성
        df_masked = pd.DataFrame(
            X_eval[i],
            index=df_template.index,
            columns=df_template.columns
        )
        # 이미 학습된 모델로 imputation
        imputed_arr = model.transform(df_masked)   # (1, seq_len, n_features)
        X_hat[i] = imputed_arr[0]

    # === RMSE 계산: 오직 eval_mask=True인 위치에서만 ===
    sq_error = (X_hat - X_orig) ** 2
    masked_sq_error = sq_error[eval_mask]

    rmse_global = np.sqrt(np.nanmean(masked_sq_error))
    print(f"[BRITS Masked RMSE] masked ratio = {mask_ratio*100:.1f}% "
          f"/ Global RMSE = {rmse_global:.4f}")

    
    ##################################################
    # 2)-5 Baseline: Mean Imputation RMSE (같은 mask 사용)
    ###################################################
    # feature별 global mean을 이용해서 모든 결측(원래 + 가린 부분)을 채우는 baseline
    # mean은 X_orig(원본, masking 전)에서 계산해야 함
    feature_means = np.nanmean(X_orig, axis=(0, 1))   # shape = (n_features,)

    # X_eval_mean: X_eval에서 NaN인 부분을 feature mean으로 채운 배열
    X_hat_mean = X_eval.copy()
    for f_idx in range(n_features):
        mean_val = feature_means[f_idx]
        nan_mask_f = np.isnan(X_hat_mean[:, :, f_idx])
        X_hat_mean[:, :, f_idx][nan_mask_f] = mean_val

    # === Mean Imputation RMSE: 역시 eval_mask 위치에서만 ===
    sq_error_mean = (X_hat_mean - X_orig) ** 2
    masked_sq_error_mean = sq_error_mean[eval_mask]

    rmse_global_mean = np.sqrt(np.nanmean(masked_sq_error_mean))
    print(f"[Mean Imputation Masked RMSE] masked ratio = {mask_ratio*100:.1f}% "
          f"/ Global RMSE = {rmse_global_mean:.4f}")
