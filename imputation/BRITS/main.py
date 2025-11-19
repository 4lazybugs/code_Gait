import pandas as pd
import numpy as np
from imputation.BRITS_2D import BRITS
from data_preprocessing.pre_processor import DataPreprocessor
from data_postprocessing.post_processor import DataPostprocessor
import torch

if __name__ == "__main__":
    ###################################################
    # 1) 데이터 전처리 ###################################
    ###################################################
    pre = DataPreprocessor(
        filt_file="dataset/sample_missing_trajs.xlsx"
    )
    
    pre.data2chunk()
    pre.save(reshaped_path="dataset/sample_missing_trajs_reshaped_for_BRITS.xlsx")

    filename_in = "dataset/sample_missing_trajs_reshaped_for_BRITS.xlsx"
    excel_file = pd.ExcelFile(filename_in)

    ###################################################
    # 2) Imputation ###################################
    ###################################################
    # 2)-1 모든 시트 읽어서 dict에 저장 (인덱스/컬럼 보존)
    dfs = {}
    for sheet in excel_file.sheet_names:
        df = pd.read_excel(filename_in, sheet_name=sheet, header=0, index_col=0)
        df = df.T
        dfs[sheet] = df.astype(float)

    # 2)-2 훈련용 배열 하나로 합치기: shape = (n_patients, seq_len, input_size)
    data_list = [df.values for df in dfs.values()]
    X_all = np.stack(data_list, axis=0)

    # 2)-3 BRITS 모델 생성 & 전체 환자 데이터로 학습
    n_features = X_all.shape[2]
    model = BRITS(input_size=n_features, hidden_size=64, num_layers=4, dropout=0.2)
    print("Training device:", model.device)
    model.fit(X_all, num_epochs=20000, lr=5e-3)


    # 2)-4 학습된 모델로 환자별 imputation
    all_imputed = {}
    for sheet, df in dfs.items():
        imputed_arr = model.transform(df)    # 결과 shape = (1, seq_len, input_size)
        # 원래 인덱스/컬럼 복원
        df_imp = pd.DataFrame(imputed_arr[0], index=df.index, columns=df.columns)
        all_imputed[sheet] = df_imp

    # 2)-5 하나의 엑셀 파일에 시트별로 저장 (인덱스/컬럼 보존)
    imputed_output = "dataset/imputed_BRITS.xlsx"
    with pd.ExcelWriter(imputed_output, engine="openpyxl") as writer:
        for sheet, df_out in all_imputed.items():
            df_out.to_excel(writer, sheet_name=sheet, index=True)

    print(f"{imputed_output} 파일이 저장되었습니다.")
    print(X_all.shape)  # (n_patients, seq_len, input_size)

    ###################################################
    # 3) 데이터 후처리 ###################################
    ###################################################
    orig_file = "dataset/sample_missing_trajs.xlsx"
    imputed_file = "dataset/imputed_BRITS.xlsx"

    post = DataPostprocessor(
        orig_file= orig_file,
        imputed_file= imputed_file
    )

    #원본 정보 로딩 (chunk 정보 등)
    post.data2chunk()

    #imputed 파일 복원 및 저장
    post.reconst_save(output_path="dataset/imputed_BRITS_postprocessed.xlsx")
