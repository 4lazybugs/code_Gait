import numpy as np
import pandas as pd

class DataPostprocessor:
    def __init__(self, orig_file, imputed_file):
        self.orig_file = orig_file
        self.imputed_file = imputed_file
        self.orig_cols = None
        self.chunk_week_labels = None

    def data2chunk(self):
        # 1) 원본 컬럼 이름, 주차 인덱스(‘name’)를 가져오기
        orig = pd.read_excel(self.orig_file, engine='openpyxl', sheet_name='Sheet1', header=0)
        orig = orig.rename(columns={'Unnamed: 0': 'name'})
        orig_names = orig['name'].tolist()
        self.orig_cols = orig.drop('name', axis=1).columns.tolist()
        chunk_size = 8
        self.chunk_week_labels = [
            orig_names[i:i+chunk_size]
            for i in range(0, len(orig_names), chunk_size)
        ]

    def reconst_save(self, output_path):
        # 2) imputed_output.xlsx 읽어서 sheet별 복원 (PNUM_week 형태의 인덱스 보존)
        xls = pd.ExcelFile(self.imputed_file, engine='openpyxl')
        reconstructed_chunks = []
        for sheet in xls.sheet_names:
            df_r = pd.read_excel(
                self.imputed_file,
                sheet_name=sheet,
                header=0,
                index_col=0,
                engine='openpyxl'
            )
            df_r = df_r.T
            idx = df_r.index.to_series().str.split('_', expand=True)
            joints = idx[0]
            weeks = idx[1]
            unique_weeks = weeks.unique().tolist()
            rows = []
            for w in unique_weeks:
                hip   = df_r.loc[(joints=='Hip')  & (weeks==w)].values.flatten()
                knee  = df_r.loc[(joints=='Knee') & (weeks==w)].values.flatten()
                ankle = df_r.loc[(joints=='Ankle') & (weeks==w)].values.flatten()
        
                # 반씩 쪼개기
                mid = len(hip) // 2

                ang_row  = np.concatenate([hip[:mid],  knee[:mid],  ankle[:mid]],  axis=0)
                avel_row = np.concatenate([hip[mid:],  knee[mid:],  ankle[mid:]],  axis=0)

                combined = np.concatenate([ang_row, avel_row], axis=0)  # (300*2=600,) ← 이게 핵심
                rows.append(combined)
        
            df_chunk = pd.DataFrame(
                rows,
                index=[f"{sheet}_{w}" for w in unique_weeks],
                columns=[i for i in range(len(self.orig_cols))]
            )
            reconstructed_chunks.append(df_chunk)

        df_reconstructed = pd.concat(reconstructed_chunks, axis=0)
        


        with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
            df_reconstructed.to_excel(writer, sheet_name="Sheet1", index=True)
        print(f"후처리 완료: {output_path} 파일이 저장되었습니다.")