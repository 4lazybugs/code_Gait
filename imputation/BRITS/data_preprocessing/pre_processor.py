import pandas as pd
import numpy as np

class DataPreprocessor:
    def __init__(self, filt_file):
        self.filt_file = filt_file
        self.reshaped_df = None
        self.splits = None
        self.patient_ids = None

    def data2chunk(self):
        # 1. Load and chunk
        df = pd.read_excel(self.filt_file, engine='openpyxl', sheet_name='Sheet1', header=0)
        df_named = df.rename(columns={'Unnamed: 0': 'name'})
        df = df.drop('Unnamed: 0', axis=1)
        chunks = [
            df.iloc[i : i + 8]
                .set_index(df_named.iloc[i : i + 8]['name'])
                .rename_axis(None)
            for i in range(0, len(df), 8)
        ]
        # 2. Reshape
        reshaped_list = []
        for chunk in chunks:
            for week_idx in range(len(chunk)):
                orig_label = chunk.index[week_idx]

                hip_col_idx = np.r_[0:100, 300:400]  
                knee_col_idx = np.r_[100:200, 400:500]  
                ankle_col_idx = np.r_[200:300, 500:600]  

                Hip   = chunk.iloc[week_idx,   hip_col_idx]
                Knee  = chunk.iloc[week_idx,  knee_col_idx]
                Ankle = chunk.iloc[week_idx,  ankle_col_idx]
                df2 = pd.DataFrame(
                    [Hip.values, Knee.values, Ankle.values],
                    index=[
                        f"Hip_{orig_label}",
                        f"Knee_{orig_label}",
                        f"Ankle_{orig_label}",
                    ],
                    columns=Hip.index
                )
                reshaped_list.append(df2)
        self.reshaped_df = pd.concat(reshaped_list, axis=0)
        idx_series = self.reshaped_df.index.to_series()
        self.splits = idx_series.str.split('_', expand=True)
        self.patient_ids = self.splits[1].unique()

    def save(self, reshaped_path):
        # 3. Save by patient
        with pd.ExcelWriter(reshaped_path, engine='openpyxl') as writer:
            for pid in self.patient_ids:
                mask = self.splits[1] == pid
                df_pid = self.reshaped_df.loc[mask].copy()
                df_pid.index = df_pid.index.to_series().str.replace(r'^(.*)_[^_]+_(.*)$', r'\1_\2', regex=True)
                df_pid.to_excel(writer, sheet_name=pid)
        print(f"{reshaped_path} 파일이 저장되었습니다.")