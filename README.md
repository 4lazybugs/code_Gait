## clustering_DTC
- 기존의 DTC 모델을 이용한 deep clustering 모델
### 파일 구조
- load_dataset.py : dataset에 있는 파일을 masking및 적절히 로드해줌
- optuna_bss.py : clustering 메인 코드
- config.py : 각종 파라미터값 로딩 ex) mode, n_trials
- utils.py : 기타 함수

## visualize
- dataset에 있는 trajectory의 시각화
### 파일 구조
- patient_data.py : clstering_DTC/config.py와 비슷한 용도
- save_figs.py : 메인 코드, 시각화한 그림 파일 저장
