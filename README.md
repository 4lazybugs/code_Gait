# 프로젝트 구조 및 실행 방법

## 1. clustering_DTC
기존 DTC 모델을 기반으로 한 **Deep Temporal Clustering for Recovery Pattern**.

### 📂 파일 구조
- **load_dataset.py**  
  └ dataset에 있는 파일을 masking 및 전처리하여 로드
- **optuna_bss.py**  
  └ 클러스터링 메인 실행 코드 (Optuna 기반)
- **config.py**  
  └ mode, n_trials 등 파라미터 설정 파일
- **utils.py**  
  └ 기타 보조 함수 모음

---

## 2. visualize
dataset에 있는 gait trajectory를 시각화하는 모듈.

### 📂 파일 구조
- **patient_data.py**  
  └ clustering_DTC/config.py와 비슷한 역할의 설정 로더
- **save_figs.py**  
  └ 시각화 메인 코드로, 그림 파일 저장 기능 포함

---

## ⚠️ 주의 사항
> 아래의 **모든 명령어는 반드시 `README.md` 파일이 위치한 디렉터리(Working Directory)**  
>에서 실행해야 한다.

---

# 🚀 실행 방법
## ▶️ 가상환경(python=3.8.18) 설치 후 라이브러리 설치
pip install -r requirements.txt
## ▶️ Clustering 실행
python clustering_DTC/optuna_bss.py
## ▶️ Visualization 실행
python visualize/save_figs.py
