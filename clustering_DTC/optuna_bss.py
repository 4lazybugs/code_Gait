#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Modified on Wed Nov 19 2025

@author: jwkim
"""
import optuna
import pickle
import random
from random import randint
import itertools as it
import numpy as np
import math
import pandas as pd
import torch
import torch.backends.cudnn as cudnn
import torch.nn as nn
import matplotlib
matplotlib.use('Agg')  # 비GUI 백엔드 사용 (Qt 버전 충돌 방지)
import matplotlib.pyplot as plt
import seaborn as sns
import os
import time
import gc
from torch.utils.data import DataLoader
from config import get_arguments
from models_dtc import ClusterNet, TAE
from load_dataset import get_long_loader
from sklearn.metrics import silhouette_score, silhouette_samples
from sklearn.cluster import DBSCAN, KMeans, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import davies_bouldin_score, calinski_harabasz_score

# CUDA 메모리 관리 설정
if torch.cuda.is_available():
    # CUDA 메모리 할당자 설정
    torch.cuda.empty_cache()
    # 메모리 단편화 방지
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:128'
    # CUDA 디버깅 비활성화
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def fix_seed(SEED):
    random.seed(SEED)
    np.random.seed(SEED)
    os.environ["PYTHONHASHSEED"] = str(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def save_results_to_excel(results, filename):
    df = pd.DataFrame(results)
    df.to_excel(filename, index=False)
    print(f"Results saved to {filename}")

def visualize_combined_learning_curves(ae_losses, clustering_losses, n_clusters, filename):
    """전체 학습 과정(TAE + Clustering)의 손실을 하나의 그래프로 시각화"""
    plt.figure(figsize=(12, 6))
    
    # TAE와 Clustering 손실을 하나의 그래프에 표시
    total_epochs = len(ae_losses) + len(clustering_losses)
    x_tae = np.arange(len(ae_losses))
    x_clustering = np.arange(len(ae_losses), total_epochs)
    # TAE 손실
    plt.plot(x_tae, ae_losses, 'b-', label='TAE Loss', alpha=0.7)
    
    # Clustering 손실
    plt.plot(x_clustering, clustering_losses, 'r-', label='Clustering Loss', alpha=0.7)
    
    # 전체 손실 (TAE + Clustering)
    combined_losses = np.concatenate([ae_losses, clustering_losses])
    plt.plot(np.arange(total_epochs), combined_losses, 'g--', label='Total Loss', alpha=0.5)
    
    # 구분선 추가
    plt.axvline(x=len(ae_losses)-1, color='gray', linestyle='--', alpha=0.5)
    plt.text(len(ae_losses)-1, plt.ylim()[1], 'TAE → Clustering', 
             rotation=90, verticalalignment='top')
    
    plt.title(f'Combined Learning Curve (n_clusters={n_clusters})')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # y축을 0부터 시작하도록 설정
    plt.ylim(bottom=0)
    
    plt.tight_layout()
    os.makedirs("clustering_DTC/results/combined_learning_curves", exist_ok=True)
    plt.savefig(f"clustering_DTC/results/combined_learning_curves/{filename}", dpi=300)
    plt.close()

def visualize_learning_curves(ae_losses, clustering_losses, n_clusters, filename):
    """오토엔코더와 클러스터링의 러닝 커브를 시각화"""
    plt.figure(figsize=(15, 6))
    
    # 오토엔코더 러닝 커브
    plt.subplot(1, 2, 1)
    plt.plot(ae_losses, 'b-', label='Autoencoder Loss')
    plt.title(f'Autoencoder Learning Curve (n_clusters={n_clusters})')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    
    # 클러스터링 러닝 커브
    plt.subplot(1, 2, 2)
    plt.plot(clustering_losses, 'r-', label='Total Loss')
    plt.title(f'Clustering Learning Curve (n_clusters={n_clusters})')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    os.makedirs("clustering_DTC/results/learning_curves", exist_ok=True)
    plt.savefig(f"clustering_DTC/results/learning_curves/{filename}", dpi=300)
    plt.close()

def normalized_entropy_and_p(cluster_counts, eps=1e-12):
    """정규화 엔트로피(0~1)와 클러스터 비율 p_k를 함께 반환"""
    counts = np.asarray(cluster_counts, dtype=np.float64)
    K = len(counts)
    N = counts.sum()
    if N <= 0:
        return 0.0, np.zeros(K, dtype=np.float64)
    p = counts / N
    H = -np.sum(p * np.log(p + eps))
    H_norm = H / (np.log(K) + eps)
    return float(H_norm), p

def pretrain_autoencoder(args, lr_ae, epochs_ae, pool, trainloader, verbose=True):
    all_pretrain_loss = []
    print("Pretraining autoencoder... \n")

    tae = TAE(args, pool).to(args.device)
    mse_loss = nn.MSELoss(reduction='none')  # 인스턴스 재사용
    optimizer = torch.optim.Adam(tae.parameters(), lr=lr_ae)
    tae.train()

    for epoch in range(epochs_ae):
        all_loss = 0
        for batch_idx, (inputs, _, mask) in enumerate(trainloader):
            inputs = inputs.type(torch.FloatTensor).to(args.device)
            mask = mask.to(args.device)
  
            optimizer.zero_grad()
            _, x_reconstr = tae(inputs)
         
            mse_elt = mse_loss(inputs.squeeze(1), x_reconstr)  # [B, L] 형태 가정
            mse_elt = mse_elt * mask.float()                   # 결측 무시
            denom = mask.float().sum().clamp(min=1)            # 0으로 나누기 방지
            loss_mse = mse_elt.sum() / denom

            loss_mse.backward()
            all_loss += loss_mse.item()
            optimizer.step()

        epoch_loss = all_loss / (batch_idx + 1)
        all_pretrain_loss.append(epoch_loss)
        
        if verbose:
            print(f"Pretraining AE | epoch {epoch} | loss: {epoch_loss:.6f}")

    print("Ending pretraining autoencoder. \n")
    
    # trial별로 고유한 파일명 생성
    import uuid
    trial_id = str(uuid.uuid4())[:8]
    weights_path = f"clustering_DTC/results/models_weights/autoencoder_weights_{trial_id}.pth"
    
    # 디렉토리가 없으면 생성
    os.makedirs("clustering_DTC/results/models_weights", exist_ok=True)
    
    # 안전한 파일 저장
    try:
        torch.save(tae.state_dict(), weights_path)
        print(f"Autoencoder weights saved to {weights_path}")
    except Exception as e:
        print(f"Error saving autoencoder weights: {e}")
        # 메모리에서 직접 반환하되, weights_path는 None으로 하여 반환값 개수를 동일하게 유지
        return all_pretrain_loss, tae, None

    return all_pretrain_loss, tae, weights_path

def visualize_pca(data, labels, title, filename):
    pca = PCA(n_components=2)
    reduced_data = pca.fit_transform(data)
    df = pd.DataFrame(reduced_data, columns=["PC1", "PC2"])
    df["Cluster"] = labels

    plt.figure(figsize=(10, 8))
    sns.scatterplot(
        data=df, x="PC1", y="PC2", hue="Cluster", palette="tab10", s=50, alpha=0.8
    )
    plt.title(title)
    os.makedirs("clustering_DTC/results/pca", exist_ok=True)
    plt.savefig(f"clustering_DTC/results/pca/{filename}", dpi=300)
    print(f"PCA visualization saved to {filename}")
    plt.close()

def visualize_tsne(data, labels, title, filename, perplexity=30, n_iter=1000):
    print(f"Performing t-SNE dimensionality reduction for {title}...")
    tsne = TSNE(n_components=2, perplexity=perplexity, n_iter=n_iter, random_state=42)
    reduced_data = tsne.fit_transform(data)
    
    df = pd.DataFrame(reduced_data, columns=["t-SNE1", "t-SNE2"])
    df["Cluster"] = labels

    plt.figure(figsize=(10, 8))
    sns.scatterplot(
        data=df, x="t-SNE1", y="t-SNE2", hue="Cluster", palette="tab10", s=50, alpha=0.8
    )
    plt.title(title)
    os.makedirs("clustering_DTC/results/t-sne", exist_ok=True)
    plt.savefig(f"clustering_DTC/results/t-sne/{filename}", dpi=300)
    print(f"t-SNE visualization saved to {filename}")
    plt.close()

def compute_similarity(z, centroids):
    return torch.cdist(z, centroids, p=2)  # Example: Euclidean distance

# Define KL loss function with numerical stability
def kl_loss_function(input, pred):
    eps = 1e-8
    P_safe = (input + eps).clamp(max=1.0)
    Q_safe = (pred + eps).clamp(max=1.0)
    out = P_safe * torch.log(P_safe / Q_safe)
    return torch.mean(torch.sum(out, dim=1))

# Define ClusterNet training

# Define ClusterNet training
def train_clusternet(epoch, args, model, optimizer_clu, trainloader, verbose=True):
    model.train()
    train_loss = 0
    kl_loss_sum = 0
    mse_loss_sum = 0
    all_preds, all_gt, all_z = [], [], []
    
    mse_loss = nn.MSELoss(reduction='none')  # 인스턴스 재사용

    for batch_idx, (inputs, labels, mask) in enumerate(trainloader):
        inputs, labels, mask = (
            inputs.type(torch.FloatTensor).to(args.device),
            labels.to(args.device),
            mask.to(args.device)
        )

        optimizer_clu.zero_grad()
        z, x_reconstr, Q, P = model(inputs)

        mse_elt = mse_loss(inputs.squeeze(1), x_reconstr)
        mse_elt = mse_elt * mask.float()
        denom = mask.float().sum().clamp(min=1)
        loss_mse = mse_elt.sum() / denom

        loss_kl = kl_loss_function(P, Q)

        total_loss = loss_mse + loss_kl
        total_loss.backward()
        optimizer_clu.step()

        preds = torch.max(Q, dim=1)[1]
        all_preds.append(preds.cpu().detach())
        all_z.append(z.cpu().detach())
        all_gt.append(labels.cpu().detach())
        train_loss += total_loss.item()
        kl_loss_sum += loss_kl.item()
        mse_loss_sum += loss_mse.item()

    if verbose:
        print(
            "Train : For epoch ",
            epoch + 1,
            " Loss is : %.5f" % (train_loss / (batch_idx + 1)),
        )

    all_gt = torch.cat(all_gt, dim=0).numpy()
    all_preds = torch.cat(all_preds, dim=0).numpy()
    all_z = torch.cat(all_z, dim=0).numpy()

    return (
        train_loss / (batch_idx + 1),
        all_gt,
        all_preds,
        kl_loss_sum / (batch_idx + 1),
        mse_loss_sum / (batch_idx + 1),
        all_z,
    )

def get_hyperparameter_ranges(n_clusters):
    """각 n_clusters에 따른 하이퍼파라미터 범위 설정"""
    ranges = {
        3: {
            "batch_size_options": [168],
            "lr_ae": (5e-3, 1e-2),
            "lr_cluster": (1e-4, 5e-3),
            "max_epochs_ae": (150, 150),
            "max_epochs_clu": (100, 100),
            "pool": [6,8,10]
        },
        4: {
            "batch_size_options": [168],
            "lr_ae": (5e-3, 1e-2),
            "lr_cluster": (1e-4, 5e-3),
            "max_epochs_ae": (150, 150),
            "max_epochs_clu": (100, 100),
            "pool": [6,8,10]
        },
        5: {
            "batch_size_options": [168],
            "lr_ae": (5e-3, 1e-2),
            "lr_cluster": (5e-4, 5e-3),
            "max_epochs_ae": (150, 150),
            "max_epochs_clu": (100, 100),
            "pool": [4,6,8]
        },
        6: {
            "batch_size_options": [168],
            "lr_ae": (5e-3, 1e-2),
            "lr_cluster": (5e-4, 5e-3),
            "max_epochs_ae": (150, 150),
            "max_epochs_clu": (100, 100),
            "pool": [2,4,6]
        },
        7: {
            "batch_size_options": [168],
            "lr_ae": (1e-3, 5e-2),
            "lr_cluster": (5e-4, 1e-3),
            "max_epochs_ae": (150, 150),
            "max_epochs_clu": (100, 100),
            "pool": [2,4,6]
        },
        8: {
            "batch_size_options": [168],
            "lr_ae": (1e-3, 5e-2),
            "lr_cluster": (5e-4, 1e-3),
            "max_epochs_ae": (150, 150),
            "max_epochs_clu": (100, 100),
            "pool": [2,4,6]
        },
        9: {
            "batch_size_options": [168],
            "lr_ae": (1e-3, 5e-2),
            "lr_cluster": (5e-4, 1e-3),
            "max_epochs_ae": (150, 150),
            "max_epochs_clu": (100, 100),
            "pool": [2,3]
        },
        10: {
            "batch_size_options": [168],
            "lr_ae": (1e-3, 5e-2),
            "lr_cluster": (5e-4, 1e-3),
            "max_epochs_ae": (150, 150),
            "max_epochs_clu": (100, 100),
            "pool": [2,3]
        }
    }
    
    # 정의되지 않은 n_clusters에 대한 기본값
    default_ranges = {
            "batch_size_options": [16,32,64],
            "lr_ae": (1e-3, 1e-2),
            "lr_cluster": (1e-4, 1e-3),
            "max_epochs_ae": (150, 150),
            "max_epochs_clu": (100, 100),
            "pool": [2,4,6,8,10]
    }
    
    # n_clusters에 해당하는 범위 반환, 없으면 기본값 반환
    return ranges.get(n_clusters, default_ranges)

pruned_z_records = {}

def objective_dtc_constrained(trial, n_clusters, alpha):
    """제약조건 기반 DTC 최적화 함수 - 엔트로피 최소값 보장"""
    # 해당 n_clusters에 대한 하이퍼파라미터 범위 가져오기
    param_ranges = get_hyperparameter_ranges(n_clusters)
    
    # 하이퍼파라미터를 param_ranges에서 가져온 값으로 설정
    batch_size = trial.suggest_categorical("batch_size", param_ranges["batch_size_options"])
    lr_ae = trial.suggest_float("lr_ae", param_ranges["lr_ae"][0], param_ranges["lr_ae"][1], log=True)
    lr_cluster = trial.suggest_float("lr_cluster", param_ranges["lr_cluster"][0], param_ranges["lr_cluster"][1], log=True)
    max_epochs_ae = trial.suggest_categorical("max_epochs_ae", [param_ranges["max_epochs_ae"][0]])
    max_epochs_clu = trial.suggest_categorical("max_epochs_clu", [param_ranges["max_epochs_clu"][0]])
    pool = trial.suggest_categorical("pool", param_ranges["pool"])

    trainloader = DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=0)

    # 오토엔코더 사전 학습 및 손실 기록
    ae_losses, pretrained_tae, weights_path = pretrain_autoencoder(args, lr_ae, max_epochs_ae, pool, trainloader)

    model = ClusterNet(args, pool, n_clusters, weights_path).to(args.device)
    X_tensor = torch.tensor(X_scaled).float().to(args.device)

    # NaN 체크
    with torch.no_grad():
        z, _ = model.tae(X_tensor)
    z_np = z.detach().cpu().numpy()
    if np.isnan(z_np).any():
        pruned_z_records[trial.number] = z_np
        raise optuna.exceptions.TrialPruned(
            f"Pruned trial {trial.number}: NaN detected in latent z"
        )

    model.init_centroids(X_tensor)
    optimizer_clu = torch.optim.SGD(
        model.parameters(), lr=lr_cluster, momentum=args.momentum
    )

    clustering_losses = []
    for epoch in range(max_epochs_clu):
        train_loss, all_gt, all_preds, kl_loss, mse_loss, all_z = train_clusternet(
            epoch, args, model, optimizer_clu, trainloader
        )
        clustering_losses.append(train_loss)

    # ----- 클러스터 통계 -----
    cluster_counts = np.bincount(all_preds, minlength=n_clusters)
    empty_clusters = int(np.sum(cluster_counts == 0))
    singleton_clusters = int(np.sum(cluster_counts == 1))
    valid_clusters = np.where(cluster_counts >= 2)[0]
    num_valid = len(valid_clusters)

    # ----- 엔트로피 -----
    H_norm, p = normalized_entropy_and_p(cluster_counts, eps=1e-12)
    min_pk = float(np.min(p)) if p.size > 0 else 0.0

    # ----- 실루엣(유효 클러스터 ≥ 2) -----
    silhouette = -1.0
    ch_index = float("nan")
    db_index = float("nan")
    silhouette_samples_arr = None

    if num_valid >= 2:
        valid_mask = np.isin(all_preds, valid_clusters)
        valid_data = all_z[valid_mask]
        valid_labels = all_preds[valid_mask]
        label_map = {old: new for new, old in enumerate(valid_clusters)}
        valid_labels = np.array([label_map[label] for label in valid_labels])

        silhouette = silhouette_score(valid_data, valid_labels)
        ch_index = calinski_harabasz_score(valid_data, valid_labels)
        db_index = davies_bouldin_score(valid_data, valid_labels)
        silhouette_samples_arr = silhouette_samples(valid_data, valid_labels)


    # ----- 목표식 -----
    alpha_entropy = alpha
    ss_norm = (silhouette + 1) / 2 if np.isfinite(silhouette) else 0.0
    regularized_objective = (1 - alpha_entropy) * float(ss_norm) + alpha_entropy * float(H_norm)

    # ----- 기록 -----
    trial.set_user_attr('calinski_harabasz_score', ch_index)
    trial.set_user_attr('davies_bouldin_score', db_index)
    trial.set_user_attr('silhouette', float(silhouette))
    trial.set_user_attr('best_silhouette_samples', silhouette_samples_arr)
    trial.set_user_attr('H_norm', H_norm)
    trial.set_user_attr('p', p)
    trial.set_user_attr('empty_clusters', empty_clusters)
    trial.set_user_attr('singleton_clusters', singleton_clusters)
    trial.set_user_attr('min_pk', min_pk)
    trial.set_user_attr('cluster_counts', cluster_counts)
    trial.set_user_attr('valid_clusters', valid_clusters)
    trial.set_user_attr('ae_losses', ae_losses)
    trial.set_user_attr('clustering_losses', clustering_losses)
    trial.set_user_attr('regularized_objective', float(regularized_objective))
    trial.set_user_attr('best_z', all_z)
    trial.set_user_attr('best_labels', all_preds)

    # 임시 가중치 파일 정리
    try:
        if weights_path and os.path.exists(weights_path):
            os.remove(weights_path)
            print(f"Cleaned up temporary weights file: {weights_path}")
    except Exception as e:
        print(f"Warning: Could not remove temporary file {weights_path}: {e}")

    print(f"[Trial {trial.number}] n_clusters={n_clusters} | "
          f"SS={silhouette:.4f} | H={H_norm:.4f} | OBJ={regularized_objective:.4f} | "
          f"valid={num_valid}/{n_clusters} (empty={empty_clusters}, single={singleton_clusters})")
    return regularized_objective


def save_cluster_details_to_excel(cluster_details, filename):
    df = pd.DataFrame(cluster_details)
    df.to_excel(filename, index=False)
    print(f"Cluster details saved to {filename}")

if __name__ == "__main__":
    parser = get_arguments()
    args, unknown = parser.parse_known_args()
    args.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    SEED = args.seed
    fix_seed(SEED)
    
    # Measure start time
    start_time = time.time()

    base = 'clustering_DTC/results/'
    result_id = args.result_info
    out_dir = os.path.join(base, result_id)
    os.makedirs(out_dir, exist_ok=True)
    
    trainset, X_scaled, data_y = get_long_loader(args)
    args.serie_size = X_scaled.shape[2]  # Set serie_size

    results = []
    cluster_details = []
    all_cluster_members = {}  # 각 n_clusters별 클러스터 멤버 저장용 딕셔너리

    best_obj_value = float('-inf')   # OBJ 기준 최고값
    best_n_clusters = None
    best_ae_losses = None
    best_clustering_losses = None
    best_ss_for_best_obj = None

    for n_clusters in range(3,11):
        print("Using hyperparameter ranges:")
        param_ranges = get_hyperparameter_ranges(n_clusters)
        for param, value in param_ranges.items():
            print(f"{param}: {value}")
        
        dtc_study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=SEED)
        )
        dtc_study.optimize(lambda trial: objective_dtc_constrained(trial, n_clusters, args.alpha), n_trials=args.n_trials)

        # === feasible-best 선택: valid_clusters == n_clusters 만족하는 trial 중 최적 ===
        completed_trials = [t for t in dtc_study.trials if t.state == optuna.trial.TrialState.COMPLETE]
        if not completed_trials:
            print(f"[n={n_clusters}] COMPLETE trial 없음 (모두 PRUNED 등). 기록 생략")
            continue

        # 1) 일단 Optuna의 전체 베스트
        chosen = dtc_study.best_trial
        best_regularized_obj = chosen.value
        best_params = chosen.params

        # 2) 속성 읽기 (가드 포함)
        cluster_counts = chosen.user_attrs.get('cluster_counts', np.zeros(n_clusters, dtype=int))
        empty_k = int(chosen.user_attrs.get('empty_clusters', 0))
        min_pk = float(chosen.user_attrs.get('min_pk', 0.0))
        best_ss = float(chosen.user_attrs.get('silhouette', float('nan')))
        H_norm = float(chosen.user_attrs.get('H_norm', float('nan')))
        valid_clusters = chosen.user_attrs.get('valid_clusters', np.array([], dtype=int))
        best_silhouette_samples = chosen.user_attrs.get('best_silhouette_samples', None)
        ae_losses = chosen.user_attrs.get('ae_losses', [])
        clustering_losses = chosen.user_attrs.get('clustering_losses', [])

        
        # 3) 가능한 경우 "모두 유효(feasible)"만 후보로 재선정
        feasible = [t for t in completed_trials if len(t.user_attrs.get('valid_clusters', [])) == n_clusters]
        if feasible:
            chosen = max(feasible, key=lambda t: t.value)
            best_regularized_obj = chosen.value
            best_params = chosen.params
            cluster_counts = chosen.user_attrs.get('cluster_counts', np.zeros(n_clusters, dtype=int))
            empty_k = int(chosen.user_attrs.get('empty_clusters', 0))
            min_pk = float(chosen.user_attrs.get('min_pk', 0.0))
            best_ss = float(chosen.user_attrs.get('silhouette', float('nan')))
            H_norm = float(chosen.user_attrs.get('H_norm', float('nan')))
            valid_clusters = chosen.user_attrs.get('valid_clusters', np.array([], dtype=int))
            best_silhouette_samples = chosen.user_attrs.get('best_silhouette_samples', None)
            ae_losses = chosen.user_attrs.get('ae_losses', [])
            clustering_losses = chosen.user_attrs.get('clustering_losses', [])
        else:
            print(f"[n={n_clusters}] feasible(=all valid) trial 없음 → best_trial로 대체 보고")
        

        num_valid = len(valid_clusters)
        print(
            f"[Best @ n={n_clusters}] OBJ={best_regularized_obj:.4f} "
            f"(SS={best_ss:.4f}, H={H_norm:.4f}, empty={empty_k}, min_p={float(min_pk):.4f}) "
            f"| valid={num_valid}/{n_clusters} | params={best_params}"
        )

        # 최적 trial에서 필요한 user_attrs 꺼내기
        best_z = chosen.user_attrs['best_z']
        best_labels = chosen.user_attrs['best_labels']

        # 전역 최고 OBJ 업데이트
        if best_regularized_obj > best_obj_value:
            best_obj_value = best_regularized_obj
            best_n_clusters = n_clusters
            best_ae_losses = ae_losses
            best_clustering_losses = clustering_losses
            best_ss_for_best_obj = best_ss

        # 러닝 커브 시각화 (길이 체크 후)
        if len(ae_losses) > 0 and len(clustering_losses) > 0:
            visualize_learning_curves(
                ae_losses, 
                clustering_losses, 
                n_clusters,
                f"learning_curves_n_clusters_{n_clusters}.png"
            )

            # 각 n_clusters에 대한 통합 학습 곡선 시각화
            visualize_combined_learning_curves(
                ae_losses,
                clustering_losses,
                n_clusters,
                f"combined_learning_curves_n_clusters_{n_clusters}.png"
            )

        # 현재 n_clusters에 대한 클러스터별 멤버 딕셔너리 초기화
        cluster_member_dict = {}

        # Global Silhouette Score (유효한 클러스터만 고려한 점수)
        global_silhouette = best_ss

        # 유효한 샘플 마스크/라벨 사전 계산
        valid_mask = np.isin(best_labels, valid_clusters)
        valid_labels_orig = best_labels[valid_mask]
        label_map = {old: new for new, old in enumerate(valid_clusters)}
        mapped_labels = np.array([label_map[l] for l in valid_labels_orig])  # 0..K-1

        # 유효한 클러스터에 대해서만 상세 정보 저장
        for idx, cluster_id in enumerate(valid_clusters):
            cluster_members = int(cluster_counts[cluster_id])

            # ✅ 실루엣 샘플 가드 (라벨 매핑 정합화)
            cluster_silhouette = float("nan")
            if (best_silhouette_samples is not None) and (len(valid_clusters) >= 2):
                mapped_id = label_map[cluster_id]
                cluster_mask = (mapped_labels == mapped_id)
                if np.any(cluster_mask):
                    cluster_silhouette = float(np.mean(best_silhouette_samples[cluster_mask]))

            # 해당 클러스터에 속한 데이터 포인트들의 ID 추출
            member_indices = np.where(best_labels == cluster_id)[0]
            if isinstance(data_y, pd.DataFrame):
                member_ids = data_y.iloc[member_indices]['name'].tolist()
            else:
                member_ids = data_y[member_indices].tolist()
            member_ids_str = ','.join(map(str, member_ids))

            # 클러스터별 멤버 딕셔너리에 추가
            cluster_member_dict[f"cluster_{cluster_id}"] = member_ids

            cluster_details.append({
                "n_cluster": n_clusters,
                "cluster": cluster_id,
                "# of members": cluster_members,
                "sil_per_cluster": cluster_silhouette,
                "total_valid_clusters": len(valid_clusters),
                "member_ids": member_ids_str
            })
 
        # 전체 딕셔너리에 현재 n_clusters의 결과 추가
        all_cluster_members[f"n_clusters_{n_clusters}"] = {
            "silhouette_score": global_silhouette,
            "valid_clusters": len(valid_clusters),
            "cluster_members": cluster_member_dict
        }

        results.append({
            "n_clusters": n_clusters,
            "batch_size": best_params["batch_size"],
            "lr_ae": best_params["lr_ae"],
            "lr_cluster": best_params["lr_cluster"],
            "max_epochs_ae": best_params["max_epochs_ae"],
            "max_epochs_clu": best_params["max_epochs_clu"],
            "pool": best_params["pool"],
            "objective_regularized": best_regularized_obj,
            "silhouette": best_ss,
            "H_norm": H_norm,
            "valid_clusters": len(valid_clusters),
            "empty_clusters": int(empty_k),
            "min_pk": float(min_pk),
            "best_trial_number": chosen.number
        })

        # 시각화 업데이트
        title_suffix = f"(Valid clusters: {len(valid_clusters)}, Empty/Single: {n_clusters - len(valid_clusters)})"
        
        visualize_pca(
            best_z,
            best_labels,
            title=f"DTC Clustering for n_clusters={n_clusters} {title_suffix}",
            filename=f"dtc_pca_n_clusters_{n_clusters}.png",
        )

        visualize_tsne(
            best_z,
            best_labels,
            title=f"DTC Clustering (t-SNE) for n_clusters={n_clusters} {title_suffix}",
            filename=f"dtc_tsne_n_clusters_{n_clusters}.png",
        )

    # 최적의 n_clusters에 대한 통합 학습 곡선 시각화 (best 표시)
    if best_n_clusters is not None:
        visualize_combined_learning_curves(
            best_ae_losses,
            best_clustering_losses,
            best_n_clusters,
            f"combined_learning_curves_best_n{best_n_clusters}.png"
        )
        print(f"Best n_clusters: {best_n_clusters} with OBJ={best_obj_value:.4f} (SS={best_ss_for_best_obj:.4f})")

    # 모든 결과 저장
    res_file = os.path.join(out_dir, f"dtc_hyperparams.xlsx")
    save_results_to_excel(results, res_file)
    detail_file = os.path.join(out_dir, f"dtc_cluster_details.xlsx")
    save_cluster_details_to_excel(cluster_details, detail_file)
    print("Optimization complete. Results saved.")

    # 클러스터 멤버 딕셔너리를 피클 파일로 저장
    dict_output_filename = "cluster_members_all.pkl"
    dict_output_filpath = f'clustering_DTC/results/pickle/{args.result_info}'
    os.makedirs(dict_output_filpath, exist_ok=True)
    dict_output_filename = os.path.join(dict_output_filpath, dict_output_filename)
    with open(dict_output_filename, "wb") as f:
        pickle.dump(all_cluster_members, f)
    print(f"Cluster member dictionary saved to {dict_output_filename}")

    print("Optimization complete. Results saved.")
    
    # 스터디 최적화가 끝난 뒤
    #  (기존: for n_clusters in … 끝난 뒤)

    # Measure end time
    end_time = time.time()
    total_time = end_time - start_time
    print(f"Total runtime: {time.strftime('%H:%M:%S', time.gmtime(total_time))}") 
