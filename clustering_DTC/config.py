import argparse


def get_arguments():
    parser = argparse.ArgumentParser()
    # data args
    parser.add_argument(
        "--dataset_name", default="GaitCycleLong", help="dataset name"
    )
    parser.add_argument("--path_data", default="data/{}", help="dataset name")

    parser.add_argument(
        "--path_weights",
        default="models_weights/{}/",
        help="models weights",
    )
    parser.add_argument(
    	"--max_epochs",
    	type=int,
    	default=50,  # 기본값 설정
    	help="Maximum number of epochs for training",
    )

    parser.add_argument(
    	"--path_weights_ae",
    	default="models_weights/autoencoder_weights.pth",
    	help="Path to save or load the pretrained autoencoder weights",
    )

    parser.add_argument(
    	"--epochs_ae",
    	type=int,
    	default=10,  # 적절한 기본값 설정
    	help="Number of epochs for autoencoder pretraining",
    )

    parser.add_argument(
        "--alpha",
        type=float,
        default=1,
        help="alpha hyperparameter for DTC model",
    )
    # training args
    #학습 도중 검증 손실이 더 이상 개선되지 않는 경우에, 개선이 다시 일어날 수 있도록 몇 번의 에포크(epoch) 동안 기다려줄지 설정하는 값
    parser.add_argument(
        "--max_patience",
        type=int,
        default=5,
        help="The maximum patience for DTC training , above which we stop training.",
    )

    parser.add_argument(
        "--momentum",
        type=float,
        default=0.9,    # default=0.9
        help="SGD momentum for the full model training",
    )

    parser.add_argument(
        "--result_info",
        type=str,
        default='default',
        help="실험별 고유 이름(지정하지 않으면 timestamp로 자동 생성)"
    )

    parser.add_argument(
        "--mode",
        type=str,
        default="raw",
        help="결과를 저장할 기본 디렉토리"
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=74,
        help="seed hyperparameter for DTC model",
    )

    parser.add_argument(
        "--n_trials",
        type=int,
        default=250,
        help="n_trials hyperparameter for DTC model",
    )

    return parser
