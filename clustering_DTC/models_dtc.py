import torch.nn as nn
import torch
import os
from utils import compute_similarity
from sklearn.cluster import AgglomerativeClustering, KMeans
import gc


class TAE_encoder(nn.Module):
    """
    Class for temporal autoencoder encoder.
    filter_1 : filter size of the first convolution layer
    filter_lstm : hidden size of the lstm.
    pooling : pooling number for maxpooling.
    """

    def __init__(self, filter_1, filter_lstm, pooling):
        super().__init__()

        self.hidden_lstm_1 = filter_lstm[0] # 50
        self.hidden_lstm_2 = filter_lstm[1] # 1
        self.pooling = pooling
        self.n_hidden = None
        ## CNN PART
        ### output shape (batch_size, filter_1=50, n_hidden)
        self.conv_layer = nn.Sequential(
            nn.Conv1d(
                in_channels=8,  # default : 1
                out_channels=filter_1,  #50
                kernel_size=10,
                stride=1,
                padding=5
            ),
            nn.LeakyReLU(),
            nn.MaxPool1d(self.pooling),
        )

        ## LSTM PART
        ### output shape (batch_size , n_hidden, 50)
        self.lstm_1 = nn.LSTM(
            input_size=50, #50 : default
            hidden_size=self.hidden_lstm_1,
            batch_first=True,
            bidirectional=True,
        )

        ### output shape (batch_size , n_hidden, 1)
        self.lstm_2 = nn.LSTM(
            input_size=50, #50 : default
            hidden_size=self.hidden_lstm_2,
            batch_first=True,
            bidirectional=True,
        )

    def forward(self, x):

        ## encoder
        # print("x : ", x.size())
        out_cnn = self.conv_layer(x)
        out_cnn = out_cnn.permute((0, 2, 1))
        # print("out_cnn : ", out_cnn.size())
        out_lstm1, _ = self.lstm_1(out_cnn)
        out_lstm1 = torch.sum(
            out_lstm1.view(
                out_lstm1.shape[0], out_lstm1.shape[1], 2, self.hidden_lstm_1
            ),
            dim=2,
        )
        # print("after lstm_1 : ", out_lstm1.size())
        features, _ = self.lstm_2(out_lstm1)
        
        features = torch.sum(
            features.view(
                features.shape[0], features.shape[1], 2, self.hidden_lstm_2
            ),
            dim=2,
        )  ## (batch_size , n_hidden ,1)
        # print("after lstm_2 : ", features.size())
        if self.n_hidden == None:
            self.n_hidden = features.shape[1]
        return features


class TAE_decoder(nn.Module):
    """
    Class for temporal autoencoder decoder.
    """

    def __init__(self, n_hidden, pooling): # n_hidden=64 : default
        super().__init__()

        self.pooling = pooling
        self.n_hidden = n_hidden
        
        # upsample to 8*pooling (원래 로직 유지)
        self.up_layer = nn.Upsample(size=8*pooling)
        self.deconv_layer = nn.ConvTranspose1d(
            in_channels=self.n_hidden,
            out_channels=self.n_hidden,  # 원래 로직 유지
            kernel_size=10,
            stride=1,
            padding=int((10 - 1) / 2)  # 원래 로직 유지
        )

    def forward(self, features):
        upsampled = self.up_layer(
            features
        )  ##(batch_size, n_hidden, 8*pooling)
        out_deconv = self.deconv_layer(upsampled)[
            :, :, : 8*self.pooling
        ].contiguous()
        # 원래 로직: view로 (batch_size, 8, 600)으로 변환
        # 실제 크기에 맞춰 동적으로 계산
        batch_size = out_deconv.shape[0]
        total_elements = out_deconv.numel()
        time_dim = total_elements // (batch_size * 8)
        out_deconv = out_deconv.view(batch_size, 8, time_dim)
        return out_deconv


class TAE(nn.Module):
    """
    Class for temporal autoencoder.
    filter_1 : filter size of the first convolution layer
    filter_lstm : hidden size of the lstm.
    """

    def __init__(self, args, pool, filter_1=50, filter_lstm=[50, 1]):   #filter_1=50, filter_lstm=[50,1]
        super().__init__()

        # self.pooling = int(args.pool)
        self.pooling = int(pool)
        self.filter_1 = filter_1
        self.filter_lstm = filter_lstm

        self.tae_encoder = TAE_encoder(
            filter_1=self.filter_1,
            filter_lstm=self.filter_lstm,
            pooling=self.pooling,
        )
        n_hidden = self.get_hidden(args.serie_size, args.device)
        # n_hidden = 64
        args.n_hidden = n_hidden
        self.tae_decoder = TAE_decoder(
            n_hidden=args.n_hidden, pooling=self.pooling
        )

    def get_hidden(self, serie_size, device):
        a = torch.randn((1, 8, serie_size)).to(device)
        test_model = TAE_encoder(
            filter_1=self.filter_1,
            filter_lstm=self.filter_lstm,
            pooling=self.pooling,
        ).to(device)
        with torch.no_grad():
            _ = test_model(a)
        n_hid = test_model.n_hidden
        del test_model, a
        gc.collect()
        torch.cuda.empty_cache()
        return n_hid

    def forward(self, x):   # return features.squeeze(2), out_deconv

        features = self.tae_encoder(x)
        out_deconv = self.tae_decoder(features)
        # print(features.size())
        return features.squeeze(2), out_deconv


class ClusterNet(nn.Module):
    """
    class for the defintion of the DTC model
    path_ae : path to load autoencoder
    centr_size : size of the centroids = size of the hidden features
    alpha : parameter alpha for the t-student distribution.
    """

    def __init__(self, args, pool, n_clusters, weights_path=None):
        super().__init__()

        ## init with the pretrained autoencoder model
        self.tae = TAE(args, pool)
        if weights_path and os.path.exists(weights_path):
            self.tae.load_state_dict(
                torch.load(weights_path, map_location=args.device)
            )
        elif hasattr(args, 'path_weights_ae') and args.path_weights_ae:
            self.tae.load_state_dict(
                torch.load(args.path_weights_ae, map_location=args.device)
            )
        ## clustering model
        self.alpha_ = args.alpha
        self.centr_size = args.n_hidden
        # self.n_clusters = args.n_clusters
        self.n_clusters = n_clusters
        self.device = args.device
        # self.similarity = args.similarity

    def init_centroids(self, x):
        """
        This function initializes centroids with agglomerative clustering
        + complete linkage.
        """
        # z, _ = self.tae(x.squeeze().unsqueeze(1).detach())
        z, _ = self.tae(x.squeeze().detach())
        z_np = z.detach().cpu()
        # print("z_np : ", z_np.size())
        assignments = AgglomerativeClustering(
            n_clusters=self.n_clusters, linkage="complete", affinity="precomputed"
        ).fit_predict(
            compute_similarity(z_np, z_np)
        )

        centroids_ = torch.zeros(
            (self.n_clusters, self.centr_size), device=self.device
        )

        for cluster_ in range(self.n_clusters):
            index_cluster = [
                k for k, index in enumerate(assignments) if index == cluster_
            ]
            centroids_[cluster_] = torch.mean(z.detach()[index_cluster], dim=0)
            
            # print(centroids_)

        self.centroids = nn.Parameter(centroids_)
        
        return z, z_np, centroids_ ## revised

    def forward(self, x):

        z, x_reconstr = self.tae(x)
        z_np = z.detach().cpu()
        
        # print(z.shape)
        # print(x_reconstr.shape)
        # print("----------------------------------")
        

        similarity = compute_similarity(
            z, self.centroids
        )

        ## Q (batch_size , n_clusters)
        Q = torch.pow((1 + (similarity / self.alpha_)), -(self.alpha_ + 1) / 2)
        sum_columns_Q = torch.sum(Q, dim=1).view(-1, 1)
        Q = Q / sum_columns_Q

        ## P : ground truth distribution (target distribution)
        P = torch.pow(Q, 2) / torch.sum(Q, dim=0).view(1, -1)
        sum_columns_P = torch.sum(P, dim=1).view(-1, 1)
        P = P / sum_columns_P
        return z, x_reconstr, Q, P

