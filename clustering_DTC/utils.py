import torch


def compute_CE(x):
    """
    x shape : (n , n_hidden)
    return : output : (n , 1)
    """
    return torch.sqrt(torch.sum(torch.square(x[:, 1:] - x[:, :-1]), dim=1))

def compute_similarity(z, centroids):
    """
    Function that compute distance between a latent vector z and the clusters centroids.

    similarity : can be in [CID,EUC,COR] :  euc for euclidean,  cor for correlation and CID
                 for Complexity Invariant Similarity.
    z shape : (batch_size, n_hidden)
    centroids shape : (n_clusters, n_hidden)
    output : (batch_size , n_clusters)
    """
    n_clusters, n_hidden = centroids.shape[0], centroids.shape[1]
    bs = z.shape[0]

    std_z = (
        torch.std(z, dim=1).unsqueeze(1).expand((bs, n_clusters))
    )  ## (bs,n_clusters)
    mean_z = (
        torch.mean(z, dim=1).unsqueeze(1).expand((bs, n_clusters))
    )  ## (bs,n_clusters)
    std_cen = (
        torch.std(centroids, dim=1).unsqueeze(0).expand((bs, n_clusters))
    )  ## (bs,n_clusters)
    mean_cen = (
        torch.mean(centroids, dim=1).unsqueeze(0).expand((bs, n_clusters))
    )  ## (bs,n_clusters)
    ## covariance
    z_expand = z.unsqueeze(1).expand((bs, n_clusters, n_hidden))
    cen_expand = centroids.unsqueeze(0).expand((bs, n_clusters, n_hidden))
    prod_expec = torch.mean(
        z_expand * cen_expand, dim=2
    )  ## (bs , n_clusters)
    
    # 0으로 나누기 방지
    eps = 1e-8
    std_z = torch.clamp(std_z, min=eps)
    std_cen = torch.clamp(std_cen, min=eps)
    
    pearson_corr = (prod_expec - mean_z * mean_cen) / (std_z * std_cen)
    # correlation을 [-1, 1] 범위로 제한
    pearson_corr = torch.clamp(pearson_corr, min=-1.0, max=1.0)
    
    return torch.sqrt(2 * (1 - pearson_corr))
