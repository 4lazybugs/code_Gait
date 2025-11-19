import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd

class BRITSModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers=1, dropout=0.0):
        super(BRITSModel, self).__init__()
        self.gru = nn.GRU(
            input_size, hidden_size, num_layers,
            batch_first=True, dropout=dropout, bidirectional=True
        )
        self.fc = nn.Linear(hidden_size * 2, input_size)

    def forward(self, x):
        out, _ = self.gru(x)
        return self.fc(out)

class BRITS:
    def __init__(self, input_size, hidden_size, num_layers, dropout, device=None):
        # 디바이스 자동 감지(cuda 있으면 cuda, 없으면 cpu)
        self.device = torch.device(device) if device else \
                      torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = BRITSModel(input_size, hidden_size, num_layers, dropout).to(self.device)
        self.criterion = nn.MSELoss(reduction='sum')
        self.optimizer = None

    def _prepare_data(self, X):
        # DataFrame → numpy float → torch.tensor
        if isinstance(X, pd.DataFrame):
            X = X.values.astype(float)
        # (seq_len, input_size) → (1, seq_len, input_size)
        if X.ndim == 2:
            X = np.expand_dims(X, axis=0)
        mask = ~np.isnan(X)
        X_filled = np.where(np.isnan(X), 0, X)
        return (
            torch.tensor(X_filled, dtype=torch.float32, device=self.device),
            torch.tensor(mask.astype(np.float32), dtype=torch.float32, device=self.device)
        )

    def fit(self, X, num_epochs, lr, verbose=True):
        X_filled, mask = self._prepare_data(X)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        self.model.train()
        for epoch in range(1, num_epochs+1):
            self.optimizer.zero_grad()
            output = self.model(X_filled)
            loss = self.criterion(output * mask, X_filled * mask)
            loss.backward()
            self.optimizer.step()
            # 1000 epoch 마다만 출력
            if verbose and epoch % 1000 == 0:
                print(f"Epoch {epoch}/{num_epochs} — Loss: {loss.item():.4f}")

    def transform(self, X):
        self.model.eval()
        with torch.no_grad():
            X_filled, mask = self._prepare_data(X)
            output = self.model(X_filled)
            imputed = mask * X_filled + (1 - mask) * output
        return imputed.cpu().numpy()

    def fit_transform(self, X, num_epochs=100, lr=1e-3, verbose=True):
        self.fit(X, num_epochs=num_epochs, lr=lr, verbose=verbose)
        return self.transform(X)