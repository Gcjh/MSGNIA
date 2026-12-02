import torch
from torch import nn
import torch.nn.functional as F


class _MLPAutoencoder(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        hidden = max(2, 2 * input_dim // 3)
        bottleneck = max(1, input_dim // 3)
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, bottleneck),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(bottleneck, hidden),
            nn.ReLU(),
            nn.Linear(hidden, input_dim),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


class CleanMLPAE:
    """Sparse-safe feature-space MLP autoencoder.

    Graph features are commonly row-normalized and extremely sparse.  Plain
    entrywise MSE therefore has a degenerate near-zero optimum dominated by
    zero coordinates.  We undo only the per-row scale and balance errors over
    the observed support and its complement; the support and relative values
    are unchanged.  The same error is used for fitting and anomaly scoring.
    """

    feature_only = True
    variant = "sparse_balanced_v1"
    preprocessing = "support_preserving_row_max"

    def __init__(
        self, epochs: int = 100, lr: float = 1e-3, gpu: int = 0,
        batch_size: int = 8192,
    ):
        self.epochs = epochs
        self.lr = lr
        self.batch_size = int(batch_size)
        self.device = torch.device(
            f"cuda:{gpu}" if gpu >= 0 and torch.cuda.is_available() else "cpu"
        )
        self.model = None

    @staticmethod
    def _prepare(x):
        x = x.float()
        scale = x.abs().amax(dim=1, keepdim=True).clamp_min(1e-12)
        return x / scale

    @staticmethod
    def _reconstruction_error(reconstruction, x):
        squared = (reconstruction - x).square()
        observed = x.ne(0)
        unobserved = ~observed
        observed_error = (squared * observed).sum(dim=1) / observed.sum(dim=1).clamp_min(1)
        unobserved_error = (squared * unobserved).sum(dim=1) / unobserved.sum(dim=1).clamp_min(1)
        observed_weight = observed.any(dim=1).to(squared.dtype)
        unobserved_weight = unobserved.any(dim=1).to(squared.dtype)
        return (
            observed_error * observed_weight + unobserved_error * unobserved_weight
        ) / (observed_weight + unobserved_weight).clamp_min(1)

    def fit(self, data):
        source = data.x.detach().cpu().float()
        self.model = _MLPAutoencoder(source.size(1)).to(self.device)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        for epoch in range(self.epochs):
            self.model.train()
            order = torch.randperm(
                source.size(0),
                generator=torch.Generator().manual_seed(17_000_003 + epoch),
            )
            loss_sum = 0.0
            seen = 0
            for start in range(0, source.size(0), self.batch_size):
                rows = order[start:start + self.batch_size]
                x = self._prepare(source[rows].to(self.device))
                optimizer.zero_grad(set_to_none=True)
                reconstruction = self.model(x)
                loss = self._reconstruction_error(reconstruction, x).mean()
                loss.backward()
                optimizer.step()
                current = int(x.size(0))
                loss_sum += float(loss.detach()) * current
                seen += current
            epoch_loss = loss_sum / max(1, seen)
            if epoch == 0 or (epoch + 1) % 25 == 0 or epoch + 1 == self.epochs:
                print(
                    f"[OD:mlpae:FIT] epoch={epoch + 1}/{self.epochs} "
                    f"loss={epoch_loss:.8f}",
                    flush=True,
                )
        self.model.eval()
        return self

    @torch.no_grad()
    def decision_function(self, data):
        if self.model is None:
            raise RuntimeError("MLPAE must be fitted before inference")
        scores = []
        for start in range(0, data.x.size(0), 1024):
            x = self._prepare(data.x[start : start + 1024].to(self.device))
            scores.append(self._reconstruction_error(self.model(x), x).cpu())
        return torch.cat(scores).numpy()
