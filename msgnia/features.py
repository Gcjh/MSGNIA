from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class FeatureProjector:
    """Project decoded features back to the benchmark's observed feature domain."""

    dataset: str
    minimum: Tensor
    maximum: Tensor
    median_nonzero: int

    @classmethod
    def fit(cls, dataset: str, clean_x: Tensor, sample_limit: int = 100000) -> "FeatureProjector":
        sample = clean_x[:sample_limit]
        nonzero = (sample != 0).sum(dim=1).float()
        median_nonzero = max(1, int(nonzero.median().item()))
        return cls(
            dataset=dataset.lower(),
            minimum=sample.amin(dim=0),
            maximum=sample.amax(dim=0),
            median_nonzero=median_nonzero,
        )

    def __call__(self, decoded: Tensor, reference: Tensor | None = None) -> Tensor:
        x = torch.maximum(torch.minimum(decoded, self.maximum), self.minimum)
        x = x.clamp_min(0.0)
        if reference is None:
            keep = self.median_nonzero
        else:
            keep = max(1, int((reference != 0).sum().item()))
        keep = min(keep, x.size(-1))
        values, indices = torch.topk(x, k=keep, dim=-1)
        sparse = torch.zeros_like(x).scatter(-1, indices, values)

        if self.dataset in {"cora", "citeseer", "pubmed"}:
            # NormalizeFeatures maps binary bag-of-words rows to equal non-zero values.
            sparse = torch.zeros_like(x).scatter(-1, indices, torch.ones_like(values))
        return sparse / sparse.sum(dim=-1, keepdim=True).clamp_min(1e-12)
