from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
import time

import torch
from torch import Tensor
from torch.optim import Adam

from anchor_extraction import AnchorBank, build_anchor_bank, gated_observed_preimage, target_anchor_set
from .geometry import ManifoldGeometry
from model.atkgen import MSGNIA, MSGNIAOutput, direction_distance_loss, select_edges
from model.vgae import GraphVAE


@dataclass
class PreparedMSGNIA:
    vgae: GraphVAE
    attacker: MSGNIA
    anchors: AnchorBank
    geometry: ManifoldGeometry
    z: Tensor
    preimage_angular_weight: float = 1.0
    # Restrict observed-feature projection to formal training nodes.  Keeping
    # this separate from geometric anchors avoids an artificial 100-prototype
    # bottleneck without consulting validation/test features during selection.
    preimage_candidate_indices: Tensor | None = None
    preimage_gate_fraction: float = 0.01
    preimage_minimum_gate_size: int = 5


def train_vgae(
    model: GraphVAE,
    x: Tensor,
    train_edge_index: Tensor,
    train_nodes: Tensor,
    epochs: int,
    lr: float,
    weight_decay: float,
) -> list[dict[str, float]]:
    optimizer = Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    history: list[dict[str, float]] = []
    started = time.perf_counter()
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = model.elbo_loss(x, train_edge_index, train_nodes)
        loss.total.backward()
        optimizer.step()
        history.append({
            "epoch": float(epoch + 1),
            "total": float(loss.total.detach()),
            "feature": float(loss.feature.detach()),
            "topology": float(loss.topology.detach()),
            "kl": float(loss.kl.detach()),
        })
        if epoch == 0 or (epoch + 1) % 10 == 0 or epoch + 1 == epochs:
            elapsed = time.perf_counter() - started
            print(
                f"[VGAE] epoch={epoch + 1}/{epochs} loss={history[-1]['total']:.6f} "
                f"elapsed={elapsed:.1f}s",
                flush=True,
            )
    model.eval()
    return history


@torch.no_grad()
def encode_clean_graph(model: GraphVAE, x: Tensor, edge_index: Tensor) -> Tensor:
    model.eval()
    mu, _ = model.encode(x, edge_index)
    return mu


def _batch_material(
    z: Tensor,
    edge_index: Tensor,
    bank: AnchorBank,
    geometry: ManifoldGeometry,
    target_indices: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    anchor_sets: list[Tensor] = []
    radii: list[float] = []
    for target in target_indices.tolist():
        anchors, indices = target_anchor_set(z, edge_index, int(target), bank)
        tau, _, _ = geometry.trust_radius(indices, int(target))
        anchor_sets.append(anchors)
        radii.append(tau)
    return z[target_indices], torch.stack(anchor_sets), torch.tensor(radii, device=z.device, dtype=z.dtype)


def train_attacker(
    attacker: MSGNIA,
    z: Tensor,
    edge_index: Tensor,
    bank: AnchorBank,
    geometry: ManifoldGeometry,
    target_nodes: Tensor,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    alpha: float,
    beta: float,
    temperature: float,
    seed: int,
) -> list[dict[str, float]]:
    """Strict black-box training: labels, victim model, and predictions are absent."""
    optimizer = Adam(attacker.parameters(), lr=lr, weight_decay=weight_decay)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    history: list[dict[str, float]] = []
    print(f"[MSGNIA] precomputing semantic sets and trust radii for {target_nodes.numel()} targets", flush=True)
    cache_started = time.perf_counter()
    cached_targets: list[Tensor] = []
    cached_anchors: list[Tensor] = []
    cached_radii: list[float] = []
    report_every = max(1, target_nodes.numel() // 10)
    for position, target in enumerate(target_nodes.tolist()):
        anchors, indices = target_anchor_set(z, edge_index, int(target), bank)
        tau, _, _ = geometry.trust_radius(indices, int(target))
        cached_targets.append(z[int(target)])
        cached_anchors.append(anchors)
        cached_radii.append(tau)
        if (position + 1) % report_every == 0 or position + 1 == target_nodes.numel():
            print(
                f"[MSGNIA] cache={position + 1}/{target_nodes.numel()} "
                f"elapsed={time.perf_counter() - cache_started:.1f}s",
                flush=True,
            )
    target_cache = torch.stack(cached_targets)
    anchor_cache = torch.stack(cached_anchors)
    radius_cache = torch.tensor(cached_radii, device=z.device, dtype=z.dtype)
    print(f"[MSGNIA] cache ready in {time.perf_counter() - cache_started:.1f}s", flush=True)
    train_started = time.perf_counter()
    for epoch in range(epochs):
        attacker.train()
        order = torch.randperm(target_nodes.numel(), generator=generator, device="cpu").to(target_nodes.device)
        running = 0.0
        batches = 0
        for start in range(0, order.numel(), batch_size):
            batch = order[start : start + batch_size]
            target = target_cache[batch]
            anchors = anchor_cache[batch]
            tau = radius_cache[batch]
            optimizer.zero_grad(set_to_none=True)
            output = attacker(target, anchors, tau)
            loss, parts = direction_distance_loss(
                output.refined, target, bank.center, alpha, beta, temperature
            )
            loss.backward()
            optimizer.step()
            running += float(loss.detach())
            batches += 1
        history.append({"epoch": float(epoch + 1), "loss": running / max(1, batches)})
        elapsed = time.perf_counter() - train_started
        average = elapsed / (epoch + 1)
        eta = average * (epochs - epoch - 1)
        print(
            f"[MSGNIA] epoch={epoch + 1}/{epochs} loss={history[-1]['loss']:.6f} "
            f"elapsed={elapsed:.1f}s eta={eta:.1f}s",
            flush=True,
        )
    attacker.eval()
    return history


@torch.no_grad()
def generate_one(
    prepared: PreparedMSGNIA,
    edge_index: Tensor,
    clean_x: Tensor,
    target_index: int,
    edge_budget: int,
) -> dict[str, Tensor | float]:
    anchors, anchor_indices = target_anchor_set(prepared.z, edge_index, target_index, prepared.anchors)
    tau, diameter, geometric_bound = prepared.geometry.trust_radius(anchor_indices, target_index)
    target = prepared.z[target_index].reshape(1, -1)
    output = prepared.attacker(
        target,
        anchors.unsqueeze(0),
        torch.tensor([tau], device=prepared.z.device, dtype=prepared.z.dtype),
    )
    # The decoder regularizes latent geometry during VGAE training.  Generation
    # uses a neighborhood-contrastive observed training-node preimage, avoiding both
    # extrapolation and the single-extreme-node collapse of nearest projection.
    candidate_indices = prepared.preimage_candidate_indices
    if candidate_indices is None:
        candidate_indices = prepared.anchors.center_indices
    feature, feature_source, feature_score = gated_observed_preimage(
        prepared.z,
        target_index,
        output.refined.squeeze(0),
        candidate_indices,
        clean_x,
        edge_index,
        prepared.preimage_angular_weight,
        prepared.preimage_gate_fraction,
        prepared.preimage_minimum_gate_size,
    )
    feature = feature.reshape(1, -1)
    nodes, scores = select_edges(
        target_index,
        output.refined.squeeze(0),
        prepared.z,
        edge_index,
        prepared.anchors.center,
        edge_budget,
    )
    return {
        "feature": feature.squeeze(0),
        "feature_source": feature_source,
        "feature_score": feature_score,
        "attach_to": nodes,
        "edge_scores": scores,
        "coarse": output.coarse.squeeze(0),
        "correction": output.correction.squeeze(0),
        "refined": output.refined.squeeze(0),
        "tau": tau,
        "diameter": diameter,
        "geometric_bound": geometric_bound,
    }
