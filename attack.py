from __future__ import annotations
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import random
import time
from types import SimpleNamespace
import numpy as np
import torch
import torch.nn.functional as F
from msgnia import GraphVAE, MSGNIA
from anchor_extraction import build_anchor_bank
from model.atkgen import cross_mode_references, direction_distance_loss
from msgnia.objective_guided import ObjectiveGuidedMSGNIA
from msgnia.pipeline import encode_clean_graph, train_vgae
from camouflage_space import exact_radii, fit_geometry, nearest_rows, neighbor_means
from utils import seed_setup

CACHE_ROOT = Path('./checkpoints/representation_cache')
DEFAULT_CONFIG = {'hidden_dim': 128, 'latent_dim': 32, 'vgae_epochs': 100, 'vgae_lr': 0.001, 'vgae_weight_decay': 0.0005, 'geometry_neighbors': 20, 'curvature_quantile': 0.95, 'center_anchors': 100, 'boundary_anchors': 100, 'preimage_mode': 'objective_joint', 'preimage_contrast_weight': 0.3, 'preimage_objective_weight': 0.5, 'preimage_angular_weight': 1.0, 'preimage_typicality_quantile': 0.0, 'preimage_diversity_topk': 1, 'preimage_target_blend_weight': 0.0, 'alpha': 1.0, 'beta': 1.0, 'temperature': 1.0, 'attention_temperature': 0.5, 'refinement_mode': 'objective_guided'}

def configure_args(base, config: dict, method_seed: int):
    args = SimpleNamespace(**vars(base))
    for key, value in config.items():
        setattr(args, key, value)
    args.seed = int(method_seed)
    return args


@dataclass
class SeedBase:
    z: torch.Tensor
    mean_z: torch.Tensor
    mean_x: torch.Tensor
    vgae_history: list[dict]
    cache_key: str


def prepare_seed_base(context, method_seed: int, config: dict | None = None) -> SeedBase:
    effective = {**DEFAULT_CONFIG, **(config or {})}
    representation_config = {
        key: effective[key]
        for key in (
            "hidden_dim",
            "latent_dim",
            "vgae_epochs",
            "vgae_lr",
            "vgae_weight_decay",
        )
    }
    encoded = json.dumps(representation_config, sort_keys=True).encode("utf-8")
    cache_key = hashlib.sha256(encoded).hexdigest()[:16]
    cache = (
        CACHE_ROOT
        / context.dataset
        / f"seed_{method_seed}"
        / f"base_{cache_key}.pt"
    )
    if cache.exists():
        saved = torch.load(cache, map_location=context.device, weights_only=False)
        return SeedBase(
            z=saved["z"].to(context.device),
            mean_z=saved["mean_z"].to(context.device),
            mean_x=saved["mean_x"].to(context.device),
            vgae_history=saved["vgae_history"],
            cache_key=cache_key,
        )
    args = configure_args(context.args, effective, method_seed)
    seed_setup(method_seed)
    np.random.seed(method_seed)
    random.seed(method_seed)
    vgae = GraphVAE(context.data.x.size(1), args.hidden_dim, args.latent_dim).to(context.device)
    history = train_vgae(
        vgae,
        context.data.x,
        context.data.train_edge_index,
        context.data.idx_train,
        args.vgae_epochs,
        args.vgae_lr,
        args.vgae_weight_decay,
    )
    z = encode_clean_graph(vgae, context.data.x, context.data.edge_index).detach()
    mean_z, mean_x = neighbor_means(z, context.data.x, context.data.edge_index)
    cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "z": z.cpu(),
            "mean_z": mean_z.cpu(),
            "mean_x": mean_x.cpu(),
            "vgae_history": history,
            "method_seed": method_seed,
            "fixed_split_seed": 0,
            "representation_config": representation_config,
            "cache_key": cache_key,
        },
        cache,
    )
    return SeedBase(
        z=z,
        mean_z=mean_z,
        mean_x=mean_x,
        vgae_history=history,
        cache_key=cache_key,
    )


@dataclass
class GeometryBundle:
    anchors: object
    neighbor_anchor: torch.Tensor
    tau: torch.Tensor
    diameter: torch.Tensor
    geometric: torch.Tensor
    geometry_metadata: dict


def prepare_geometry_bundle(
    context,
    base: SeedBase,
    args,
    knn_batch_size: int,
    memory_cache: dict,
) -> GeometryBundle:
    key = (
        base.cache_key,
        int(args.geometry_neighbors),
        float(args.curvature_quantile),
        int(args.center_anchors),
        int(args.boundary_anchors),
    )
    if key in memory_cache:
        return memory_cache[key]
    geometry, connectivity = fit_geometry(
        base.z, args.geometry_neighbors, args.curvature_quantile, knn_batch_size
    )
    neighbor_anchor = nearest_rows(base.mean_z, base.z, knn_batch_size)
    anchors = build_anchor_bank(
        base.z, args.center_anchors, args.boundary_anchors, args.seed
    )
    tau, diameter, geometric, certified = exact_radii(
        geometry, anchors, neighbor_anchor
    )
    bundle = GeometryBundle(
        anchors=anchors,
        neighbor_anchor=neighbor_anchor,
        tau=tau,
        diameter=diameter,
        geometric=geometric,
        geometry_metadata={
            "curvature": geometry.curvature,
            "curvature_max": geometry.curvature_max,
            "radius_certified_count": certified,
            "geometry_initial_components": connectivity["initial_components"],
        },
    )
    memory_cache[key] = bundle
    return bundle


def train_attacker(attacker, z, bundle: GeometryBundle, args) -> list[dict]:
    optimizer = torch.optim.Adam(
        attacker.parameters(), lr=args.attack_lr, weight_decay=args.attack_weight_decay
    )
    global_anchors = bundle.anchors.global_anchors
    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    history = []
    for epoch in range(args.attack_epochs):
        attacker.train()
        order = torch.randperm(z.size(0), generator=generator)
        running = 0.0
        batches = 0
        for start in range(0, order.numel(), args.batch_size):
            index = order[start : start + args.batch_size].to(z.device)
            anchors = torch.cat(
                (
                    global_anchors.unsqueeze(0).expand(index.numel(), -1, -1),
                    z[index].unsqueeze(1),
                    z[bundle.neighbor_anchor[index]].unsqueeze(1),
                ),
                dim=1,
            )
            optimizer.zero_grad(set_to_none=True)
            output = attacker(z[index], anchors, bundle.tau[index])
            loss, _ = direction_distance_loss(
                output.refined,
                z[index],
                bundle.anchors.center,
                args.alpha,
                args.beta,
                args.temperature,
            )
            loss.backward()
            optimizer.step()
            running += float(loss.detach())
            batches += 1
        history.append({"epoch": epoch + 1, "loss": running / max(1, batches)})
    attacker.eval()
    return history


@torch.no_grad()
def generate_features(
    data,
    targets: torch.Tensor,
    base: SeedBase,
    attacker,
    bundle: GeometryBundle,
    args,
    batch_size: int,
) -> dict[str, torch.Tensor]:
    targets = targets.detach().cpu().long()
    candidate_indices = data.idx_train
    typicality_quantile = float(getattr(args, "preimage_typicality_quantile", 0.0))
    if typicality_quantile > 0.0:
        if not 0.0 < typicality_quantile < 0.5:
            raise ValueError("preimage_typicality_quantile must be in [0, 0.5)")
        candidate_x_all = data.x[candidate_indices]
        candidate_l2 = candidate_x_all.norm(dim=1)
        candidate_density = candidate_x_all.ne(0).float().mean(dim=1)
        typical = (
            (candidate_l2 >= torch.quantile(candidate_l2, typicality_quantile))
            & (candidate_l2 <= torch.quantile(candidate_l2, 1.0 - typicality_quantile))
            & (candidate_density >= torch.quantile(candidate_density, typicality_quantile))
            & (candidate_density <= torch.quantile(candidate_density, 1.0 - typicality_quantile))
        )
        candidate_indices = candidate_indices[typical]
        if candidate_indices.numel() < 2:
            raise ValueError("typicality constraint left fewer than two preimages")
    candidate_z = base.z[candidate_indices]
    feature_origin = data.x.mean(0, keepdim=True)
    candidate_direction = F.normalize(data.x[candidate_indices] - feature_origin, dim=1)
    gate_size = None
    if args.preimage_mode == "legacy_gate":
        gate_size = min(
            candidate_indices.numel(),
            max(
                args.preimage_minimum_gate_size,
                int(math.ceil(args.preimage_gate_fraction * candidate_indices.numel())),
            ),
        )
    features, sources, scores, refined_rows = [], [], [], []
    for start in range(0, targets.numel(), batch_size):
        stop = min(targets.numel(), start + batch_size)
        index = targets[start:stop].to(base.z.device)
        anchors = torch.cat(
            (
                bundle.anchors.global_anchors.unsqueeze(0).expand(index.numel(), -1, -1),
                base.z[index].unsqueeze(1),
                base.z[bundle.neighbor_anchor[index]].unsqueeze(1),
            ),
            dim=1,
        )
        output = attacker(base.z[index], anchors, bundle.tau[index])
        query_direction = F.normalize(base.mean_x[index] - feature_origin, dim=1)
        cosine = query_direction @ candidate_direction.t()
        angular = 1.0 - cosine
        candidate_x = data.x[candidate_indices]
        query_x = base.mean_x[index]
        euclidean_sq = (
            query_x.square().sum(1, keepdim=True)
            + candidate_x.square().sum(1).unsqueeze(0)
            - 2.0 * query_x @ candidate_x.t()
        ).clamp_min(0.0)
        euclidean = euclidean_sq.sqrt()

        def normalized_rows(values):
            low = values.min(1, keepdim=True).values
            high = values.max(1, keepdim=True).values
            return (values - low) / (high - low).clamp_min(1e-12)

        angular_weight = float(args.preimage_angular_weight)
        contrast_value = (
            (1.0 - angular_weight) * normalized_rows(euclidean)
            + angular_weight * normalized_rows(angular)
        )
        if args.preimage_mode == "legacy_gate":
            gate = contrast_value.topk(gate_size, largest=True, sorted=False).indices
            gated_z = candidate_z[gate]
            distance = (gated_z - output.refined.unsqueeze(1)).square().sum(2)
            chosen_local = distance.argmin(1)
            chosen = gate[
                torch.arange(index.numel(), device=base.z.device), chosen_local
            ]
        elif args.preimage_mode in ("joint_rank", "objective_joint"):
            distance = (
                candidate_z.unsqueeze(0) - output.refined.unsqueeze(1)
            ).square().sum(2)
            contrast_order = contrast_value.argsort(dim=1)
            fidelity_order = (-distance).argsort(dim=1)
            ordinal = torch.arange(
                candidate_indices.numel(), device=base.z.device
            ).expand_as(contrast_order)
            contrast_rank = torch.empty_like(contrast_order)
            fidelity_rank = torch.empty_like(fidelity_order)
            contrast_rank.scatter_(1, contrast_order, ordinal)
            fidelity_rank.scatter_(1, fidelity_order, ordinal)
            denominator = max(1, candidate_indices.numel() - 1)
            contrast_score = contrast_rank.float() / denominator
            fidelity_score = fidelity_rank.float() / denominator
            contrast_weight = float(args.preimage_contrast_weight)
            if args.preimage_mode == "joint_rank":
                joint_score = (
                    contrast_weight * contrast_score
                    + (1.0 - contrast_weight) * fidelity_score
                )
            else:
                objective_weight = float(args.preimage_objective_weight)
                fidelity_weight = 1.0 - contrast_weight - objective_weight
                if min(contrast_weight, objective_weight, fidelity_weight) < 0:
                    raise ValueError(
                        "preimage weights must be non-negative and sum to at most one"
                    )
                direction, midpoint = cross_mode_references(
                    base.z[index], bundle.anchors.center
                )
                projection = (
                    (candidate_z.unsqueeze(0) - midpoint.unsqueeze(1))
                    * direction.unsqueeze(1)
                ).sum(2)
                direction_utility = -F.softplus(-args.temperature * projection)
                target_distance = (
                    candidate_z.unsqueeze(0) - base.z[index].unsqueeze(1)
                ).square().sum(2)

                direction_score = normalized_rows(direction_utility)
                distance_score = normalized_rows(target_distance)
                if float(args.alpha) <= 0 and float(args.beta) <= 0:
                    raise ValueError("alpha and beta cannot both be zero")
                # alpha,beta are independently searched in [0,1].  Dividing by
                # their sum would collapse every common rescaling (e.g. 0.1/0.1
                # and 1/1) to the same score.  The fixed maximum coefficient sum
                # keeps the score bounded while preserving absolute magnitudes.
                objective_score = (
                    float(args.alpha) * direction_score
                    + float(args.beta) * distance_score
                ) / 2.0
                joint_score = (
                    contrast_weight * contrast_score
                    + fidelity_weight * fidelity_score
                    + objective_weight * objective_score
                )
            diversity_topk = max(1, int(getattr(args, "preimage_diversity_topk", 1)))
            diversity_topk = min(diversity_topk, candidate_indices.numel())
            if diversity_topk == 1:
                chosen = joint_score.argmax(1)
            else:
                top = joint_score.topk(
                    diversity_topk, dim=1, largest=True, sorted=True
                ).indices
                offsets = (
                    index * 104729 + int(args.seed) * 13007
                ).remainder(diversity_topk)
                chosen = top[
                    torch.arange(index.numel(), device=base.z.device), offsets
                ]
        else:
            raise ValueError(f"unknown preimage mode: {args.preimage_mode}")
        source = candidate_indices[chosen]
        contrast = contrast_value[
            torch.arange(index.numel(), device=base.z.device), chosen
        ]
        selected_features = data.x[source]
        blend_weight = float(getattr(args, "preimage_target_blend_weight", 0.0))
        if blend_weight:
            if not 0.0 <= blend_weight <= 1.0:
                raise ValueError("preimage_target_blend_weight must be in [0,1]")
            nearest_source = candidate_indices[euclidean.argmin(1)]
            selected_features = (
                (1.0 - blend_weight) * selected_features
                + blend_weight * data.x[nearest_source]
            )
        features.append(selected_features.cpu())
        sources.append(source.cpu())
        scores.append(contrast.cpu())
        refined_rows.append(output.refined.cpu())
    return {
        "target_nodes": targets,
        "features": torch.cat(features),
        "attachments": targets.reshape(-1, 1),
        "feature_source": torch.cat(sources),
        "feature_score": torch.cat(scores),
        "refined": torch.cat(refined_rows),
        "tau": bundle.tau[targets.to(base.z.device)].cpu(),
    }


def train_and_generate(
    context,
    targets: torch.Tensor,
    config: dict,
    method_seed: int,
    cli,
    base: SeedBase | None = None,
    geometry_cache: dict | None = None,
):
    started = time.perf_counter()
    base = base or prepare_seed_base(context, method_seed, config)
    args = configure_args(context.args, config, method_seed)
    geometry_cache = geometry_cache if geometry_cache is not None else {}
    bundle = prepare_geometry_bundle(
        context, base, args, cli.knn_batch_size, geometry_cache
    )
    seed_setup(method_seed)
    np.random.seed(method_seed)
    random.seed(method_seed)
    if args.refinement_mode == "objective_guided":
        attacker = ObjectiveGuidedMSGNIA(
            bundle.anchors.center,
            alpha=args.alpha,
            beta=args.beta,
            direction_temperature=args.temperature,
            attention_temperature=args.attention_temperature,
        ).to(context.device)
        history = []
    elif args.refinement_mode == "learned_mlp":
        attacker = MSGNIA(args.latent_dim, args.hidden_dim).to(context.device)
        history = train_attacker(attacker, base.z, bundle, args)
    else:
        raise ValueError(f"unknown refinement mode: {args.refinement_mode}")
    records = generate_features(
        context.data,
        targets,
        base,
        attacker,
        bundle,
        args,
        cli.generation_batch_size,
    )
    return records, {
        "attack_history": history,
        "geometry": bundle.geometry_metadata,
        "elapsed_seconds": time.perf_counter() - started,
    }
