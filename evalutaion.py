import math

import torch
from torch_geometric.data import Data

from oulier_detector.mlpae import CleanMLPAE
from utils import seed_setup


def metrics(labels, reference, predictions):
    correct = reference.eq(labels)
    return {
        'mcr': float(predictions.ne(labels).float().mean()),
        'asr': float((correct & predictions.ne(labels)).sum()) / max(1, int(correct.sum())),
    }


@torch.no_grad()
def predict(model, data, targets, features, removed=None, detected=None):
    predictions = []
    n = data.num_nodes
    for position, target in enumerate(targets.tolist()):
        edge = data.edge_index
        if removed is not None:
            keep = torch.ones(n, dtype=torch.bool, device=data.x.device)
            keep[removed[position]] = False
            edge = edge[:, keep[edge[0]] & keep[edge[1]]]
        x = data.x
        if detected is None or not bool(detected[position]):
            x = torch.cat((x, features[position:position + 1].to(x.device)), dim=0)
            extra = torch.tensor([[target, n], [n, target]], device=x.device)
            edge = torch.cat((edge, extra), dim=1)
        predictions.append(model(x, edge)[target].argmax().cpu())
    return torch.stack(predictions)


def evaluate(model, data, records, args):
    targets = records['target_nodes'].long().cpu()
    features = records['features'].float().cpu()
    if args.eval_max_targets is not None:
        targets, features = targets[:args.eval_max_targets], features[:args.eval_max_targets]
    with torch.no_grad():
        clean = model(data.x, data.edge_index).argmax(1)[targets.to(data.x.device)].cpu()
    labels = data.y[targets.to(data.x.device)].cpu()
    predictions = predict(model, data, targets, features)
    result = {'target_count': targets.numel(), 'clean_mcr': float(clean.ne(labels).float().mean()),
              'before_od': metrics(labels, clean, predictions)}
    if args.without_od:
        return result
    seed_setup(0)
    clean_x = data.x.detach().cpu()
    historical_count = min(features.size(0), max(1, math.ceil(args.contamination * clean_x.size(0))))
    order = torch.randperm(features.size(0), generator=torch.Generator().manual_seed(0))[:historical_count]
    reference_x = torch.cat((clean_x, features[order]), dim=0)
    empty_edges = torch.empty((2, 0), dtype=torch.long)
    detector = CleanMLPAE(epochs=args.detector_epochs, gpu=-1 if args.no_cuda else args.device_id)
    detector.fit(Data(x=reference_x, edge_index=empty_edges))
    reference_scores = torch.as_tensor(detector.decision_function(Data(x=reference_x, edge_index=empty_edges)))
    generated_scores = torch.as_tensor(detector.decision_function(Data(x=features, edge_index=empty_edges)))
    count = max(1, math.ceil(args.contamination * (reference_x.size(0) + 1)))
    detected, removed = [], []
    for target, score in zip(targets.tolist(), generated_scores):
        scores = torch.cat((reference_scores.clone(), score.reshape(1)))
        scores[target] = -torch.inf
        selected = torch.argsort(scores, descending=True, stable=True)[:count]
        detected.append(bool(selected.eq(reference_x.size(0)).any()))
        removed.append(selected[selected < clean_x.size(0)].to(data.x.device))
    detected = torch.tensor(detected)
    sanitized_clean = predict(model, data, targets, features, removed, torch.ones_like(detected))
    defended = predict(model, data, targets, features, removed, detected)
    result['after_od'] = {
        **metrics(labels, sanitized_clean, defended),
        'csr': float((~detected).float().mean()),
        'defense_clean_mcr': float(sanitized_clean.ne(labels).float().mean()),
        'historical_node_count': historical_count,
    }
    return result
