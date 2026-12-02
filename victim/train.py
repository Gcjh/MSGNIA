from copy import deepcopy

import torch
import torch.nn.functional as F

from model.victim_models import build_victim
from utils import seed_setup


def train(data, architecture, epochs=400, patience=50):
    seed_setup(0)
    model = build_victim(architecture, data.x.size(1), 128, int(data.y.max()) + 1).to(data.x.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
    best_accuracy, stale, best_state = -1.0, 0, None
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = model(data.x, data.train_edge_index)
        loss = F.cross_entropy(logits[data.idx_train], data.y[data.idx_train])
        loss.backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            logits = model(data.x, data.val_edge_index)
            accuracy = float(logits[data.idx_val].argmax(1).eq(data.y[data.idx_val]).float().mean())
        if accuracy > best_accuracy:
            best_accuracy, stale = accuracy, 0
            best_state = deepcopy(model.state_dict())
        else:
            stale += 1
        if epoch == 0 or (epoch + 1) % 25 == 0:
            print(f'[VICTIM] epoch={epoch + 1} loss={float(loss):.6f} val_accuracy={accuracy:.4f}', flush=True)
        if stale >= patience:
            break
    if best_state is None:
        raise ValueError('victim-epochs must be positive')
    model.load_state_dict(best_state)
    return model.eval()
