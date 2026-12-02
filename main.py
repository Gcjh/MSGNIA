import json
from pathlib import Path
from types import SimpleNamespace

import torch
import torch_geometric.transforms as T
from torch_geometric.datasets import Flickr, Planetoid

import attack
from argument import parse_args
from evalutaion import evaluate
from model.victim_models import build_victim
from utils import global_split, save_largest_connected_graph, seed_setup
from victim.train import train


def load_data(args, device):
    seed_setup(0)
    transform = T.NormalizeFeatures()
    dataset = Flickr(root=f'{args.root}/Flickr', transform=transform) if args.dataset == 'Flickr' else Planetoid(root=args.root, name=args.dataset, transform=transform)
    data = save_largest_connected_graph(dataset[0].to(device), device)
    data, _, _, _ = global_split(data, device, 0.1, 0.1, 0.8, 0)
    return data


def main():
    args = parse_args()
    device = torch.device(f'cuda:{args.device_id}' if torch.cuda.is_available() and not args.no_cuda else 'cpu')
    checkpoint = Path(args.checkpoint_dir) / args.dataset / f'seed_{args.seed}'
    config = {**attack.DEFAULT_CONFIG, 'vgae_epochs': args.vgae_epochs}
    if args.config:
        payload = json.loads(Path(args.config).read_text())
        config.update(payload.get('current_config', payload))
    if args.mode == 'test':
        saved = json.loads((checkpoint / 'args.json').read_text())
        args.root = saved['root']
        if args.config:
            raise ValueError('--config is a training option')
    data = load_data(args, device)
    victim_path = checkpoint / f'victim_{args.architecture}.pt'
    if args.mode == 'train':
        checkpoint.mkdir(parents=True, exist_ok=True)
        model = train(data, args.architecture, args.victim_epochs, args.victim_patience)
        torch.save(model.state_dict(), victim_path)
        base = dict(vars(args))
        base.update(attack_epochs=10, attack_lr=5e-4, attack_weight_decay=0.0,
                    batch_size=16, preimage_gate_fraction=0.01, preimage_minimum_gate_size=5)
        context = SimpleNamespace(data=data, device=device, dataset=args.dataset, args=SimpleNamespace(**base))
        targets = data.idx_test
        if args.eval_max_targets is not None:
            targets = targets[:args.eval_max_targets]
        attack.CACHE_ROOT = Path(args.checkpoint_dir) / 'representation_cache'
        records, history = attack.train_and_generate(context, targets, config, args.seed, args)
        torch.save(records, checkpoint / 'records.pt')
        (checkpoint / 'args.json').write_text(json.dumps(vars(args), indent=2))
        (checkpoint / 'config.json').write_text(json.dumps(config, indent=2))
        (checkpoint / 'training_history.json').write_text(json.dumps(history, indent=2))
        print(f'Saved training files to {checkpoint}', flush=True)
        return
    model = build_victim(args.architecture, data.x.size(1), 128, int(data.y.max()) + 1).to(device)
    model.load_state_dict(torch.load(victim_path, map_location=device, weights_only=True))
    model.eval()
    records = torch.load(checkpoint / 'records.pt', map_location='cpu', weights_only=True)
    result = evaluate(model, data, records, args)
    (checkpoint / f'metrics_{args.architecture}.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
