import argparse


def parse_args():
    parser = argparse.ArgumentParser(description='MSGNIA training and testing')
    parser.add_argument('--mode', choices=('train', 'test'), default='train')
    parser.add_argument('--dataset', choices=('Cora', 'Citeseer', 'Pubmed', 'Flickr'), default='Cora')
    parser.add_argument('--root', default='./data')
    parser.add_argument('--device-id', type=int, default=0)
    parser.add_argument('--no-cuda', action='store_true')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--architecture', choices=('gcn', 'gat', 'graphsage'), default='gcn')
    parser.add_argument('--checkpoint-dir', default='./checkpoints')
    parser.add_argument('--config', help='JSON file containing MSGNIA parameter overrides')
    parser.add_argument('--vgae-epochs', type=int, default=100)
    parser.add_argument('--victim-epochs', type=int, default=400)
    parser.add_argument('--victim-patience', type=int, default=50)
    parser.add_argument('--eval-max-targets', type=int)
    parser.add_argument('--knn-batch-size', type=int, default=512)
    parser.add_argument('--generation-batch-size', type=int, default=128)
    parser.add_argument('--detector-epochs', type=int, default=100)
    parser.add_argument('--contamination', type=float, default=0.01)
    parser.add_argument('--without-od', action='store_true')
    args = parser.parse_args()
    if not 0 < args.contamination < 0.5:
        parser.error('--contamination must be between 0 and 0.5')
    if args.eval_max_targets is not None and args.eval_max_targets < 1:
        parser.error('--eval-max-targets must be positive')
    return args
