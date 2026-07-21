import torch
import torch.nn.functional as F
import torch_geometric.transforms as T
from torch_geometric.datasets import Planetoid, Flickr, Reddit2
import numpy as np
from tqdm import tqdm
import argparse
from copy import deepcopy
import sys
sys.path.append('/home/admin/Graph_attack/C-GNIA-Ver2')
from utils import *
from model.gcn import GCN

def parse_args():
    parser = argparse.ArgumentParser(description='Graph Attack with Gradient Conflict Monitoring')

    parser.add_argument('--dataset', type=str, default='Cora', choices=['Cora', 'Citeseer', 'Pubmed', 'Flickr', 'Reddit2'], help='Dataset name')
    parser.add_argument('--root', type=str, default='../../data/', help='Data root directory')
    parser.add_argument('--device_id', type=int, default=0, help='GPU device ID')

    parser.add_argument('--train', type=float, default=0.1, help='Training ratio')
    parser.add_argument('--val', type=float, default=0.1, help='Validation ratio')
    parser.add_argument('--test', type=float, default=0.8, help='Test ratio')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--epochs', type=int, default=400, help='Number of epochs')
    parser.add_argument('--lr', type=float, default=0.01, help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=5e-4, help='Weight decay (L2 regularization)')

    parser.add_argument('--hidden_dim', type=int, default=128, help='Hidden dimension')
    parser.add_argument('--num_layers', type=int, default=2, help='Number of GCN layers')
    parser.add_argument('--dropout', type=float, default=0.5, help='Dropout rate')
    parser.add_argument('--use_ln',  action='store_true', help='use layer normalization')
    parser.add_argument('--layer_norm_first', action='store_true', help='apply layer normalization at the input layer')
    parser.add_argument('--act', type=str, default='relu', choices=['relu', 'elu', 'leaky_relu', 'none'], help='Activation function')

    return parser.parse_args()

def training(args, device, model, optimizer, x, adj, labels, idx_train, idx_val, epochs=200, verbose=False, load=False):

    base_dir = "../checkpoints/victim_model/"
    if not os.path.exists(base_dir):
        os.makedirs(base_dir)
    if load:
        timestamp = f"{args.dataset}_best_GCN.pth"
        save_path = os.path.join(base_dir, timestamp)
        if os.path.exists(save_path):
            print(f"Loading from existed file {save_path} ...")
            state_dict = torch.load(save_path, map_location=torch.device('cpu'))
            model.load_state_dict(state_dict)
            model.to(device)
            model.eval()
            return model
        else :
            print(f"No existed file found in {save_path}, training from scratch ...")
    #timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_path = os.path.join(base_dir, f"{args.dataset}_best_GCN.pth")
    best_acc_val = 0
    for i in tqdm(range(epochs)):
        model.train()
        optimizer.zero_grad()
        output = model(x, adj)
        loss_train = F.cross_entropy(output[idx_train], labels[idx_train])
        loss_train.backward()
        optimizer.step()
        if verbose and i % 10 == 0:
            print('Epoch {}, training loss: {}'.format(i, loss_train.item()))
        
        model.eval()
        output_val = model(x, adj)
        acc_val = accuracy(output_val[idx_val], labels[idx_val])
        if verbose and i % 10 == 0:
            print('Epoch {}, training loss: {}'.format(i, loss_train.item()))
            print("acc_val: {:.2f}".format(acc_val*100))
        if acc_val > best_acc_val:
            best_acc_val = acc_val
            weights = deepcopy(model.state_dict())
            torch.save(model.cpu().state_dict(), save_path)
            model.to(device)
    
    model.load_state_dict(weights)
    with torch.no_grad():
        model.eval()
        output = model(x, adj)
        acc_train = accuracy(output[idx_train], labels[idx_train])
        acc_val = accuracy(output[idx_val], labels[idx_val])
        print("Final results: Training set accuracy= {:.2f}, Validation set accuracy= {:.2f}".format(acc_train*100, acc_val*100))

    return model

def evaluate(model, x, adj, labels, idx_test):
    model.eval()
    with torch.no_grad():
        output = model(x*2, adj)
        acc_test = accuracy(output[idx_test], labels[idx_test])
    return acc_test

def main(seed):
    args = parse_args()
    print(args)

    seed_setup(seed)
    args.seed = seed

    device = torch.device(('cuda:{}' if torch.cuda.is_available() else 'cpu').format(args.device_id))

    transform = T.Compose([T.NormalizeFeatures()])
    
    if args.dataset == 'Flickr':
        dataset = Flickr(root=args.root + 'Flickr/', transform=transform)
    elif args.dataset == 'Reddit2':
        dataset = Reddit2(root=args.root + 'Reddit2/', transform=transform)
    else:
        dataset = Planetoid(root=args.root, name=args.dataset, transform=transform)
    
    data = dataset[0].to(device)

    data = save_largest_connected_graph(data, device)

    data, idx_train, idx_val, idx_test = global_split(
        data, device, args.train, args.val, args.test, args.seed
    )

    backbone = GCN(nfeat=data.x.shape[1], nhid=args.hidden_dim, nclass=data.y.unique().shape[0],
                   layer=args.num_layers, dropout=args.dropout, act=args.act).to(device)
    optimizer = torch.optim.Adam(backbone.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    backbone = training(args, device, backbone, optimizer, data.x, data.adj, data.y, idx_train, idx_val, epochs=args.epochs, verbose=False, load=True)

    test_acc = evaluate(backbone, data.x, data.adj, data.y, idx_test)
    print("Seed={}: Test set accuracy= {:.2f}".format(seed, test_acc*100))
    return test_acc.item(), args

if __name__ == "__main__":
    results = []
    for seed in range(0, 1):
        re, args = main(seed)
        results.append(re)
    print("\n==================== Final Results ====================")
    print("Average Test Accuracy over 10 runs: {:.2f} ± {:.2f}".format(np.mean(results)*100, np.std(results)*100))

    '''with open('output.txt', 'a', encoding='utf-8') as f:
        f.write("Args:{}\n".format(args))
        f.write("Average Test Accuracy over 10 runs: {:.2f} ± {:.2f}\n".format(np.mean(results)*100, np.std(results)*100))'''