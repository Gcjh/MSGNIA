# coding: utf-8

import argparse

def parse_args(args=None):
    parser = argparse.ArgumentParser(description='CGNIA')
    ## Environment costruction
    parser.add_argument('--seed', type=int, default=0, help='the seed used in the training')
    parser.add_argument('--no-cuda', action='store_true', default=False, help='Disables CUDA training.')
    parser.add_argument('--device_id', type=int, default=0, help="devicer id")

    ## Datset loading
    parser.add_argument('--root', type=str, default='../data/', help='data root path')
    parser.add_argument('--dataset', type=str, default='Cora', help='Dataset', choices=['Cora','Pubmed','Citeseer','Flickr', 'Reddit2'])
    parser.add_argument('--train', type=float, default=0.1, help="the ratio of nodes trained with labels")
    parser.add_argument('--val', type=float, default=0.1, help="the ratio of validation nodes")
    parser.add_argument('--test', type=float, default=0.8, help="the ratio of test nodes")

    ## Anchor
    parser.add_argument('--k_dense', type=int, default=20, help='the dense anchors')
    parser.add_argument('--k_edge', type=int, default=20, help='the FPS anchors')

    ## Attack
    parser.add_argument('--atk_type', type=str, default='target', help='attack type', choices=['global','target'])
    parser.add_argument('--edge_budge', type=int, default=1, help='the attack edge budge per node')
    parser.add_argument('--node_budge', type=int, default=1, help='the attack node budge per node')
    parser.add_argument('--batch_size', type=int, default=16, help='batchsize')
    parser.add_argument('--alr', type=float, default=5e-4, help="the learning rate of training")
    parser.add_argument('--awd', type=float, default=0, help="the weight decay of training")
    parser.add_argument('--aepochs', type=int, default=100, help="the epochs of training")
    parser.add_argument('--pool', type=str, default='mean', help="input pooling strategy", choices=['sum','mix', 'mean', 'max'])

    ## Camouflage
    parser.add_argument('--cload', action='store_true', default=False, help="load camouflage model")
    parser.add_argument('--clr', type=float, default=1e-3, help="the learning rate of training")
    parser.add_argument('--cwd', type=float, default=5e-4, help="the weight decay of training")
    parser.add_argument('--cepochs', type=int, default=100, help="the epochs of training")

    ## Genral
    parser.add_argument('--hidden_dim', type=int, default=128, help='hidden dimension') ###critical
    parser.add_argument('--latent_dim', type=int, default=32, help='latent dimension')  ###critical

    parser.add_argument('--alpha', type=float, default=1.0, help="alpha parameter")
    parser.add_argument('--beta', type=float, default=1.0, help="beta parameter")

    return parser.parse_args(args)
