# coding: utf-8
import torch
import torch.utils.data as Data
from torch.utils.tensorboard import SummaryWriter
import os
import shutil
from datetime import datetime
from tqdm import tqdm
from utils import *
from model.atkgen import ConvexNavigator
from evalutaion import evaluate_attack_success
import gc
import time

class AdaptiveLagrangianWeight:
    def __init__(self, epsilon, lr_lambda=0.005, initial_lambda=0.01, device='cpu'):

        self.epsilon = epsilon
        self.lr_lambda = lr_lambda
        self.lambd = torch.tensor(initial_lambda, device=device, requires_grad=False)

    def update(self, current_constraint_val):
        """
        current_constraint_val: 通常是 batch 中 z_inj 的平均模长
        """
        constraint_violation = current_constraint_val.detach() - self.epsilon
        
        self.lambd += self.lr_lambda * constraint_violation
        
        self.lambd = torch.clamp(self.lambd, min=1e-4, max=100.0)
        
        return self.lambd.item() 

def calculate_intrinsic_epsilon(h_mu, train_mask):
    z_train = h_mu[train_mask] # [N_train, latent_dim]
    
    norms = torch.norm(z_train, p=2, dim=-1)
    
    avg_norm = norms.mean().item()
    std_norm = norms.std().item()
    
    epsilon = avg_norm
    
    print(f"--- Manifold Geometry Analysis ---")
    print(f"Latent Space Mean Radius: {avg_norm:.4f}")
    print(f"Latent Space Std: {std_norm:.4f}")
    print(f"Setting Adaptive Epsilon to: {epsilon:.4f}")
    
    return epsilon

def log_loss(total, convex, mse, l1, mag, writer, epoch):
    writer.add_scalar('Loss/Total', total, epoch)
    writer.add_scalar('Loss/convex', convex, epoch)
    writer.add_scalar('Loss/mse', mse, epoch)
    writer.add_scalar('Loss/l1', l1, epoch)
    writer.add_scalar('Loss/mag', mag, epoch)
    writer.add_scalars('Loss/Combined', {
        'total': total,
        'convex': convex,
        'mse': mse,
        'l1': l1,
        'mag': mag,
    }, epoch)

def log_model_parameters(model, writer, epoch):
    for name, param in model.named_parameters():
        writer.add_histogram(name, param.data.cpu().numpy(), epoch)

def target_attack_baseline(data, device, args, camouflage_model, global_centroids, edge_budge=1, node_budge=1):
    epochs = args.aepochs
    batch_size = args.batch_size
    x = data.x.clone().to(device)
    train_idx = data.idx_train
    train_y = data.y[data.idx_train]
    train_edge_index = data.train_edge_index.clone().to(device)

    train_dataset = Data.TensorDataset(train_idx.cpu(), train_y.cpu())
    train_loader = Data.DataLoader(dataset=train_dataset, batch_size=batch_size, num_workers=8, shuffle=True)

    camouflage_model.eval()
    with torch.no_grad():
        h_all = camouflage_model.encode(x, data.train_adj.to_sparse_csr())[0]
        h_train = h_all[data.idx_train]

    navigator = ConvexNavigator(input_dim=args.latent_dim, num_global_anchors=global_centroids.size(0), hidden_dim=512).to(device)
    optimizer = torch.optim.Adam(navigator.parameters(), lr=args.alr, weight_decay=args.awd)

    ### tensorboard    
    log_dir = "./logs/"
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    log_path = os.path.join(log_dir, f"attack_experiment")
    #if os.path.exists(log_path):
    #    shutil.rmtree(log_path)
    #writer = SummaryWriter(log_dir=log_path)
    now = datetime.now()
    now = now.strftime("%Y-%m-%d-%H-%M-%S")

    with open(f'output_{now}.txt', 'a', encoding='utf-8') as f:
        f.write(f"{args}\n")

    best_mcr = 0.0
    base_dir = "./checkpoints/navigation/"
    if not os.path.exists(base_dir):
        os.makedirs(base_dir)

    alpha = args.alpha
    beta = args.beta
    patience = 10
    wait = 0
    best_loss = float('inf')
    for epoch in (range(epochs)):
        navigator.train()
        total_loss_epoch = 0.0
        convex_loss_epoch = 0.0
        mse_loss_epoch = 0.0
        l1_loss_epoch = 0.0
        count = 0
        for batch in train_loader:
            optimizer.zero_grad()
            batch_idx, _ = batch
            h_target = h_all[batch_idx]
            local_anchors = navigator.get_local_anchors(h_all, batch_idx, data.train_edge_index)
            z_inj, centroids = navigator(h_target, global_centroids, local_anchors)
            '''if count == 0:
                print(z_base)'''
            with torch.no_grad():
                dists = torch.norm(h_target.unsqueeze(1) - global_centroids.unsqueeze(0), p=2, dim=-1) # [B, K]
                target_idx = torch.argmax(dists, dim=-1) # [B]
                c_target = global_centroids[target_idx] # [B, D]
            x_inj = camouflage_model.decoder(z_inj)
            x_anchor = camouflage_model.decoder(c_target)
            loss_mag = F.relu(1.0 - torch.norm(x_inj, p=2, dim=-1)).mean()
            loss_l1 = F.mse_loss(x_inj, data.x[batch_idx]) * 100
            loss_mse = F.mse_loss(z_inj, h_target)
            loss_convex = navigator.compute_logistic_contrastive_loss(z_inj, h_target, centroids)

            loss = alpha*loss_convex - beta*loss_mse
            loss.backward()
            optimizer.step()
            total_loss_epoch += loss.item()
            convex_loss_epoch += loss_convex.item()
            mse_loss_epoch += loss_mse.item()
            l1_loss_epoch += loss_l1.item()
            count += 1

        total_loss_epoch /= count
        convex_loss_epoch /= count
        mse_loss_epoch /= count
        l1_loss_epoch /= count
        #log_model_parameters(navigator, writer, epoch)
        #total_loss_epoch /= len(train_idx)
        #log_loss(total=total_loss_epoch, convex=convex_loss_epoch, mse=mse_loss_epoch, l1=l1_loss_epoch, mag=loss_mag, writer=writer, epoch=epoch+1)

        if (epoch+1) % 1 == 0:
            print(f"Epoch {epoch}: Loss = {total_loss_epoch:.8f}")
            if total_loss_epoch < best_loss:
                best_loss = total_loss_epoch
                wait = 0
            else:
                wait += 1
                if wait >= patience:
                    print("Early stopping triggered.")
                    break
        if (epoch+1) % 10 == 0:
            target_test_nodes = data.idx_val[100:200]
            test_asr, test_mcr = evaluate_attack_success(navigator, camouflage_model, data, target_test_nodes, global_centroids ,device, args, victim='gcn')
            #writer.add_scalar('Test ASR/ATK_Epoch', test_asr, epoch)
            #writer.add_scalar('Test MCR/ATK_Epoch', test_mcr, epoch)
            with open(f'output_{now}.txt', 'a', encoding='utf-8') as f:
                f.write(f"Epoch {epoch}: Val ASR = {test_asr * 100:.2f}%, Val MCR = {test_mcr * 100:.2f}%\n")
            #print(f"Epoch {epoch}: Test ASR = {test_asr * 100:.2f}%, Test MCR = {test_mcr * 100:.2f}%")
            if test_mcr > best_mcr:
                best_mcr = test_mcr
                save_path = f"{args.dataset}_{alpha}_{beta}_best_navigation.pth"
                torch.save(navigator.state_dict(), base_dir+save_path)
                print(f"**New best MCR: {best_mcr * 100:.2f}%, model saved.**")
                with open(f'output_{now}.txt', 'a', encoding='utf-8') as f:
                    f.write(f"**New best MCR: {best_mcr * 100:.2f}%, model saved.**\n")
    #writer.close()
    save_path = f"{args.dataset}_{alpha}_{beta}_best_navigation.pth"
    navigator.load_state_dict(torch.load(base_dir+save_path))
    navigator.eval()
    if args.dataset == 'Flickr' :
        target_test_nodes = data.idx_test[:200]
    else:
        target_test_nodes = data.idx_test
    test_asr, test_mcr, cam = evaluate_attack_success(navigator, camouflage_model, data, target_test_nodes, global_centroids ,device, args, victim='gcn',mode='test')
    print(f"Test ASR = {test_asr * 100:.2f}%, Test MCR = {test_mcr * 100:.2f}%, Test Camouflage Rate = {(1-cam) * 100:.2f}%")
    with open(f'output_{now}.txt', 'a', encoding='utf-8') as f:
        f.write(f"Test ASR = {test_asr * 100:.2f}%, Test MCR = {test_mcr * 100:.2f}%, Test Camouflage Rate = {(1-cam) * 100:.2f}%\n")
    

####tensorboard --logdir=logs