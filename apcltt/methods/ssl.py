
import torch
from torch import nn

from losses.simclr import SimCLR


class MLPHead(nn.Module):
    def __init__(self, n, in_feature, hidden_feature, out_feature, *args, bias=False, **kwargs):
        super().__init__(*args, **kwargs)
        layers = []
        for i in range(n):
            in_f = in_feature if i == 0 else hidden_feature
            layers.append(nn.Linear(in_f, hidden_feature, bias=bias))
            layers.append(nn.BatchNorm1d(hidden_feature))
            layers.append(nn.ReLU(inplace=True))
        layers.append(nn.Linear(hidden_feature, out_feature))
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)


class SSL():

    def __init__(self, cfg, model, fabric, *args, **kwargs):

        model.add_module("projection", MLPHead(cfg.num_layers, cfg.num_input, cfg.num_hidden, cfg.num_output))

        self.fabric = fabric
        self.loss = SimCLR(fabric, cfg.temperature)
        self.weight = cfg.weight

        self.loss_store = self.fabric.to_device(torch.zeros((1,)))
        self.loss_cpt = 1e-5


    @torch.no_grad()
    def eval(self, *args, **kwargs):
        dict = {"ssl_loss": self.loss_store.item()/self.loss_cpt}
        self.loss_store[:], self.loss_cpt = 0, 1e-5
        return dict

    # def __call__(self, model, out, *args, **kwargs):
    #     proj = [model.projection(o) for o in out]
    #     loss = self.loss(proj[0], proj[1]).mean()

    #     self.loss_store = self.loss_store + loss.detach()
    #     self.loss_cpt += 1

    #     return self.weight*loss
    
    def __call__(self, model, out, *args, **kwargs):
        proj = [model.projection(o) for o in out]
    
        # losses/simclr.py espera [B, K, D]
        # Aquí projection devuelve [B, D], así que añadimos K=1
        if proj[0].ndim == 2:
            proj[0] = proj[0].unsqueeze(1)
        if proj[1].ndim == 2:
            proj[1] = proj[1].unsqueeze(1)
    
        loss = self.loss(proj[0], proj[1]).mean()
    
        self.loss_store = self.loss_store + loss.detach()
        self.loss_cpt += 1
    
        return self.weight * loss