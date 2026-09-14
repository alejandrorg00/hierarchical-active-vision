import torch
from torch import nn


class SimCLR(nn.Module):
    def __init__(self, fabric, temperature):
        """Initialize the SimCLR_TT_Loss class"""
        super(SimCLR, self).__init__()
        self.fabric = fabric
        self.temperature = temperature

    def forward(self, x, x_pair):
        """
        Given a positive pair, we treat the other 2(N − 1)
        augmented examples within a minibatch as negative examples.
        to control for negative samples we just cut off losses
        """


        z_pos, z_pos2= self.fabric.all_gather((x, x_pair), sync_grads=True)
        z_pos = z_pos.view(-1, z_pos.shape[2])
        z_pos2 = z_pos2.view(-1, z_pos2.shape[2])


        z = torch.cat((z_pos, z_pos2), dim=0)
        sim = torch.nn.functional.cosine_similarity(z.unsqueeze(1), z.unsqueeze(0), dim=2) / self.temperature
        # get the entries corresponding to the positive pairs
        sim_i_j = torch.diag(sim, sim.shape[0]//2)
        sim_j_i = torch.diag(sim, -sim.shape[0]//2)


        positive_samples = torch.cat((sim_i_j, sim_j_i), dim=0).reshape(-1, 1)
        N = positive_samples.shape[0]
        logits = sim.flatten()[1:].view(N-1, N+1)[:,:-1].reshape(N, N-1)
        negative_loss = torch.logsumexp(logits, dim=1,keepdim=True)

        return -positive_samples.mean() + negative_loss.mean()