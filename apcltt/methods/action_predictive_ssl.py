import torch
from torch import nn
from torch.nn import functional as F


class MLPHead(nn.Module):
    def __init__(self, n, in_feature, hidden_feature, out_feature, bias=False):
        super().__init__()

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


class ActionPredictiveSSL:
    """
    Action-conditioned latent prediction.

    Learns:
        q([h_t, m(a_t,t')]) -> p(h_t')

    rather than:
        m(a_t,t') <-> r([h_t, h_t'])
    """

    def __init__(self, cfg, model, fabric, *args, **kwargs):
        self.weight = cfg.weight
        self.temperature = cfg.temperature
        self.fabric = fabric

        self.num_input = cfg.num_input
        self.action_size = getattr(cfg, "action_size", 2)
        self.shuffle_action = getattr(cfg, "shuffle_action", False)
        self.zero_action = getattr(cfg, "zero_action", False)

        # m_eta(a)
        model.add_module(
            "action_encoder",
            MLPHead(
                cfg.num_layers,
                self.action_size,
                cfg.num_hidden,
                cfg.num_output,
            )
        )

        # q_psi([h_t, e_a])
        model.add_module(
            "transition_predictor",
            MLPHead(
                cfg.num_layers,
                cfg.num_input + cfg.num_output,
                cfg.num_hidden,
                cfg.num_output,
            )
        )

        # p_omega(h_t')
        model.add_module(
            "target_projection",
            MLPHead(
                cfg.num_layers,
                cfg.num_input,
                cfg.num_hidden,
                cfg.num_output,
            )
        )

        # Training metric accumulators
        self.loss_store = self.fabric.to_device(torch.zeros((1,)))
        self.loss_cpt = 1e-5

        self.acc_store = self.fabric.to_device(torch.zeros((1,)))
        self.acc_cpt = 1e-5

    def transition_loss(self, pred, target):
        """
        One-directional InfoNCE:
            pred_i should retrieve target_i among all targets in the batch.

        pred:   [B, D]
        target: [B, D]
        """

        pred, target = self.fabric.all_gather(
            (pred, target),
            sync_grads=True
        )

        pred = pred.reshape(-1, pred.shape[-1])
        target = target.reshape(-1, target.shape[-1])

        pred = F.normalize(pred, dim=1)
        target = F.normalize(target, dim=1)

        logits = pred @ target.T
        logits = logits / self.temperature

        labels = torch.arange(
            logits.shape[0],
            device=logits.device
        )

        loss = F.cross_entropy(
            logits,
            labels
        )

        acc = (
            logits.argmax(dim=1) == labels
        ).float().mean()

        return loss, acc

    def __call__(self, model, out, action, *args, **kwargs):
        """
        out[0] = h_t
        out[1] = h_t'
        action = a_t,t'
        """

        h_t = out[0]
        h_tp = out[1]

        action = action.float()

        if self.zero_action:
            action = torch.zeros_like(action)

        elif self.shuffle_action:
            perm = torch.randperm(
                action.shape[0],
                device=action.device
            )
            action = action[perm]

        e_a = model.action_encoder(action)

        pred = model.transition_predictor(
            torch.cat(
                [h_t, e_a],
                dim=1
            )
        )

        target = model.target_projection(h_tp)

        # InfoNCE loss + top-1 retrieval accuracy
        loss, acc = self.transition_loss(
            pred,
            target
        )

        weighted_loss = self.weight * loss

        # Accumulate training metrics for this epoch
        self.loss_store += weighted_loss.detach()
        self.acc_store += acc.detach()

        self.loss_cpt += 1
        self.acc_cpt += 1

        return weighted_loss

    @torch.no_grad()
    def eval(self, *args, **kwargs):
        """
        Return training metrics accumulated since the previous call
        and reset the accumulators.

        action_loss:
            Mean action-conditioned InfoNCE loss.

        action_acc:
            Mean top-1 retrieval accuracy. For each predicted future
            representation, checks whether the corresponding true
            future representation is the highest-scoring target.
        """

        out = {
            "action_loss": self.loss_store.item() / self.loss_cpt,
            "action_acc": self.acc_store.item() / self.acc_cpt,
        }

        # Reset accumulators for the next epoch
        self.loss_store[:] = 0
        self.acc_store[:] = 0

        self.loss_cpt = 1e-5
        self.acc_cpt = 1e-5

        return out