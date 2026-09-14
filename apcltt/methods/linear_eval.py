import torch
from torch.nn import functional as F
from torch import nn


class OnlineLinearEval:

    def __init__(self, cfg, model, fabric, n_classes, *args, **kwargs):
        self.args = args
        self.fabric = fabric

        self.losses = self.fabric.to_device(torch.zeros((1,)))
        self.train_accs = self.fabric.to_device(torch.zeros((1,)))
        self.cpt = 1e-5

        model.add_module(
            "sup_lin",
            nn.Linear(cfg.num_input, n_classes)
        )

    def __call__(self, model, out, action, label, *args, **kwargs):

        # Detach backbone representations so the supervised
        # linear probe does not train the backbone.
        inputs = [
            r.detach()
            for r in out
            if r is not None
        ]

        lin_net = model.get_submodule("sup_lin")

        y1 = lin_net(inputs[0])
        y2 = lin_net(inputs[1])

        # Supervised linear-probe loss over both views
        l = (
            0.5 * F.cross_entropy(y1, label)
            + 0.5 * F.cross_entropy(y2, label)
        )

        # Training accuracy over both views
        acc1 = (
            y1.argmax(dim=1) == label
        ).float().mean()

        acc2 = (
            y2.argmax(dim=1) == label
        ).float().mean()

        train_acc = 0.5 * (acc1 + acc2)

        # Accumulate metrics during the current epoch
        self.losses += l.detach()
        self.train_accs += train_acc.detach()
        self.cpt += 1

        return l

    @torch.no_grad()
    def eval(self, model, f_l_test=None):

        results = {}

        # ---------------------------------------------------
        # Training metrics accumulated during this epoch
        # ---------------------------------------------------
        results["train_loss"] = (
            self.losses.item() / self.cpt
        )

        results["train_acc"] = (
            self.train_accs.item() / self.cpt
        )

        # Reset training accumulators for next epoch
        self.losses[:] = 0
        self.train_accs[:] = 0
        self.cpt = 1e-5

        # ---------------------------------------------------
        # Test metric
        # ---------------------------------------------------
        if f_l_test is not None:

            output = model.sup_lin(
                f_l_test["features"]
            )

            corrects = (
                output.argmax(dim=-1)
                == f_l_test["labels"]
            )

            results["test_acc"] = (
                corrects.float().mean().item()
            )

        return results