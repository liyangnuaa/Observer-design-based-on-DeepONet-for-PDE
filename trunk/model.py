"""Trainable branch--trunk operators with differentiable analytic spatial jets.

There are no polynomial bases or PCA modes in this module. Both subnetworks
are ordinary trainable tanh MLPs. Trunk coordinates are mapped from [0,1] to
[-1,1], and the corresponding factors 2 and 4 enter its physical derivatives.

Operator.forward_jet returns [batch, points, terms, components]:
  P:     terms=(value, epsilon, vartheta, epsilon_epsilon,
                epsilon_vartheta, vartheta_vartheta), components=1
  delta: terms=(value, x, xx), components=1
  Lw:    terms=(value, x, xx), components=2

For P, the caller supplies the six-term jet of the analytic lifting g.
For Lw, the caller supplies P00; the D=1 boundary identity is imposed by
construction. Neither training losses nor normalization statistics live here.

Run 'python trunk/model.py' for small double-precision self-tests. This does
not train a model or write artifacts.
"""
from __future__ import annotations

import json

import torch
from torch import nn


TERMS = {
    "P": ("value", "epsilon", "vartheta", "epsilon_epsilon",
          "epsilon_vartheta", "vartheta_vartheta"),
    "delta": ("value", "x", "xx"),
    "Lw": ("value", "x", "xx"),
}


def _as_like(value, reference):
    """Preserve autograd connections when moving/casting tensor arguments."""
    if torch.is_tensor(value):
        return value.to(dtype=reference.dtype, device=reference.device)
    return torch.as_tensor(value, dtype=reference.dtype, device=reference.device)


def _initialize(module):
    if isinstance(module, nn.Linear):
        nn.init.xavier_uniform_(module.weight)
        nn.init.zeros_(module.bias)


class BranchNet(nn.Module):
    """Two hidden tanh layers; its inputs may already be normalized."""

    def __init__(self, input_dim, output_dim, hidden=64, *,
                 dtype=torch.float64, device=None):
        super().__init__()
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.net = nn.Sequential(
            nn.Linear(self.input_dim, hidden, dtype=dtype, device=device),
            nn.Tanh(),
            nn.Linear(hidden, hidden, dtype=dtype, device=device),
            nn.Tanh(),
            nn.Linear(hidden, self.output_dim, dtype=dtype, device=device),
        )
        self.apply(_initialize)

    def forward(self, inputs):
        inputs = _as_like(inputs, self.net[0].weight)
        if inputs.ndim == 1:
            inputs = inputs[None, :]
        if inputs.ndim != 2 or inputs.shape[1] != self.input_dim:
            raise ValueError(f"Expected branch input [B,{self.input_dim}]")
        return self.net(inputs)


class TrainableTrunk(nn.Module):
    """Trainable coordinate MLP with analytic, parameter-differentiable jets.

    forward_jet(coords) returns T [Q,R], J [Q,R,d], H [Q,R,d,d], where J/H
    are derivatives with respect to the supplied physical coordinates.
    Parameter gradients can be backpropagated through every returned tensor.
    """

    def __init__(self, coord_dim, rank=32, hidden=64, *,
                 dtype=torch.float64, device=None):
        super().__init__()
        self.coord_dim = int(coord_dim)
        self.rank = int(rank)
        self.net = nn.Sequential(
            nn.Linear(self.coord_dim, hidden, dtype=dtype, device=device),
            nn.Tanh(),
            nn.Linear(hidden, hidden, dtype=dtype, device=device),
            nn.Tanh(),
            nn.Linear(hidden, self.rank, dtype=dtype, device=device),
        )
        self.apply(_initialize)

    def prepare_coords(self, coords):
        coords = _as_like(coords, self.net[0].weight)
        if coords.ndim != 2 or coords.shape[1] != self.coord_dim:
            raise ValueError(f"Expected coordinates [Q,{self.coord_dim}]")
        return coords

    def forward(self, coords):
        coords = self.prepare_coords(coords)
        return self.net(2*coords-1)

    def forward_jet(self, coords):
        coords = self.prepare_coords(coords)
        q, d = coords.shape
        value = 2*coords-1
        jac = (2*torch.eye(d, dtype=coords.dtype, device=coords.device)
               .unsqueeze(0).expand(q, d, d))
        hess = torch.zeros(q, d, d, d, dtype=coords.dtype, device=coords.device)
        for layer in self.net:
            if isinstance(layer, nn.Linear):
                value = layer(value)
                jac = torch.einsum("oi,qid->qod", layer.weight, jac)
                hess = torch.einsum("oi,qide->qode", layer.weight, hess)
            elif isinstance(layer, nn.Tanh):
                value = torch.tanh(value)
                first = 1-value.square()
                second = -2*value*first
                hess = (first[:, :, None, None]*hess
                        + second[:, :, None, None]
                        * jac[:, :, :, None]*jac[:, :, None, :])
                jac = first[:, :, None]*jac
            else:
                raise TypeError(f"Unsupported jet layer: {type(layer).__name__}")
        return value, jac, hess


class Operator(nn.Module):
    """One genuine branch--trunk operator for P, delta, or the two-vector Lw.

    Branch sizes are input_dim -> hidden -> hidden -> rank for P/delta and
    input_dim -> hidden -> hidden -> (2+2*rank) for Lw. The first two Lw
    outputs give a=Lw(0); the remaining outputs give two rank-term expansions.

    The caller must use consistent normalization at training and inference.
    base for P has shape [Q,6], [1,Q,6], or [B,Q,6].
    p00 for Lw is a scalar, [B], or [B,1], with gradients preserved.
    """

    def __init__(self, stage, input_dim, rank=32, hidden=64, *,
                 dtype=torch.float64, device=None):
        super().__init__()
        stage_names = {"p": "P", "delta": "delta", "lw": "Lw"}
        if str(stage).lower() not in stage_names:
            raise ValueError("stage must be P, delta, or Lw")
        self.stage = stage_names[str(stage).lower()]
        self.input_dim = int(input_dim)
        self.rank = int(rank)
        self.hidden = int(hidden)
        self.coord_dim = 2 if self.stage == "P" else 1
        self.components = 2 if self.stage == "Lw" else 1
        self.terms = TERMS[self.stage]
        output_dim = 2+2*self.rank if self.stage == "Lw" else self.rank
        self.branch = BranchNet(self.input_dim, output_dim, hidden,
                                dtype=dtype, device=device)
        self.trunk = TrainableTrunk(self.coord_dim, self.rank, hidden,
                                    dtype=dtype, device=device)
        A = torch.tensor([[.5, 0.], [.2, .7]], dtype=dtype, device=device)
        self.register_buffer("A", A)
        self.register_buffer("C", torch.tensor([6.5, 9.8], dtype=dtype, device=device))
        self.register_buffer("exp_minus_A", torch.matrix_exp(-A))
        self.p1 = .02

    def _base_jet(self, base, batch, points, reference):
        if base is None:
            raise ValueError("P requires the caller-supplied six-term base jet")
        base = _as_like(base, reference)
        if base.ndim == 2:
            base = base[None]
        if (base.ndim != 3 or base.shape[1:] != (points, 6)
                or base.shape[0] not in (1, batch)):
            raise ValueError("P base must have shape [Q,6], [1,Q,6], or [B,Q,6]")
        return base.expand(batch, points, 6)

    def _lw_coefficients(self, branch, p00):
        if p00 is None:
            raise ValueError("Lw requires the caller-supplied P00")
        p00 = _as_like(p00, branch)
        if p00.ndim == 2 and p00.shape[1] == 1:
            p00 = p00[:, 0]
        if p00.ndim == 0:
            p00 = p00.expand(branch.shape[0])
        elif p00.ndim == 1 and p00.shape[0] == 1:
            p00 = p00.expand(branch.shape[0])
        if p00.shape != (branch.shape[0],):
            raise ValueError("P00 must be scalar, [B], or [B,1]")
        a = branch[:, :2]
        b = p00[:, None]*a-self.p1*((a+self.C)@self.exp_minus_A)
        coefficients = branch[:, 2:].reshape(-1, 2, self.rank)
        return a, b, coefficients

    def forward(self, inputs, coords, *, base=None, p00=None):
        """Values only, [B,Q,C]; does not compute derivative jets."""
        coords = self.trunk.prepare_coords(coords)
        branch = self.branch(inputs)
        trunk = self.trunk(coords)
        if self.stage == "Lw":
            a, b, coefficients = self._lw_coefficients(branch, p00)
            N = torch.einsum("bcr,qr->bqc", coefficients, trunk)
            x = coords[None, :, :]
            return ((1-x.square())*a[:, None, :]
                    +(x-x.square())*b[:, None, :]
                    +x.square()*(1-x)*N)
        value = branch@trunk.T
        if self.stage == "P":
            lifting = self._base_jet(base, branch.shape[0], len(coords), value)
            e, t = coords[:, 0], coords[:, 1]
            value = lifting[:, :, 0]+((e-t)*(1-e))[None, :]*value
        return value[:, :, None]

    def forward_jet(self, inputs, coords, *, base=None, p00=None):
        """Physical value/first/second derivatives, [B,Q,K,C]."""
        coords = self.trunk.prepare_coords(coords)
        branch = self.branch(inputs)
        T, J, H = self.trunk.forward_jet(coords)
        if self.stage == "Lw":
            a, b, coefficients = self._lw_coefficients(branch, p00)
            N = torch.einsum("bcr,qr->bqc", coefficients, T)
            Nd = torch.einsum("bcr,qr->bqc", coefficients, J[:, :, 0])
            Ndd = torch.einsum("bcr,qr->bqc", coefficients, H[:, :, 0, 0])
            x = coords[None, :, :]
            aa, bb = a[:, None, :], b[:, None, :]
            f = x.square()*(1-x)
            df = 2*x-3*x.square()
            ddf = 2-6*x
            value = (1-x.square())*aa+(x-x.square())*bb+f*N
            first = -2*x*aa+(1-2*x)*bb+df*N+f*Nd
            second = -2*aa-2*bb+ddf*N+2*df*Nd+f*Ndd
            return torch.stack((value, first, second), dim=2)
        value = torch.einsum("br,qr->bq", branch, T)
        first = torch.einsum("br,qrd->bqd", branch, J)
        second = torch.einsum("br,qrde->bqde", branch, H)
        if self.stage == "delta":
            return torch.stack((value, first[:, :, 0], second[:, :, 0, 0]), dim=2)[:, :, :, None]
        lifting = self._base_jet(base, branch.shape[0], len(coords), value)
        e, t = coords[:, 0], coords[:, 1]
        factor = ((e-t)*(1-e))[None, :]
        factor_e = (1-2*e+t)[None, :]
        factor_t = (e-1)[None, :]
        Ne, Nt = first[:, :, 0], first[:, :, 1]
        correction = torch.stack((
            factor*value,
            factor_e*value+factor*Ne,
            factor_t*value+factor*Nt,
            -2*value+2*factor_e*Ne+factor*second[:, :, 0, 0],
            value+factor_e*Nt+factor_t*Ne+factor*second[:, :, 0, 1],
            2*factor_t*Nt+factor*second[:, :, 1, 1],
        ), dim=2)
        return (lifting+correction)[:, :, :, None]


def _autograd_jet(value, coords, stage):
    """Small independent reference for tests, not a training implementation."""
    batches, points, components = value.shape
    terms = len(TERMS[stage])
    expected = torch.zeros(batches, points, terms, components,
                           dtype=value.dtype, device=value.device)
    expected[:, :, 0, :] = value.detach()
    for b in range(batches):
        for c in range(components):
            grad = torch.autograd.grad(value[b, :, c].sum(), coords,
                                       create_graph=True, retain_graph=True)[0]
            hessian_rows = [
                torch.autograd.grad(grad[:, axis].sum(), coords,
                                    create_graph=True, retain_graph=True)[0]
                for axis in range(coords.shape[1])
            ]
            if stage == "P":
                expected[b, :, 1, c] = grad[:, 0].detach()
                expected[b, :, 2, c] = grad[:, 1].detach()
                expected[b, :, 3, c] = hessian_rows[0][:, 0].detach()
                expected[b, :, 4, c] = hessian_rows[0][:, 1].detach()
                expected[b, :, 5, c] = hessian_rows[1][:, 1].detach()
            else:
                expected[b, :, 1, c] = grad[:, 0].detach()
                expected[b, :, 2, c] = hessian_rows[0][:, 0].detach()
    return expected


def self_test():
    """Validate values, chain-rule jets, hard boundaries and weight gradients."""
    torch.manual_seed(20261203)
    torch.set_num_threads(1)
    report = {}
    for coord_dim in (1, 2):
        trunk = TrainableTrunk(coord_dim, rank=4, hidden=7)
        coords = torch.rand(3, coord_dim, dtype=torch.float64, requires_grad=True)
        value = trunk(coords)
        T, J, H = trunk.forward_jet(coords)
        Jref = torch.zeros_like(J)
        Href = torch.zeros_like(H)
        for r in range(trunk.rank):
            g = torch.autograd.grad(value[:, r].sum(), coords,
                                    create_graph=True, retain_graph=True)[0]
            Jref[:, r, :] = g.detach()
            for d in range(coord_dim):
                Href[:, r, d, :] = torch.autograd.grad(
                    g[:, d].sum(), coords, retain_graph=True)[0].detach()
        torch.testing.assert_close(T, value, atol=2e-12, rtol=2e-12)
        torch.testing.assert_close(J, Jref, atol=2e-11, rtol=2e-11)
        torch.testing.assert_close(H, Href, atol=2e-11, rtol=2e-11)
        trunk.zero_grad(set_to_none=True)
        H.square().sum().backward()
        gradient = float(trunk.net[0].weight.grad.abs().sum())
        assert gradient > 0 and torch.isfinite(trunk.net[0].weight.grad).all()
        report[f"trunk_{coord_dim}D"] = {
            "max_jacobian_error": float((J.detach()-Jref).abs().max()),
            "max_hessian_error": float((H.detach()-Href).abs().max()),
            "first_weight_gradient_from_hessian_loss": gradient,
        }
    for stage in ("P", "delta", "Lw"):
        model = Operator(stage, input_dim=5, rank=4, hidden=7)
        inputs = torch.randn(2, 5, dtype=torch.float64)
        coords = (torch.tensor([[.2, .03], [.55, .2], [.9, .7]], dtype=torch.float64)
                  if stage == "P" else torch.tensor([[.07], [.4], [.88]], dtype=torch.float64))
        coords.requires_grad_()
        kwargs = {}
        if stage == "P":
            e = coords[:, 0]
            base = torch.stack((-.3*(1-e), torch.full_like(e, .3),
                                *[torch.zeros_like(e) for _ in range(4)]), dim=1)
            kwargs["base"] = base
        elif stage == "Lw":
            kwargs["p00"] = torch.tensor([-.7, -.4], dtype=torch.float64, requires_grad=True)
        value = model(inputs, coords, **kwargs)
        jet = model.forward_jet(inputs, coords, **kwargs)
        expected = _autograd_jet(value, coords, stage)
        torch.testing.assert_close(jet[:, :, 0, :], value, atol=2e-12, rtol=2e-12)
        torch.testing.assert_close(jet, expected, atol=2e-11, rtol=2e-11)
        model.zero_grad(set_to_none=True)
        loss = jet.square().mean()
        loss.backward()
        for parameter in model.parameters():
            assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
        bg = sum(float(p.grad.abs().sum()) for p in model.branch.parameters())
        tg = sum(float(p.grad.abs().sum()) for p in model.trunk.parameters())
        assert bg > 0 and tg > 0
        report[stage] = {"max_jet_error": float((jet.detach()-expected).abs().max()),
                         "branch_gradient_l1": bg, "trunk_gradient_l1": tg}
        if stage == "Lw":
            assert kwargs["p00"].grad is not None and kwargs["p00"].grad.abs().sum() > 0
            endpoints = torch.tensor([[0.], [1.]], dtype=torch.float64)
            ej = model.forward_jet(inputs, endpoints, p00=kwargs["p00"].detach())
            a = ej[:, 0, 0, :]
            Lv0 = (a+model.C)@model.exp_minus_A
            residual = (model.p1*Lv0-kwargs["p00"].detach()[:, None]*a+ej[:, 0, 1, :])
            torch.testing.assert_close(ej[:, 1, 0, :], torch.zeros_like(a), atol=1e-13, rtol=0)
            torch.testing.assert_close(residual, torch.zeros_like(a), atol=1e-13, rtol=0)
            report[stage]["boundary_identity_max_abs"] = float(residual.detach().abs().max())
            report[stage]["right_boundary_max_abs"] = float(ej[:, 1, 0, :].detach().abs().max())
    return report


if __name__ == "__main__":
    print(json.dumps(self_test(), indent=2))
