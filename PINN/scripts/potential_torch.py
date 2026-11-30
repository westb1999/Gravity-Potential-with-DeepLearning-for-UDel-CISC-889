#!/usr/bin/env python

# [Nilsson] Added physical constraint to loss function in get_phi_loss_gradients
# Imposes physical constraint orbital velocity**2 = - gravitational potential
# As in the original code, use value p (momentum) from data sets in place of velocity  

from __future__ import print_function, division

import torch
from torch.autograd import Variable
print(f'Pytorch version {torch.__version__}')

import numpy as np
import matplotlib.pyplot as plt



# define asinh
def asinh(x):
    return torch.log(x+(x**2+1)**0.5)


# define placian
def laplacian(xs, f, create_graph=False, keep_graph=None, return_grad=False):
    xis = [xi.requires_grad_() for xi in xs.flatten(start_dim=1).t()]
    xs_flat = torch.stack(xis, dim=1)
    ys = f(xs_flat.view_as(xs))
    (ys_g, *other) = ys if isinstance(ys, tuple) else (ys, ())
    ys_g = torch.squeeze(ys_g)
    ones = torch.ones_like(ys_g)
    (dy_dxs,) = torch.autograd.grad(ys_g, xs_flat, ones, create_graph=True)
    lap_ys = sum(
        torch.autograd.grad(
            dy_dxi, xi, ones, retain_graph=True, create_graph=create_graph
        )[0]
        for xi, dy_dxi in zip(xis, (dy_dxs[..., i] for i in range(len(xis))))
    )
    if not (create_graph if keep_graph is None else keep_graph):
        ys = (ys_g.detach(), *other) if isinstance(ys, tuple) else ys.detach()
    result = lap_ys, ys
    if return_grad:
        result += (dy_dxs.detach().view_as(xs),)
    return result



def calc_df_deta(f_func, q, p):
    # Calculate gradients of distribution function
    f = f_func(q, p)

    df_dq = torch.autograd.grad(f, q,\
                            grad_outputs=torch.ones_like(f), retain_graph=True,\
                            create_graph=True, allow_unused=True)[0]
    df_dp = torch.autograd.grad(f, p,\
                            grad_outputs=torch.ones_like(f), retain_graph=True,\
                            create_graph=True, allow_unused=True)[0]
    return f, df_dq, df_dp


def calc_phi_derivatives(phi_func, q):
    phi = phi_func(q)
    dphi_dq = torch.autograd.grad(phi, q, grad_outputs=torch.ones_like(phi),\
                                  retain_graph=True, create_graph=True)[0]
    d2phi_dq2 = laplacian(q, phi_func, create_graph=True, keep_graph=True, return_grad=True)[0]

    return dphi_dq, d2phi_dq2


# @tf.function
def get_phi_loss_gradients(phi, params, q, p,
                           f=None, df_dq=None, df_dp=None,
                           lam=torch.Tensor([1.0]),
                           mu=torch.Tensor([0.01]),
                           beta1=torch.Tensor([0.0]),
                           sigma_q=torch.Tensor([1.0]),
                           sigma_p=torch.Tensor([1.0]),
                           eps_w=torch.Tensor([0.1]),
                           weight_samples=False,
                           flux=None, w_flux=1.0):
    """
    Calculates both the loss and the gradients of the loss w.r.t. the
    given parameters.

    In the following, let n be the number of points and d be the
    number of spatial parameters.

    Inputs:
        f (callable): The distribution function. Takes q and p, each
            (n,d) tensors, and returns a (n,) tensor.
        phi (callable): The gravitational potential. Takes q, a
            (n,d) tensor, and returns a (n,) tensor.
        params (torch Variable): The gradients will be taken
            w.r.t these parameters.
        q (torch Tensor): Spatial coordinates at which to compute the
            loss and gradients.
        p (torch Tensor): Momenta at which to compute the loss and
            gradients.
        lam (scalar): Constant that determines how strongly to
            penalize negative matter densities. Larger values
            translate to stronger penalties. Defaults to 1.
        mu (scalar): Constant that determines how strongly to
            reward positive matter densities. Larger values
            translate to stronger rewards. Defaults to 0.01.
        [Nilsson]
        beta1 (scalar): Constant that determines how strongly to
            penalize the physical constraint on the gravitational 
            potential to be equal to the square of orbital velocity. 
            Larger values translate to stronger penalties. Defaults 
            to 0.1. Defaults to 0 (term off): as written the term is
            shape-incompatible with batches (phi(q) is (n,1), p**2 is
            (n,3)) and enforces Phi = -p**2 per star, which is false for
            a Plummer sphere (see gauss_flux/gauge_pin_check.py).
        flux (callable or None): Gauss-law flux term, phi -> scalar
            tensor, built with make_flux_term(). Added to the loss
            with weight w_flux. None = off (original loss).

    Outputs:
        loss (tf.Tensor): Scalar tensor.
        dloss_dparam (list of tf.Tensor): The gradient of the loss
            w.r.t. each parameter.
    """
    # If df/dq and df/dp are not provided, then calculate them
    # from using the distribution function.
    if f is not None:
        _, df_dq, df_dp = calc_df_deta(f, q, p)
    elif (df_dq is None) or (df_dp is None):
        raise ValueError(
            'If f is not provided, then df_dq and df_dp must be provided.'
        )

    # Calculate derivatives of phi w.r.t. q
    dphi_dq, d2phi_dq2 = calc_phi_derivatives(phi, q)

    # partial f / partial t = {H,f}
    df_dt = torch.sum(df_dp * dphi_dq - df_dq * p, axis=1)

    likelihood = asinh(df_dt.abs())
    prior_neg = asinh(torch.clamp(-d2phi_dq2, 0., np.inf))
    prior_pos = asinh(torch.clamp(d2phi_dq2, 0., np.inf))

    terms = likelihood + lam*prior_neg + mu*prior_pos

    # [Nilsson] Physical constraint (Phi + p**2)**2, weighted by beta1.
    # Only evaluated when beta1 != 0 (see docstring).
    if float(beta1) != 0.:
        gauge_inv = torch.clamp((phi(q) + p**2).abs(),0., np.inf)**2
        terms = terms + beta1*gauge_inv

    loss = torch.mean(terms)

    # Gauss-law flux term (optional): one-sided hinges on the mass
    # enclosed by local spheres; see gauss_flux/gauss_flux.py
    if flux is not None:
        loss = loss + w_flux*flux(phi)

    # Gradients of loss w.r.t. NN parameters
    dloss_dparam = torch.autograd.grad(loss, params, grad_outputs=torch.ones_like(loss),\
                                  retain_graph=True, create_graph=True, allow_unused=True)[0]

    return loss, dloss_dparam


def make_flux_term(centers, radii, **kwargs):
    """
    Build the `flux` argument of get_phi_loss_gradients.

    centers (S,3), radii (S,K): local spheres, in the same units as phi's
    input. kwargs go to gauss_flux.gauss_flux_loss (n_dirs, G, m_scale,
    M_lower, M_upper, w_mono, w_pos, w_lo, w_hi). Directions are redrawn
    every call. Usage:

        flux = make_flux_term(c, r, M_lower=lo, M_upper=hi, w_mono=0, w_pos=0)
        loss, _ = get_phi_loss_gradients(phi, params, q, p, df_dq=..., df_dp=...,
                                         flux=flux, w_flux=1.0)
    """
    import os, sys
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'gauss_flux')
    if root not in sys.path:
        sys.path.append(root)
    from gauss_flux import gauss_flux_loss
    return lambda phi: gauss_flux_loss(phi, centers, radii, **kwargs)[0]


class PhiNN(torch.nn.Module):
    """
    Feed-forward neural network to represent the gravitational
    potential.
    """

    def __init__(self, n_dim=3, n_hidden=3, n_features=32, build=True):
        super(PhiNN, self).__init__()
        layers = []

        """
        Constructor for PhiNN.

        Inputs:
            n_dim (int): Number of spatial dimensions in the input.
            n_hidden (int): Number of hidden layers.
            n_features (int): Number of neurons in each hidden layer.
            build (bool): Whether to create the weights and biases.
                        Defaults to True. This option exists so that the
                        loader can set the weights and biases on its
                        own.
        """

        self._n_dim = n_dim
        self._n_hidden = n_hidden
        self._n_features = n_features

        for i in range(self._n_hidden):
            if i == 0:
                layers.append(torch.nn.Linear(self._n_dim, self._n_features))
            else:
                layers.append(torch.nn.Linear(self._n_features, self._n_features))
            layers.append(torch.nn.Sigmoid())

        layers.append(torch.nn.Linear(self._n_features, 1))
        self.model = torch.nn.Sequential(*layers)
        self.add_module("model", self.model)

    def forward(self, x):
        return self.model(x)


def main():
    return 0

if __name__ == '__main__':
    main()
