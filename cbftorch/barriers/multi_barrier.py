from typing import List
from cbftorch.utils.utils import *
from cbftorch.barriers.barrier import Barrier



class MultiBarriers(Barrier):
    def __init__(self, cfg=None):
        super().__init__(cfg)
        self._barriers = []
        self._hocbf_funcs = []
        self._barrier_funcs = []

    def assign(self, barrier_func, rel_deg=1, alphas=None):
        raise "Use add_barriers method to add barriers for MultiBarriers class"

    def add_barriers(self, barriers: List[Barrier], infer_dynamics: bool = False):
        # Infer dynamics of the first barrier if infer_dynamics = True and dynamics is not already assigned
        if infer_dynamics:
            if self._dynamics is None:
                self._dynamics = barriers[0].dynamics

        # Define barrier functions and higher-order barrier function
        self._barrier_funcs.extend([barrier.barrier for barrier in barriers])
        self._hocbf_funcs.extend([barrier.hocbf for barrier in barriers])
        self._barriers.extend([barrier.barriers for barrier in barriers])

        return self

    def assign_dynamics(self, dynamics):
        """
        Assign dynamics
        """
        if self._dynamics is not None:
            raise Warning('The assinged dynamics is overriden by the dynamics of the'
                          ' first barrier on the barriers list')

        self._dynamics = dynamics
        return self

    def barrier(self, x):
        """
        Compute main barrier value at x. Main barrier value is the barrier which defines all the
         higher order cbfs involved in the composite barrier function expression.
         This method returns a concatenated torch tensor of the value of barriers at x.
         Output: (batchsize, total_barriers, 1)
        """
        barriers = [apply_and_batchize(barrier, x) for barrier in self._barrier_funcs]
        result = torch.cat(barriers, dim=-1)
        return result.unsqueeze(-1)

    def hocbf(self, x):
        """
        Compute the highest-order barrier function hocbf(x) of self._hocbf_funcs for a given trajs x.
        This method returns a concatenated torch tensor of the value of barriers at x.
        Output: (batchsize, total_barriers, 1)
        """
        barriers = [apply_and_batchize(hocbf, x) for hocbf in self._hocbf_funcs]
        result = torch.cat(barriers, dim=-1)
        return result.unsqueeze(-1)

    def Lf_hocbf(self, x):
        """
        Compute the Lie derivative of the highest-order barrier function with respect to the system dynamics f.
        Output: (batchsize, total_barriers, 1)
        """
        lie_derivs = [lie_deriv(x, hocbf, self._dynamics.f) for hocbf in self._hocbf_funcs]
        result = torch.cat(lie_derivs, dim=-1)
        return result.unsqueeze(-1).detach()

    def Lg_hocbf(self, x):
        """
        Compute the Lie derivative of the highest-order barrier function with respect to the system dynamics g.
        Output: (batchsize, total_barriers, action_dim)
        """
        lie_derivs = [lie_deriv(x, hocbf, self._dynamics.g) for hocbf in self._hocbf_funcs]
        # Concatenate along the barrier dimension (dim=-2 to preserve action_dim)
        return torch.cat(lie_derivs, dim=-2).detach()

    def min_barrier(self, x):
        """
        Calculate the minimum value among all the barrier values computed at point x.
        """
        barrier_vals = self.barrier(x).squeeze(-1)  # (batch_size, total_barriers)
        return torch.min(barrier_vals, dim=-1, keepdim=True).values

    def get_hocbf_and_lie_derivs(self, x):
        """
        Optimized version to compute hocbf and its Lie derivatives.
        Returns: (hocbf, Lf_hocbf, Lg_hocbf) with proper shapes for multi-dimensional barriers
        """
        x = vectorize_tensors(x)
        x_grad_req = x.requires_grad
        x.requires_grad_()

        # Compute dynamics once
        f_val = self._dynamics.f(x)  # [batch_size, state_dim]
        g_val = self._dynamics.g(x)  # [batch_size, state_dim, action_dim]

        hocbf_values = []
        Lf_values = []
        Lg_values = []

        # Call each barrier function separately
        for i, hocbf_func in enumerate(self._hocbf_funcs):
            # Call individual barrier function
            barrier_val = apply_and_batchize(hocbf_func, x)  # [batch_size, N]

            if barrier_val.dim() == 2 and barrier_val.shape[1] > 1:
                # Multi-dimensional barrier
                for j in range(barrier_val.shape[1]):
                    single_barrier = barrier_val[:, j:j+1]  # [batch_size, 1]
                    hocbf_values.append(single_barrier)

                    # Compute gradient for this barrier
                    barrier_scalar = single_barrier.sum()
                    grad_ij = grad(barrier_scalar, x, retain_graph=True)[0]

                    # Compute Lie derivatives
                    lf_val = torch.einsum("bn,bn->b", grad_ij, f_val).unsqueeze(1)
                    lg_val = torch.einsum("bn,bnm->bm", grad_ij, g_val).unsqueeze(1)

                    Lf_values.append(lf_val)
                    Lg_values.append(lg_val)
            else:
                # Single-dimensional barrier
                if barrier_val.dim() == 1:
                    barrier_val = barrier_val.unsqueeze(1)
                hocbf_values.append(barrier_val)

                # Compute gradient
                barrier_scalar = barrier_val.sum()
                grad_i = grad(barrier_scalar, x, retain_graph=True)[0]

                # Compute Lie derivatives
                lf_val = torch.einsum("bn,bn->b", grad_i, f_val).unsqueeze(1)
                lg_val = torch.einsum("bn,bnm->bm", grad_i, g_val).unsqueeze(1)

                Lf_values.append(lf_val)
                Lg_values.append(lg_val)

        # Concatenate results
        hocbf = torch.cat(hocbf_values, dim=1).unsqueeze(-1)  # [batch_size, total_barriers, 1]
        Lf_hocbf = torch.cat(Lf_values, dim=1).unsqueeze(-1)  # [batch_size, total_barriers, 1]
        Lg_hocbf = torch.cat(Lg_values, dim=1)  # [batch_size, total_barriers, action_dim]

        x.requires_grad_(requires_grad=x_grad_req)
        return hocbf.detach(), Lf_hocbf.detach(), Lg_hocbf.detach()

    @property
    def barriers_flatten(self):
        return [b for barrier in self._barriers for b in barrier]
