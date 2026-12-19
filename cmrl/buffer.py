"""GPU replay buffer for batched goal-conditioned episodes, with HER "future" relabelling and n-step returns.

Layout: one ring column per environment (T cells each), so an episode is contiguous in its column and future
goals / n-step successors are plain index arithmetic. Cell positions are absolute step counters per column
(abs_t), stored at abs_t % T. When an episode ends, its cells learn their episode's last absolute step; cells of
episodes still running use the column's newest step.

Per cell: obs, obs_next, action, base, base_next (x, y, yaw world), ag_next (object position after the step),
goal (world), phi, phi_next (shaping potential), term (failure: absorbing), trunc (time limit).
The reward is recomputed at sampling time for the (possibly relabelled) goal, so it is never stored.
"""
from __future__ import annotations

import torch

from .env import to_base


class Buffer:
    FIELDS = {"obs": None, "obs_next": None, "act": 6, "base": 3, "base_next": 3, "ag_next": 3, "goal": 3,
              "phi": 0, "phi_next": 0, "ag_ok": 0}     # ag_ok: the step ended in a stable grasp (held, lifted, upright)

    def __init__(self, T: int, n: int, obs_dim: int, device):
        self.T, self.n, self.dev = T, n, device
        z = lambda *s, dt=torch.float32: torch.zeros(T, n, *s, dtype=dt, device=device)
        self.data = {k: z(obs_dim if v is None else v) if v != 0 else z() for k, v in self.FIELDS.items()}
        self.term = z(dt=torch.bool)
        self.trunc = z(dt=torch.bool)
        self.abs_cell = torch.full((T, n), -1, dtype=torch.long, device=device)   # absolute step of the cell
        self.ep_end = torch.full((T, n), -1, dtype=torch.long, device=device)     # last abs step of its episode
        self.ep_start = torch.zeros(T, n, dtype=torch.long, device=device)
        self.cur = torch.zeros(n, dtype=torch.long, device=device)                 # next abs step per column
        self.cur_ep_start = torch.zeros(n, dtype=torch.long, device=device)
        self.cols = torch.arange(n, device=device)

    @property
    def size(self) -> int:
        return int(torch.clamp(self.cur, max=self.T).sum())

    def add(self, tr: dict, done: torch.Tensor, cols: torch.Tensor | None = None):
        """tr: field -> (k, ...) tensors for columns `cols` (default: all), one step each."""
        cols = self.cols if cols is None else cols
        pos = self.cur[cols] % self.T
        for k, v in tr.items():
            if k in self.data:
                self.data[k][pos, cols] = v
        self.term[pos, cols] = tr["term"]
        self.trunc[pos, cols] = tr["trunc"]
        self.abs_cell[pos, cols] = self.cur[cols]
        self.ep_start[pos, cols] = self.cur_ep_start[cols]
        self.ep_end[pos, cols] = -1
        # finished episodes: write their end into all their cells
        for c in cols[done].tolist():
            s0, s1 = int(self.cur_ep_start[c]), int(self.cur[c])
            s0 = max(s0, s1 - self.T + 1)
            idx = torch.arange(s0, s1 + 1, device=self.dev) % self.T
            self.ep_end[idx, c] = s1
        self.cur[cols] += 1
        self.cur_ep_start[cols] = torch.where(done, self.cur[cols], self.cur_ep_start[cols])

    # ------------------------------------------------------------------ sampling
    def _last(self, pos, col):
        e = self.ep_end[pos, col]
        return torch.where(e >= 0, e, self.cur[col] - 1)

    def sample(self, B: int, her_p: float, n_step: int, gamma: float, shaping: float, tol: float, gen=None,
               reward_fn=None, her_stable: bool = False):
        """Returns dict with x-inputs pieces (obs, goal_b, ...), action, n-step return, discount, bootstrap."""
        dev = self.dev
        filled = torch.clamp(self.cur, max=self.T)
        # sample columns proportional to their fill, then a valid cell
        col = torch.multinomial(filled.float(), B, replacement=True, generator=gen)
        lo = self.cur[col] - filled[col]
        a0 = lo + (torch.rand(B, device=dev, generator=gen) * filled[col].float()).long().clamp(max=filled[col] - 1)
        p0 = a0 % self.T
        last = self._last(p0, col)
        # goals: original or HER future (achieved after a step in [a0, last])
        goal = self.data["goal"][p0, col]
        her = torch.rand(B, device=dev, generator=gen) < her_p
        span = (last - a0 + 1).clamp(min=1)
        af = a0 + (torch.rand(B, device=dev, generator=gen) * span.float()).long().clamp(max=span - 1)
        if her_stable:      # relabel only with achieved goals of stable grasps (held + lifted + upright); else keep
            her &= self.data["ag_ok"][af % self.T, col] > 0.5
        goal = torch.where(her[:, None], self.data["ag_next"][af % self.T, col], goal)
        # n-step return
        ret = torch.zeros(B, device=dev)
        disc = torch.ones(B, device=dev)
        alive = torch.ones(B, dtype=torch.bool, device=dev)
        term_any = torch.zeros(B, dtype=torch.bool, device=dev)
        boot_pos = p0.clone()
        for k in range(n_step):
            ak = a0 + k
            ok = alive & (ak <= last)
            pk = ak % self.T
            t = self.term[pk, col]
            phn = torch.where(t, torch.zeros_like(self.data["phi_next"][pk, col]), self.data["phi_next"][pk, col])
            r = reward_fn(self.data["ag_next"][pk, col], goal, self.data["phi"][pk, col], phn, gamma, shaping, tol)
            ret = ret + torch.where(ok, disc * r, torch.zeros_like(r))
            boot_pos = torch.where(ok, pk, boot_pos)
            disc = torch.where(ok, disc * gamma, disc)
            term_any |= ok & t
            alive = ok & ~t & ~self.trunc[pk, col]
        out = {
            "obs": self.data["obs"][p0, col],
            "goal_b": to_base(goal, self.data["base"][p0, col]),
            "act": self.data["act"][p0, col],
            "ret": ret,
            "disc": disc,                      # gamma^m
            "term": term_any,                  # absorbing failure within the n steps
            "obs_next": self.data["obs_next"][boot_pos, col],
            "goal_b_next": to_base(goal, self.data["base_next"][boot_pos, col]),
            "obj_b": None,
        }
        return out
