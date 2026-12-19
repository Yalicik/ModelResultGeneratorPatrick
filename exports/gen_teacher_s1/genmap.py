"""Obstacle map and route planner of the generalisation phase (configs/gen.yaml `map`, `expert`). Plain torch, batched
over worlds; the same code runs on the robot (CPU, n = 1).

Map. A 2.5-D grid (res 5 cm, size x size cells) in the odometry frame of the episode start (origin = start pose,
x along the start base +x; the camera looks along -x, so the map centre is `ahead` metres along -x). Per cell:
    hits  number of depth points in the obstacle band (z_floor <= z <= z_max, floor frame)
    zmax  highest such point
    flr   number of floor points (z < z_floor)
Points come from the ZED depth (every pixel, valid depth <= max_range), back-projected with the camera extrinsics and
placed with the base pose in the odometry frame (true pose for the privileged teacher, wheel odometry + gyro for the
student and the robot). Points of the robot itself are removed: within self_radius of the base centre (stowed arm),
and within arm_radius of the arm links (from the measured joint angles). A cell is occupied with >= min_hits points;
"tall" if its highest point is above tall_z (higher than the stowed arm's lowest point). The world is static, so the
map only accumulates. Unknown cells are free for the planner.

A "truth" map rasterises the true geometry (table, obstacles, walls) into the same format (full-knowledge expert).

Planner. Cost grid at pool x res (15 cm): a planner cell is blocked (cost 50, else 1) when an occupied cell lies within
r_low + margin of its centre, or a tall cell within r_tall + margin (the side-stowed arm sweeps r_tall); value
iteration (8-connected) gives the cost-to-go D to the goal (pre-dock point). The route the policies get is the carrot:
from the robot position, `lookahead` metres of descent along the bilinear gradient of D (the goal itself once within
lookahead), and the cost-to-go at the robot.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

NB8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


_NORMAL_OFFS = {}


def local_normal_offsets(R, device, step=0.025):
    """Offsets (M, 2) of a square grid (step) inside the disc of radius R: the support of the local table normal."""
    key = (round(R, 4), str(device), step)
    if key not in _NORMAL_OFFS:
        g = torch.arange(-R, R + 1e-9, step, device=device)
        X, Y = torch.meshgrid(g, g, indexing="ij")
        o = torch.stack([X.reshape(-1), Y.reshape(-1)], -1)
        _NORMAL_OFFS[key] = o[torch.linalg.norm(o, dim=-1) <= R]
    return _NORMAL_OFFS[key]


def local_normal_from_indicator(f, offs):
    """Outward unit normal from an indicator f (..., M) over disc offsets offs (M, 2): +1 table, -1 known non-table,
    0 unknown. n = -normalize(sum f o)."""
    v = -(f[..., None] * offs).sum(-2)
    return v / torch.linalg.norm(v, dim=-1, keepdim=True).clamp(min=1e-6)


def disc_kernel(radius: float, res: float, device):
    R = int(math.ceil(radius / res))
    g = torch.arange(-R, R + 1, device=device, dtype=torch.float32) * res
    X, Y = torch.meshgrid(g, g, indexing="ij")
    return ((X * X + Y * Y) <= radius * radius + 1e-9).float()[None, None], R


class GridMap:
    def __init__(self, n: int, M: dict, E: dict, tall_z: float, device):
        self.n, self.dev = n, torch.device(device)
        self.M, self.E, self.tall_z = M, E, tall_z
        self.res, self.S = float(M["res"]), int(M["size"])
        self.pool = int(M["plan_pool"])
        assert self.S % self.pool == 0
        self.P = self.S // self.pool
        self.hp = self.res * self.pool
        S, P = self.S, self.P
        z = lambda *s: torch.zeros(*s, device=self.dev)
        # flat buffers with one extra (dummy) element: scatter targets of rejected points
        self._flat = [z(n * S * S + 1) for _ in range(3)]
        self.hits, self.zmax, self.flr = (b[:-1].view(n, S, S) for b in self._flat)
        self.centre = z(n, 2)
        self.D = torch.full((n, P, P), 1e3, device=self.dev)
        self.C = torch.ones(n, P, P, device=self.dev)
        self.goal = z(n, 2)
        self.k_low, self.R_low = disc_kernel(E["r_low"] + E["margin"], self.res, self.dev)
        self.k_tall, self.R_tall = disc_kernel(E["r_tall"] + E["margin"], self.res, self.dev)
        self.k_fill, self.R_fill = disc_kernel(float(M.get("shadow_fill", 0.0)), self.res, self.dev)
        self.tick = 0

    # ------------------------------------------------------------------ frame
    def origin(self):
        """Odometry coordinates of the corner of cell (0, 0) (its lower-left edge), per world (n, 2)."""
        return self.centre - self.S * self.res / 2

    def reset(self, mask):
        for t in (self.hits, self.zmax, self.flr):
            t[mask] = 0.0
        self.centre[mask] = torch.tensor([-float(self.M["ahead"]), 0.0], device=self.dev)
        self.D[mask] = 1e3

    # ------------------------------------------------------------------ depth integration
    @torch.no_grad()
    def integrate(self, P_b, valid, pose, arm_pts=None, mask=None):
        """Add points. P_b (n, m, 3) base frame (floor frame z), valid (n, m) bool, pose (n, 3) base pose in the
        odometry frame, arm_pts (n, L, 3) arm link points (base frame) whose neighbourhood is the robot itself."""
        M = self.M
        n, m = valid.shape
        ok = valid & (torch.hypot(P_b[..., 0], P_b[..., 1]) > M["self_radius"]) & (P_b[..., 2] <= M["z_max"])
        if arm_pts is not None:
            r2 = float(M.get("arm_radius", 0.12)) ** 2
            for l in range(arm_pts.shape[1]):
                ok &= ((P_b - arm_pts[:, l, None, :]) ** 2).sum(-1) > r2
        if mask is not None:
            ok &= mask[:, None]
        c, s = torch.cos(pose[:, 2:3]), torch.sin(pose[:, 2:3])
        X = pose[:, 0:1] + c * P_b[..., 0] - s * P_b[..., 1]
        Y = pose[:, 1:2] + s * P_b[..., 0] + c * P_b[..., 1]
        o = self.origin()
        i = torch.floor((X - o[:, 0:1]) / self.res).long()
        j = torch.floor((Y - o[:, 1:2]) / self.res).long()
        S = self.S
        ok &= (i >= 0) & (i < S) & (j >= 0) & (j < S)
        flat = torch.arange(n, device=self.dev)[:, None] * (S * S) + i.clamp(0, S - 1) * S + j.clamp(0, S - 1)
        dummy = n * S * S
        z = P_b[..., 2]
        obst = ok & (z >= M["z_floor"])
        flr = ok & (z < M["z_floor"])
        hits, zm, fl = self._flat
        idx_o = torch.where(obst, flat, torch.full_like(flat, dummy)).view(-1)
        idx_f = torch.where(flr, flat, torch.full_like(flat, dummy)).view(-1)
        hits.index_add_(0, idx_o, obst.float().view(-1))
        fl.index_add_(0, idx_f, flr.float().view(-1))
        zm.scatter_reduce_(0, idx_o, torch.where(obst, z, torch.zeros_like(z)).view(-1), "amax")

    # ------------------------------------------------------------------ truth map
    @torch.no_grad()
    def set_truth(self, idx, boxes, discs):
        """Rasterise true geometry for worlds idx. boxes (k, Mb, 6) [cx, cy, yaw, hx, hy, top], discs (k, Mc, 4)
        [cx, cy, r, top], odometry frame; zero-size primitives are ignored."""
        k = len(idx)
        if k == 0:
            return
        S, res = self.S, self.res
        o = self.origin()[idx]
        g = (torch.arange(S, device=self.dev) + 0.5) * res
        X = o[:, 0, None, None] + g[None, :, None]
        Y = o[:, 1, None, None] + g[None, None, :]
        occ = torch.zeros(k, S, S, dtype=torch.bool, device=self.dev)
        zmax = torch.zeros(k, S, S, device=self.dev)
        for b in range(boxes.shape[1]):
            p = boxes[:, b]
            c, s = torch.cos(p[:, 2])[:, None, None], torch.sin(p[:, 2])[:, None, None]
            dx, dy = X - p[:, 0, None, None], Y - p[:, 1, None, None]
            lx, ly = (c * dx + s * dy).abs(), (-s * dx + c * dy).abs()
            inside = (lx <= p[:, 3, None, None] + res / 2) & (ly <= p[:, 4, None, None] + res / 2)
            inside &= (p[:, 3] > 0.006)[:, None, None]
            occ |= inside
            zmax = torch.where(inside, torch.maximum(zmax, p[:, 5, None, None].expand_as(zmax)), zmax)
        for b in range(discs.shape[1]):
            p = discs[:, b]
            inside = torch.hypot(X - p[:, 0, None, None], Y - p[:, 1, None, None]) <= p[:, 2, None, None] + res / 2
            inside &= (p[:, 2] > 0.006)[:, None, None]
            occ |= inside
            zmax = torch.where(inside, torch.maximum(zmax, p[:, 3, None, None].expand_as(zmax)), zmax)
        self.hits[idx] = occ.float() * float(self.M["min_hits"])
        self.zmax[idx] = zmax
        self.flr[idx] = (~occ).float()

    # ------------------------------------------------------------------ occupancy / cost
    def occupancy(self, idx=None):
        h = self.hits if idx is None else self.hits[idx]
        zm = self.zmax if idx is None else self.zmax[idx]
        occ = h >= self.M["min_hits"]
        return occ, occ & (zm > self.tall_z)

    def plan_occupancy(self, idx):
        """Occupancy for planning: observed occupancy plus never-observed cells within shadow_fill of an occupied cell
        (tall where the neighbouring occupied cell is tall)."""
        occ, tall = self.occupancy(idx)
        if self.M.get("shadow_fill", 0.0) <= 0:
            return occ, tall
        unknown = (self.hits[idx] <= 0) & (self.flr[idx] <= 0)
        R = self.R_fill
        near = lambda g: F.conv2d(F.pad(g.float()[:, None], (R, R, R, R)), self.k_fill)[:, 0] > 0.5
        return occ | (unknown & near(occ)), tall | (unknown & near(tall))

    def cost(self, idx):
        occ, tall = self.plan_occupancy(idx)
        pool = self.pool
        out = []
        for grid, (ker, R) in ((occ, (self.k_low, self.R_low)), (tall, (self.k_tall, self.R_tall))):
            # output cell I centred on map cell pool*I + pool//2: left pad R - pool//2, right pad R + 1 - pool + pool//2
            pl, pr = R - pool // 2, R + 1 - pool + pool // 2
            x = F.pad(grid.float()[:, None], (pl, pr, pl, pr))
            out.append(F.conv2d(x, ker, stride=pool)[:, 0] > 0.5)
        blocked = out[0] | out[1]
        return torch.where(blocked, 50.0, 1.0), blocked

    # ------------------------------------------------------------------ planning
    def cell(self, p, idx=None):
        """Planner cell indices (k, 2) of odometry points p (k, 2) (worlds idx, default all)."""
        o = self.origin() if idx is None else self.origin()[idx]
        return torch.floor((p - o) / self.hp).long().clamp(0, self.P - 1)

    def value_at(self, p):
        """Cost-to-go of the planner cell containing p (n, 2) (all worlds)."""
        ij = self.cell(p)
        return self.D.view(self.n, -1).gather(1, (ij[:, 0] * self.P + ij[:, 1])[:, None])[:, 0]

    @torch.no_grad()
    def plan(self, idx, goal, impassable: bool = False, free_at=None):
        """Cost-to-go to goal (k, 2, odometry frame) for worlds idx. impassable: blocked cells cannot be crossed
        (feasibility check) instead of costing 50x; free_at (k, 2): a point whose cell is forced free (the start)."""
        k = len(idx)
        if k == 0:
            return
        C, blocked = self.cost(idx)
        if impassable:
            C = torch.where(blocked, float("inf"), C)
        P, h = self.P, self.hp
        gi = self.cell(goal, idx)
        D = torch.full((k, P, P), float("inf"), device=self.dev)
        ar = torch.arange(k, device=self.dev)
        D[ar, gi[:, 0], gi[:, 1]] = 0.0
        C[ar, gi[:, 0], gi[:, 1]] = 1.0
        if free_at is not None:
            fi = self.cell(free_at, idx)
            C[ar, fi[:, 0], fi[:, 1]] = 1.0
        inf = float("inf")
        step_cost = self._step_costs(C)
        for it in range(4 * P):
            Dp = F.pad(D, (1, 1, 1, 1), value=inf)
            best = D
            for (di, dj), sc in zip(NB8, step_cost):
                best = torch.minimum(best, Dp[:, 1 + di:1 + di + P, 1 + dj:1 + dj + P] + sc)
            if it % 16 == 15 and torch.equal(best, D):
                break
            D = best
        self.D[idx] = torch.nan_to_num(D, posinf=1e3)
        self.C[idx] = torch.nan_to_num(C, posinf=1e3)
        self.goal[idx] = goal

    def _step_costs(self, C):
        """Cost of each 8-neighbour step (list over NB8 of (k, P, P)): length x mean cell cost; a diagonal step costs as
        if blocked when either cell it cuts past is blocked (no corner cutting)."""
        P, h = self.P, self.hp
        Cp = F.pad(C, (1, 1, 1, 1), value=50.0)
        sh = lambda di, dj: Cp[:, 1 + di:1 + di + P, 1 + dj:1 + dj + P]
        out = []
        for di, dj in NB8:
            cn = sh(di, dj)
            if di and dj:
                side = torch.maximum(sh(di, 0), sh(0, dj))
                out.append(h * math.sqrt(2.0) * 0.5 * (torch.maximum(C, side) + torch.maximum(cn, side)))
            else:
                out.append(h * 0.5 * (C + cn))
        return out

    def _bilinear(self, p, rep: int = 1):
        """D and its gradient at odometry points p (n * rep, 2) (all worlds, rep consecutive points per world)."""
        P, h = self.P, self.hp
        o = self.origin().repeat_interleave(rep, 0)
        u = (p - o) / h - 0.5
        i0 = torch.floor(u).long()
        f = u - i0.float()
        f = torch.where(i0 < 0, torch.zeros_like(f), torch.where(i0 > P - 2, torch.ones_like(f), f)).clamp(0.0, 1.0)
        i0 = i0.clamp(0, P - 2)
        w = torch.arange(self.n, device=self.dev).repeat_interleave(rep) * (P * P)
        flat = self.D.view(-1)
        g = lambda di, dj: flat[w + (i0[:, 0] + di) * P + (i0[:, 1] + dj)]
        d00, d10, d01, d11 = g(0, 0), g(1, 0), g(0, 1), g(1, 1)
        fx, fy = f[:, 0], f[:, 1]
        val = (1 - fx) * (1 - fy) * d00 + fx * (1 - fy) * d10 + (1 - fx) * fy * d01 + fx * fy * d11
        gx = ((1 - fy) * (d10 - d00) + fy * (d11 - d01)) / h
        gy = ((1 - fx) * (d01 - d00) + fx * (d11 - d10)) / h
        return val, torch.stack([gx, gy], -1)

    def greedy(self, p, steps: int):
        """Planner cell centre reached by `steps` greedy 8-neighbour descents of D from the cell of p (n, 2)."""
        P, h = self.P, self.hp
        o = self.origin()
        ij = torch.floor((p - o) / h).long().clamp(0, P - 1)
        flat = self.D.view(self.n, -1)
        nb = torch.tensor(NB8, device=self.dev)
        ar = torch.arange(self.n, device=self.dev)
        for _ in range(steps):
            cand = (ij[:, None, :] + nb[None]).clamp(0, P - 1)
            val = flat.gather(1, cand[..., 0] * P + cand[..., 1])
            cur = flat[ar, ij[:, 0] * P + ij[:, 1]]
            j = val.argmin(-1)
            ij = torch.where((val[ar, j] < cur)[:, None], cand[ar, j], ij)
        return o + (ij.float() + 0.5) * h

    def path(self, p, m: int):
        """Optimal cell path (n, m, 2) from the cell of p: m successive cell centres, each the 8-neighbour minimising
        step cost + D (the value iteration's own policy, no corner cutting); stays at the goal cell."""
        P, h = self.P, self.hp
        o = self.origin()
        ij = self.cell(p)
        nb = torch.tensor(NB8, device=self.dev)
        diag = (nb[:, 0] != 0) & (nb[:, 1] != 0)
        flatD, flatC = self.D.view(self.n, -1), self.C.view(self.n, -1)
        Cpad = lambda c: flatC.gather(1, (c[..., 0].clamp(0, P - 1) * P + c[..., 1].clamp(0, P - 1)))
        ar = torch.arange(self.n, device=self.dev)
        out = []
        for _ in range(m):
            cand = ij[:, None, :] + nb[None]
            inside = ((cand >= 0) & (cand < P)).all(-1)
            cc = cand.clamp(0, P - 1)
            d_n = flatD.gather(1, cc[..., 0] * P + cc[..., 1])
            c0 = flatC[ar, ij[:, 0] * P + ij[:, 1]][:, None]
            c_n = Cpad(cc)
            s1 = Cpad(torch.stack([ij[:, None, 0] + nb[None, :, 0], ij[:, None, 1].expand(-1, 8)], -1))
            s2 = Cpad(torch.stack([ij[:, None, 0].expand(-1, 8), ij[:, None, 1] + nb[None, :, 1]], -1))
            side = torch.where(diag[None], torch.maximum(s1, s2), torch.zeros_like(s1))
            w = torch.where(diag, h * math.sqrt(2.0), h)[None]
            step = w * 0.5 * (torch.maximum(c0, side) + torch.maximum(c_n, side))
            tot = torch.where(inside, d_n + step, torch.full_like(d_n, float("inf")))
            j = tot.argmin(-1)
            cur = flatD[ar, ij[:, 0] * P + ij[:, 1]]
            better = d_n[ar, j] < cur - 1e-6                 # D(x) = min (D(n) + step): move if the best neighbour is lower
            ij = torch.where(better[:, None], cand[ar, j].clamp(0, P - 1), ij)
            out.append(o + (ij.float() + 0.5) * h)
        return torch.stack(out, 1)

    def carrot(self, p, lookahead: float):
        """Carrot (n, 2): the point `lookahead` metres along the polyline robot -> optimal cell path (pure pursuit; the
        path's last point if it is shorter; the goal once within lookahead), and the cost-to-go at p (n,) (bilinear)."""
        cost, _ = self._bilinear(p)
        m = int(math.ceil(lookahead / self.hp)) + 2
        pts = torch.cat([p[:, None], self.path(p, m)], 1)                     # (n, m + 1, 2)
        seg = pts[:, 1:] - pts[:, :-1]
        L = torch.linalg.norm(seg, dim=-1)
        cum = torch.cumsum(L, -1)
        before = cum - L
        k = torch.searchsorted(cum.contiguous(), torch.full((self.n, 1), lookahead, device=self.dev)).clamp(max=m - 1)[:, 0]
        ar = torch.arange(self.n, device=self.dev)
        t = ((lookahead - before[ar, k]) / L[ar, k].clamp(min=1e-6)).clamp(0, 1)
        q = pts[ar, k] + t[:, None] * seg[ar, k]
        near = torch.linalg.norm(p - self.goal, dim=-1) < lookahead
        return torch.where(near[:, None], self.goal, q), cost

    # ------------------------------------------------------------------ egocentric crop
    def crop(self, pose, C: int, res_c: float):
        """(n, 3, C, C) crop around the robot in its base frame (row = base x, column = base y, centre = robot):
        channels occupied, tall, observed (hits or floor points)."""
        occ, tall = self.occupancy()
        known = (self.hits > 0) | (self.flr > 0)
        img = torch.stack([occ, tall, known], 1).float()
        n = self.n
        half = (C - 1) / 2
        g = (torch.arange(C, device=self.dev) - half) * res_c
        bx, by = torch.meshgrid(g, g, indexing="ij")                       # base-frame sample points
        c, s = torch.cos(pose[:, 2])[:, None, None], torch.sin(pose[:, 2])[:, None, None]
        X = pose[:, 0, None, None] + c * bx - s * by
        Y = pose[:, 1, None, None] + s * bx + c * by
        o = self.origin()
        L = self.S * self.res
        # grid_sample: input (n, ch, H=S (i, x), W=S (j, y)); grid[..., 0] = W coordinate (y), grid[..., 1] = H (x)
        gx = (X - o[:, 0, None, None]) / L * 2 - 1
        gy = (Y - o[:, 1, None, None]) / L * 2 - 1
        grid = torch.stack([gy, gx], -1)
        return F.grid_sample(img, grid, mode="bilinear", padding_mode="zeros", align_corners=False)

    # ------------------------------------------------------------------ table normal from the map
    def table_normal(self, obj_xy, h_tab, offs, band: float, r_bottle: float = 0.06):
        """Outward table normal estimate at the bottle (odometry xy (n, 2)) from the map: indicator +1 for table cells
        (occupied, highest point within band of the table height h_tab (n,)) and the bottle footprint, -1 for observed
        cells that are not table, 0 unknown; normal = -normalize(sum f offset) (cmrl.gen.local_normal_from_indicator).
        Also returns the number of table cells used and the distance from the bottle to the last table cell along
        the normal (edge distance)."""
        n = self.n
        pts = obj_xy[:, None, :] + offs[None]
        o = self.origin()
        i = torch.floor((pts[..., 0] - o[:, 0:1]) / self.res).long()
        j = torch.floor((pts[..., 1] - o[:, 1:2]) / self.res).long()
        inb = (i >= 0) & (i < self.S) & (j >= 0) & (j < self.S)
        flat = torch.arange(n, device=self.dev)[:, None] * self.S * self.S + i.clamp(0, self.S - 1) * self.S + j.clamp(0, self.S - 1)
        hv = self.hits.view(-1)[flat]
        zv = self.zmax.view(-1)[flat]
        fv = self.flr.view(-1)[flat]
        occ = hv >= self.M["min_hits"]
        tab = (occ & ((zv - h_tab[:, None]).abs() < band)) | (torch.linalg.norm(offs, dim=-1)[None] <= r_bottle)
        known_not = ((occ & ~tab) | (~occ & (fv > 0)))
        f = torch.where(tab & inb, 1.0, torch.where(known_not & inb, -1.0, 0.0))
        nrm = local_normal_from_indicator(f, offs)
        proj = (offs[None] * nrm[:, None]).sum(-1)
        edge = torch.where(tab, proj, torch.full_like(proj, -1.0)).max(-1).values.clamp(min=0.0)
        return nrm, (tab & inb).sum(-1), edge
