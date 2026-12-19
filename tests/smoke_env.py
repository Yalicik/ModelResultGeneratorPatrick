import time, torch
from cmrl.env import PickHoldEnv, OBS_NAMES
env = PickHoldEnv(512, seed=0)
obs, goal = env.reset()
print("obs", tuple(obs.shape), len(OBS_NAMES), "finite", torch.isfinite(obs).all().item())
print("n_sub", env.n_sub, "max_steps", env.max_steps, "q_stow", env.q_stow.tolist())
print("reach dist at start: min %.2f median %.2f" % (obs[:, OBS_NAMES.index("reach_dist")].min(), obs[:, OBS_NAMES.index("reach_dist")].median()))
for i in range(20):
    out = env.step(torch.zeros(env.n, 6, device=env.dev))
print("zero action: base drift", (env.base_pose()[:, :2] - out.info["base_next"][:, :2]).abs().max().item(),
      "obj z", env.obj_pos()[:, 2].mean().item(), "terminated", out.terminated.sum().item(), "tcp", env.tcp_world()[0].tolist())
torch.cuda.synchronize(); t0 = time.time(); n = 100
for i in range(n):
    out = env.step(torch.rand(env.n, 6, device=env.dev) * 2 - 1)
torch.cuda.synchronize(); dt = time.time() - t0
print(f"random: {n*env.n/dt:,.0f} env steps/s; terminated {out.terminated.sum().item()} chassis {out.info['chassis'].sum().item()} finite {torch.isfinite(out.obs).all().item()}")
