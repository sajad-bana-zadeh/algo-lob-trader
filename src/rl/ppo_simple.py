
import math, random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque

def _feat(state):
    # build a small feature vector from state dict
    mid = state.get("mid") or 100.0
    spread = state.get("spread") or 0.01
    pos = state.get("position") or 0.0
    cash = state.get("cash") or 0.0
    pnl = state.get("pnl") or 0.0
    return np.array([mid, spread, pos, pnl], dtype=np.float32)

class Policy(nn.Module):
    def __init__(self, obs_dim, act_dim=3):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(obs_dim, 64), nn.Tanh(),
                                 nn.Linear(64, 64), nn.Tanh())
        self.logits = nn.Linear(64, act_dim)  # 0: hold, 1: buy mkt, 2: sell mkt
        self.value = nn.Linear(64, 1)
    def forward(self, x):
        h = self.net(x)
        return self.logits(h), self.value(h)

def ppo_step(policy, opt, obs, act, adv, ret, old_logp, clip=0.2, vf_coef=0.5, ent_coef=0.01, epochs=4, batch=64):
    obs = torch.as_tensor(obs, dtype=torch.float32)
    act = torch.as_tensor(act, dtype=torch.long)
    adv = torch.as_tensor(adv, dtype=torch.float32)
    ret = torch.as_tensor(ret, dtype=torch.float32)
    old_logp = torch.as_tensor(old_logp, dtype=torch.float32)
    for _ in range(epochs):
        idx = torch.randperm(len(obs))
        for i in range(0, len(obs), batch):
            j = idx[i:i+batch]
            logits, v = policy(obs[j])
            dist = torch.distributions.Categorical(logits=logits)
            logp = dist.log_prob(act[j])
            ratio = (logp - old_logp[j]).exp()
            surr1 = ratio * adv[j]
            surr2 = torch.clamp(ratio, 1-clip, 1+clip) * adv[j]
            pi_loss = -torch.min(surr1, surr2).mean()
            v_loss = ((ret[j] - v.squeeze(-1))**2).mean()
            ent = dist.entropy().mean()
            loss = pi_loss + vf_coef * v_loss - ent_coef * ent
            opt.zero_grad()
            loss.backward()
            opt.step()

def train_rl_main(cfg):
    from ..sim.env import make_env
    env = make_env({'scenario': 'normal', 'seed': cfg.get('seed', 42)})
    steps = int(cfg.get('steps', 2000))
    gamma = float(cfg.get('gamma', 0.99))
    lam = float(cfg.get('gae_lambda', 0.95))

    policy = Policy(obs_dim=4)
    opt = optim.Adam(policy.parameters(), lr=float(cfg.get('lr', 3e-4)))

    obs_buf, act_buf, rew_buf, val_buf, logp_buf = [], [], [], [], []
    ep_rets = []
    state = env.reset()
    state = env._state() if isinstance(state, dict) else state  # ensure dict
    o = _feat(state)

    for t in range(steps):
        with torch.no_grad():
            logits, v = policy(torch.as_tensor(o, dtype=torch.float32).unsqueeze(0))
            dist = torch.distributions.Categorical(logits=logits)
            a = dist.sample().item()
            logp = dist.log_prob(torch.as_tensor(a)).item()
            val = v.item()

        # execute action
        if a == 1:
            env.market("BUY", qty=1.0, ours=True)
        elif a == 2:
            env.market("SELL", qty=1.0, ours=True)
        st = env.step().state
        r = st["pnl"]  # use P&L level as value proxy; we need returns, so delta later
        # compute reward as delta pnl
        if len(ep_rets)==0:
            reward = 0.0
        else:
            reward = r - ep_rets[-1]
        ep_rets.append(r)

        obs_buf.append(o); act_buf.append(a); rew_buf.append(reward); val_buf.append(val); logp_buf.append(logp)
        o = _feat(st)

        # update when enough steps
        if (t+1) % int(cfg.get('update_steps', 256)) == 0:
            # compute advantages (GAE)
            rews = np.array(rew_buf, dtype=np.float32)
            vals = np.array(val_buf + [0.0], dtype=np.float32)
            adv = np.zeros_like(rews)
            lastgaelam = 0
            for i in reversed(range(len(rews))):
                delta = rews[i] + gamma * vals[i+1] - vals[i]
                lastgaelam = delta + gamma * lam * lastgaelam
                adv[i] = lastgaelam
            ret = adv + vals[:-1]
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
            ppo_step(policy, opt, np.array(obs_buf), np.array(act_buf), adv, ret, np.array(logp_buf),
                     clip=float(cfg.get('clip',0.2)), vf_coef=float(cfg.get('vf_coef',0.5)), ent_coef=float(cfg.get('ent',0.01)),
                     epochs=int(cfg.get('epochs',4)), batch=int(cfg.get('batch',64)))
            # clear buffers
            obs_buf.clear(); act_buf.clear(); rew_buf.clear(); val_buf.clear(); logp_buf.clear()
    # done
