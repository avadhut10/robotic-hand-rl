"""
Phase D: RL Fine-Tuning & Prior Comparison (D0: SAC-scratch, D2: BC-init SAC,
D3: RLPD-style 50/50 + LayerNorm critics, D4: Residual RL over deployable prior).

Logs config.json + git hash, learning curves (steps & wall-clock), held-out metrics,
tilt sweep {0, 45, 90, 135, 180}, and force/break metrics across seeds.
"""

from __future__ import annotations

import argparse
from collections import deque
import json
import os
from pathlib import Path
import subprocess
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from bc_train import BCActor, load_demo_shards
from controllers.reactive_grasp import ReactiveGraspController
from envs.robotic_hand_env_v2 import RoboticHandEnvV2


def git_hash() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_DIR, text=True).strip()
    except Exception:
        return "unknown"


class ReplayBuffer:
    def __init__(self, obs_dim: int, act_dim: int, capacity: int = 400_000) -> None:
        self.capacity = capacity
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.act = np.zeros((capacity, act_dim), dtype=np.float32)
        self.rew = np.zeros((capacity, 1), dtype=np.float32)
        self.done = np.zeros((capacity, 1), dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def add(self, o: np.ndarray, a: np.ndarray, r: float, no: np.ndarray, d: bool) -> None:
        self.obs[self.ptr] = o
        self.act[self.ptr] = a
        self.rew[self.ptr, 0] = r
        self.next_obs[self.ptr] = no
        self.done[self.ptr, 0] = float(d)
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, rng: np.random.Generator) -> tuple[torch.Tensor, ...]:
        idx = rng.integers(0, self.size, size=batch_size)
        return (
            torch.from_numpy(self.obs[idx]),
            torch.from_numpy(self.act[idx]),
            torch.from_numpy(self.rew[idx]),
            torch.from_numpy(self.next_obs[idx]),
            torch.from_numpy(self.done[idx]),
        )


class SquashedGaussianActor(nn.Module):
    """256x256 LayerNorm MLP matching BCActor trunk, with learned log_std."""

    def __init__(self, obs_dim: int, act_dim: int = 6, hidden: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Linear(hidden, act_dim),
        )
        self.log_std = nn.Parameter(torch.full((act_dim,), -1.2))

    def load_bc_weights(self, bc_state_dict: dict) -> None:
        cleaned = {k.removeprefix("net."): v for k, v in bc_state_dict.items()}
        self.net.load_state_dict(cleaned, strict=True)

    def forward_mu(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.net(x))

    def sample(self, x: torch.Tensor, deterministic: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        mean_raw = self.net(x)
        if deterministic:
            return torch.tanh(mean_raw), torch.zeros(x.shape[0], 1)
        std = torch.exp(torch.clamp(self.log_std, -5.0, 0.5)).unsqueeze(0).expand_as(mean_raw)
        dist = torch.distributions.Normal(mean_raw, std)
        u = dist.rsample()
        a = torch.tanh(u)
        log_prob = dist.log_prob(u) - torch.log(torch.clamp(1.0 - a.pow(2), min=1e-6))
        return a, log_prob.sum(dim=-1, keepdim=True)


class TwinQCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int = 6, hidden: int = 256, use_layernorm: bool = True) -> None:
        super().__init__()
        def make_q() -> nn.Sequential:
            layers: list[nn.Module] = [nn.Linear(obs_dim + act_dim, hidden)]
            if use_layernorm:
                layers.append(nn.LayerNorm(hidden))
            layers.append(nn.ReLU())
            layers.append(nn.Linear(hidden, hidden))
            if use_layernorm:
                layers.append(nn.LayerNorm(hidden))
            layers.append(nn.ReLU())
            layers.append(nn.Linear(hidden, 1))
            return nn.Sequential(*layers)

        self.q1 = make_q()
        self.q2 = make_q()

    def forward(self, obs: torch.Tensor, act: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        xu = torch.cat([obs, act], dim=-1)
        return self.q1(xu), self.q2(xu)


def make_env(split: str = "train", max_tilt_deg: float = 135.0, pulse_max: float = 2.0, blind: bool = False) -> RoboticHandEnvV2:
    return RoboticHandEnvV2(
        object_type="random",
        grasp_mode="power",
        split=split,
        procedural=True,
        domain_rand=True,
        force_sensor=True,
        blind=blind,
        history_len=4,
        max_tilt_deg=max_tilt_deg,
        pulse_range=(0.5, pulse_max) if pulse_max > 0 else (0.0, 0.0),
        excess_force_weight=0.02,
        break_penalty=10.0,
    )


def prefill_buffer_from_demos(buf: ReplayBuffer, demo_dir: Path, obs_mean: np.ndarray, obs_std: np.ndarray, max_items: int = 150_000) -> int:
    shards = sorted(demo_dir.glob("shard_*.npz"))
    added = 0
    for sp in shards:
        d = np.load(sp, allow_pickle=False)
        obs = ((d["obs_student"] - obs_mean) / obs_std).astype(np.float32)
        act = d["action"].astype(np.float32)
        rew = d["reward"].astype(np.float32)
        done = d["done"].astype(bool)
        for i in range(len(obs) - 1):
            if done[i]:
                continue
            buf.add(obs[i], act[i], float(rew[i]), obs[i + 1], bool(done[i + 1]))
            added += 1
            if added >= max_items:
                return added
    return added


@torch.no_grad()
def evaluate_agent(
    actor: SquashedGaussianActor,
    obs_mean: np.ndarray,
    obs_std: np.ndarray,
    split: str,
    n_episodes: int = 20,
    max_tilt_deg: float = 135.0,
    pulse_max: float = 2.0,
    residual_prior: bool = False,
    blind: bool = False,
) -> dict:
    env = make_env(split=split, max_tilt_deg=max_tilt_deg, pulse_max=pulse_max, blind=blind)
    prior_ctrl = ReactiveGraspController(env._ctrl_low, env._ctrl_high, use_teacher=False) if residual_prior else None
    fs_slice = slice(-env._frame_dim + 19, -env._frame_dim + 24)
    actor.eval()

    succ, broken, dropped, hold_f, peak_f, f_margin = [], [], [], [], [], []
    base_seed = 80000 if split == "held_out" else 70000
    for i in range(n_episodes):
        obs, info = env.reset(seed=base_seed + i, options={"tilt_deg": max_tilt_deg} if max_tilt_deg in (0.0, 45.0, 90.0, 135.0, 180.0) and split == "held_out" else None)
        if prior_ctrl is not None:
            prior_ctrl.reset()
        ep_s, ep_b, ep_d = False, False, False
        last_info = info
        for _ in range(env.max_episode_steps):
            x = ((obs - obs_mean) / obs_std).astype(np.float32)
            a_pi, _ = actor.sample(torch.from_numpy(x).unsqueeze(0), deterministic=True)
            a_pi_np = a_pi.squeeze(0).numpy()
            if prior_ctrl is not None:
                a_base = prior_ctrl.act(obs, grasp_mode=info["grasp_mode"], force_sensor_slice=fs_slice)
                act = np.clip(a_base + 0.3 * a_pi_np, -1.0, 1.0).astype(np.float32)
            else:
                act = a_pi_np
            obs, _, term, trunc, info = env.step(act)
            ep_s = ep_s or bool(info["is_success"])
            ep_b = ep_b or bool(info["broken"])
            ep_d = ep_d or bool(info["dropped"])
            last_info = info
            if term or trunc:
                break
        succ.append(float(ep_s))
        broken.append(float(ep_b))
        dropped.append(float(ep_d))
        hold_f.append(float(last_info.get("mean_hold_force", 0.0)))
        peak_f.append(float(last_info.get("peak_force", 0.0)))
        f_margin.append(float(last_info.get("force_margin", 0.0)))

    env.close()
    return {
        "success_rate": round(float(np.mean(succ)), 4),
        "broken_rate": round(float(np.mean(broken)), 4),
        "drop_rate": round(float(np.mean(dropped)), 4),
        "mean_hold_force_N": round(float(np.mean(hold_f)), 3),
        "mean_peak_force_N": round(float(np.mean(peak_f)), 3),
        "mean_force_margin_N": round(float(np.mean(f_margin)), 3),
    }


def run_method(
    method: str,
    seed: int,
    total_steps: int,
    eval_every: int,
    demo_dir: Path,
    bc_ckpt_path: Path,
    out_dir: Path,
    batch_size: int = 128,
    critic_warmup: int = 1500,
    utd_rlpd: int = 2,
) -> dict:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    env = make_env(split="train", max_tilt_deg=135.0, pulse_max=2.0)
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.shape[0]
    fs_slice = slice(-env._frame_dim + 19, -env._frame_dim + 24)

    bc_ckpt = torch.load(bc_ckpt_path, map_location="cpu", weights_only=False)
    obs_mean = bc_ckpt["obs_mean"].astype(np.float32)
    obs_std = bc_ckpt["obs_std"].astype(np.float32)

    actor = SquashedGaussianActor(obs_dim, act_dim, hidden=256)
    critic = TwinQCritic(obs_dim, act_dim, hidden=256, use_layernorm=True)
    critic_tgt = TwinQCritic(obs_dim, act_dim, hidden=256, use_layernorm=True)
    critic_tgt.load_state_dict(critic.state_dict())

    actor_lr = 1e-4 if method == "D2_bc_init_sac" else 3e-4
    actor_opt = torch.optim.Adam(actor.parameters(), lr=actor_lr)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=3e-4)
    log_alpha = torch.tensor(np.log(0.05), requires_grad=True, dtype=torch.float32)
    alpha_opt = torch.optim.Adam([log_alpha], lr=3e-4)
    target_entropy = -float(act_dim)

    online_buf = ReplayBuffer(obs_dim, act_dim, capacity=max(200_000, total_steps))
    demo_buf = ReplayBuffer(obs_dim, act_dim, capacity=160_000)

    critic_warmup_steps = 0
    utd = 1
    rlpd_50_50 = False
    residual_prior = False
    bc_reg_weight = 0.0

    if method == "D2_bc_init_sac":
        actor.load_bc_weights(bc_ckpt["state_dict"])
        prefill_buffer_from_demos(online_buf, demo_dir, obs_mean, obs_std, max_items=60_000)
        critic_warmup_steps = critic_warmup
        bc_reg_weight = 0.05
    elif method == "D3_rlpd":
        actor.load_bc_weights(bc_ckpt["state_dict"])
        prefill_buffer_from_demos(demo_buf, demo_dir, obs_mean, obs_std, max_items=60_000)
        utd = utd_rlpd
        rlpd_50_50 = True
    elif method == "D4_residual":
        residual_prior = True

    prior_ctrl = ReactiveGraspController(env._ctrl_low, env._ctrl_high, use_teacher=False) if residual_prior else None

    obs, info = env.reset(seed=seed)
    if prior_ctrl is not None:
        prior_ctrl.reset()

    t0 = time.perf_counter()
    curve = []
    grad_steps = 0
    gamma = 0.99
    tau = 0.005

    for step in range(1, total_steps + 1):
        x_obs = ((obs - obs_mean) / obs_std).astype(np.float32)
        if step < 1000 and method in ("D0_sac_scratch", "D4_residual"):
            a_pi_np = env.action_space.sample()
        else:
            with torch.no_grad():
                a_t, _ = actor.sample(torch.from_numpy(x_obs).unsqueeze(0), deterministic=False)
                a_pi_np = a_t.squeeze(0).numpy()

        if residual_prior and prior_ctrl is not None:
            a_base = prior_ctrl.act(obs, grasp_mode=info["grasp_mode"], force_sensor_slice=fs_slice)
            exec_act = np.clip(a_base + 0.3 * a_pi_np, -1.0, 1.0).astype(np.float32)
        else:
            exec_act = a_pi_np

        next_obs, rew, term, trunc, info = env.step(exec_act)
        x_next = ((next_obs - obs_mean) / obs_std).astype(np.float32)
        online_buf.add(x_obs, a_pi_np, float(rew), x_next, bool(term))

        if term or trunc:
            obs, info = env.reset()
            if prior_ctrl is not None:
                prior_ctrl.reset()
        else:
            obs = next_obs

        # Updates
        if online_buf.size >= batch_size and (step >= 500 or method in ("D2_bc_init_sac", "D3_rlpd")):
            for _ in range(utd):
                if rlpd_50_50 and demo_buf.size >= batch_size // 2:
                    bo, ba, br, bno, bd = online_buf.sample(batch_size // 2, rng)
                    do, da, dr, dno, dd = demo_buf.sample(batch_size // 2, rng)
                    bo = torch.cat([bo, do], dim=0)
                    ba = torch.cat([ba, da], dim=0)
                    br = torch.cat([br, dr], dim=0)
                    bno = torch.cat([bno, dno], dim=0)
                    bd = torch.cat([bd, dd], dim=0)
                else:
                    bo, ba, br, bno, bd = online_buf.sample(batch_size, rng)

                alpha = log_alpha.exp().detach()
                with torch.no_grad():
                    na, nlp = actor.sample(bno, deterministic=False)
                    tq1, tq2 = critic_tgt(bno, na)
                    target_q = br + gamma * (1.0 - bd) * (torch.min(tq1, tq2) - alpha * nlp)

                q1, q2 = critic(bo, ba)
                critic_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)
                critic_opt.zero_grad()
                critic_loss.backward()
                critic_opt.step()

                # Update target critic
                with torch.no_grad():
                    for p, tp in zip(critic.parameters(), critic_tgt.parameters()):
                        tp.data.mul_(1.0 - tau).add_(tau * p.data)

                grad_steps += 1
                if grad_steps > critic_warmup_steps:
                    pi_a, pi_lp = actor.sample(bo, deterministic=False)
                    pq1, pq2 = critic(bo, pi_a)
                    actor_loss = (alpha * pi_lp - torch.min(pq1, pq2)).mean()
                    if bc_reg_weight > 0.0:
                        decay = max(0.0, 1.0 - step / float(total_steps))
                        actor_loss = actor_loss + (bc_reg_weight * decay) * F.mse_loss(pi_a, ba)
                    actor_opt.zero_grad()
                    actor_loss.backward()
                    actor_opt.step()

                    alpha_loss = -(log_alpha * (pi_lp + target_entropy).detach()).mean()
                    alpha_opt.zero_grad()
                    alpha_loss.backward()
                    alpha_opt.step()

        if step % eval_every == 0 or step == total_steps:
            ho = evaluate_agent(actor, obs_mean, obs_std, "held_out", n_episodes=15, residual_prior=residual_prior)
            pt = {"step": step, "wall_s": round(time.perf_counter() - t0, 1), **ho}
            curve.append(pt)
            print(f"  [{method} s={seed}] step={step:6d}/{total_steps} ({pt['wall_s']:5.1f}s) | held_out_succ={ho['success_rate']*100:5.1f}% brk={ho['broken_rate']*100:4.1f}% force={ho['mean_hold_force_N']:.2f}N")

    env.close()

    # Final held-out + tilt sweep
    final_ho = evaluate_agent(actor, obs_mean, obs_std, "held_out", n_episodes=25, residual_prior=residual_prior)
    tilt_sweep = {}
    for td in (0.0, 45.0, 90.0, 135.0, 180.0):
        tilt_sweep[str(int(td))] = evaluate_agent(
            actor, obs_mean, obs_std, "held_out", n_episodes=15, max_tilt_deg=td, pulse_max=2.0, residual_prior=residual_prior
        )

    run_out = out_dir / f"{method}_s{seed}"
    run_out.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": actor.state_dict(), "obs_mean": obs_mean, "obs_std": obs_std, "obs_dim": obs_dim}, run_out / "actor.pt")
    cfg = {"method": method, "seed": seed, "total_steps": total_steps, "git_hash": git_hash()}
    (run_out / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    res = {"method": method, "seed": seed, "curve": curve, "final_held_out": final_ho, "tilt_sweep": tilt_sweep}
    (run_out / "metrics.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

    return res


def _worker_run(job: tuple) -> dict:
    method, seed, total_steps, eval_every, demo_dir, bc_ckpt, out_dir, batch_size, critic_warmup, utd_rlpd = job
    print(f"=== Starting {method} (seed={seed}) ===", flush=True)
    return run_method(
        method, seed, total_steps, eval_every, Path(demo_dir), Path(bc_ckpt), Path(out_dir),
        batch_size=batch_size, critic_warmup=critic_warmup, utd_rlpd=utd_rlpd,
    )


def main() -> None:
    import multiprocessing as mp

    parser = argparse.ArgumentParser()
    parser.add_argument("--methods", nargs="+", default=["D0_sac_scratch", "D2_bc_init_sac", "D3_rlpd", "D4_residual"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    parser.add_argument("--total-steps", type=int, default=6000)
    parser.add_argument("--eval-every", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--critic-warmup", type=int, default=1500)
    parser.add_argument("--utd-rlpd", type=int, default=2)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--demo-dir", type=str, default=str(PROJECT_DIR / "data" / "demos"))
    parser.add_argument("--bc-ckpt", type=str, default=str(PROJECT_DIR / "models" / "bc" / "bc_dagger.pt"))
    parser.add_argument("--out-dir", type=str, default=str(PROJECT_DIR / "runs" / "step2_rl"))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    jobs = [
        (method, seed, args.total_steps, args.eval_every, args.demo_dir, args.bc_ckpt, str(out_dir), args.batch_size, args.critic_warmup, args.utd_rlpd)
        for method in args.methods
        for seed in args.seeds
    ]
    if args.workers > 1:
        with mp.Pool(processes=args.workers) as pool:
            all_runs = pool.map(_worker_run, jobs, chunksize=1)
    else:
        all_runs = [_worker_run(j) for j in jobs]

    summary_path = PROJECT_DIR / "results" / "step2_rl_comparison.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps({"git_hash": git_hash(), "runs": all_runs}, indent=2), encoding="utf-8")
    print(f"Saved RL comparison -> {summary_path}")


if __name__ == "__main__":
    main()
