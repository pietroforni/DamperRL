import os, sys
import numpy as np
from env import Env, Policy, discounted_returns


def rollout(torque_fn, x0, theta0, len_episode, agent_dt, delta_t=0.0001):
    """Runs B simulations without exploration noise. Returns the return (B,), x and torque at every agent step (B, T)."""
    env     = Env(x=x0, theta=theta0, n_envs=len(x0), delta_t=delta_t)
    state   = env.state
    n_steps = round(len_episode/agent_dt)
    total   = np.zeros(len(x0))
    xs, torques = np.zeros((n_steps, len(x0))), np.zeros((n_steps, len(x0)))
    for step in range(n_steps):
        torque = np.clip(torque_fn(env.obs(state)), -env.N_max, env.N_max)
        for _ in range(round(agent_dt/delta_t)):
            state  = env.integrator(state, torque)
            total += env.reward(state, torque) * delta_t
        xs[step], torques[step] = state['x'], torque
    return total, xs.T, torques.T


zero_torque = lambda obs: 0 * obs[:, 0]


def report(name, total, xs, torques):
    rms = lambda v: np.sqrt(np.mean(v**2))
    print(f'{name}: return {total.mean():+.4f}, cart RMS {rms(xs):.4f} m, torque RMS {rms(torques):.3f} N m', flush=True)


def train_reinforce(seed, n_updates=300, len_episode=20):
    agent_dt       = 0.01
    delta_t        = 0.001  # physics step for training: 10x faster than the default, energy drifts ~1% in 20 s
    gamma          = 0.99995
    n_starts       = 8      # different starting positions per update
    sims_per_start = 4      # simulations from each start, they differ only by the exploration noise
    n_envs         = n_starts * sims_per_start
    n_steps        = round(len_episode/agent_dt)
    np.random.seed(seed)
    policy = Policy()

    # fixed starts, so evaluation scores are comparable across updates
    eval_x0     = np.array([-0.2, -0.1, 0.1, 0.2, 0.15, -0.15])
    eval_theta0 = np.array([ 0.0,  0.0, 0.0, 0.0, 0.2,  -0.2 ])
    best_score  = -np.inf

    for update in range(n_updates):
        # [a, a, a, a, b, b, b, b, ...]: sims_per_start copies of each start next to each other
        x0      = np.repeat(np.random.uniform(-0.2, 0.2, n_starts), sims_per_start)
        theta0  = np.repeat(np.random.uniform(-0.3, 0.3, n_starts), sims_per_start)
        env     = Env(x=x0, theta=theta0, n_envs=n_envs, delta_t=delta_t)
        state   = env.state
        rewards = np.zeros((n_steps, n_envs))   # time first, so rewards[t] lines up with policy.cache[t]

        for step in range(n_steps):
            action = policy.action_sampled(env.obs(state))    # unclipped: backward() uses its log-prob
            torque = np.clip(action, -env.N_max, env.N_max)
            for _ in range(round(agent_dt/env.delta_t)):
                state = env.integrator(state, torque)
                rewards[step] += env.reward(state, torque) * env.delta_t

        # baseline: at each time step, the mean return of the OTHER simulations from the same start
        g      = discounted_returns(rewards, gamma).reshape(n_steps, n_starts, sims_per_start)
        others = (g.sum(axis=2, keepdims=True) - g) / (sims_per_start - 1)
        adv    = (g - others).reshape(n_steps, n_envs)
        adv   /= adv.std() + 1e-8

        grads = [0, 0, 0, 0]
        for t in range(n_steps):
            policy.backward(t, adv[t])          # summed over the n_envs simulations
            grads = [s + g for s, g in zip(grads, (policy.grad_W1, policy.grad_W2, policy.grad_b1, policy.grad_b2))]
        policy.update(*(g / adv.size for g in grads))

        line = f'update {update:4d}  mean return {rewards.sum(axis=0).mean():+.4f}'
        if update % 10 == 0 or update == n_updates - 1:
            score = rollout(policy.mean_action, eval_x0, eval_theta0, len_episode, agent_dt, delta_t)[0].mean()
            line += f'  |  eval {score:+.4f}'
            if score > best_score:
                best_score = score
                policy.save(f'policy_best_seed{seed}.npz')
                line += '  saved best'
        print(line, flush=True)

    policy.save(f'policy_last_seed{seed}.npz')
    policy.load(f'policy_best_seed{seed}.npz')
    test_x0     = np.array([-0.18, -0.07, 0.08, 0.19, 0.12, -0.12])
    test_theta0 = np.array([ 0.1,  -0.15, 0.12, -0.1, -0.2,  0.2 ])
    report(f'seed {seed} | held-out zero torque', *rollout(zero_torque, test_x0, test_theta0, len_episode, agent_dt))
    report(f'seed {seed} | held-out best policy', *rollout(policy.mean_action, test_x0, test_theta0, len_episode, agent_dt))


def demo(seeds=(0, 1, 2), len_episode=25, agent_dt=0.01):
    """Best REINFORCE policy of each seed against zero torque, from 33 starts not used in training.
    The first start is plotted to damping.png."""
    from matplotlib.figure import Figure

    rng    = np.random.default_rng(2026)
    x0     = np.r_[0.18, rng.uniform(-0.2, 0.2, 32)]
    theta0 = np.r_[0.15, rng.uniform(-0.3, 0.3, 32)]
    runs   = {'zero torque': rollout(zero_torque, x0, theta0, len_episode, agent_dt)}
    for seed in seeds:
        if not os.path.exists(f'policy_best_seed{seed}.npz'):
            train_reinforce(seed)
        policy = Policy()
        policy.load(f'policy_best_seed{seed}.npz')
        runs[f'seed {seed}'] = rollout(policy.mean_action, x0, theta0, len_episode, agent_dt)

    rms_zero = np.sqrt(np.mean(runs['zero torque'][1]**2, axis=1))
    for name, (total, xs, torques) in runs.items():
        improved = (np.sqrt(np.mean(xs**2, axis=1)) < rms_zero).sum()
        report(f'{name} ({improved}/{len(x0)} starts improved)', total, xs, torques)

    time = np.arange(1, len(xs[0]) + 1) * agent_dt
    fig  = Figure(figsize=(8, 5), layout='constrained')
    cart, motor = fig.subplots(2, 1, sharex=True)
    cart.plot(time, runs['zero torque'][1][0], label='Zero torque', color='0.5')
    cart.plot(time, runs[f'seed {seeds[0]}'][1][0], label=f'REINFORCE policy (seed {seeds[0]})')
    cart.set(title='Free decay from x = 0.18 m, θ = 0.15 rad', ylabel='Cart displacement (m)')
    cart.legend()
    motor.stairs(runs[f'seed {seeds[0]}'][2][0], np.r_[0, time], baseline=None)
    motor.set(xlabel='Time (s)', ylabel='Motor torque (N m)')
    for axis in (cart, motor):
        axis.grid(alpha=0.25)
    fig.savefig('damping.png', dpi=160)


if __name__ == '__main__':
    # python training.py       -> trains seeds 0, 1, 2 with REINFORCE, saves policy_best_seed*.npz
    # python training.py demo  -> those policies against zero torque, plot in damping.png (trains them if missing)
    if sys.argv[1:] == ['demo']:
        demo()
    else:
        for seed in (0, 1, 2):
            train_reinforce(seed)
