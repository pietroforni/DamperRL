import argparse
from pathlib import Path

import numpy as np

from env import Env, Policy, discounted_returns


def evaluate_metrics(policy, x0, theta0, duration, agent_dt):
    env = Env(x=x0, theta=theta0, n_envs=len(x0))
    state = env.state
    total = np.zeros(len(x0))
    x2 = torque2 = 0.0
    steps = round(duration / agent_dt)
    substeps = round(agent_dt / env.delta_t)
    for _ in range(steps):
        torque = (np.zeros(len(x0)) if policy is None else
                  np.clip(policy.mean_action(env.obs(state)), -env.N_max, env.N_max))
        for _ in range(substeps):
            env.integrator(state, torque)
            total += env.reward(state, torque) * env.delta_t
            x2 += np.mean(state['x'] ** 2)
            torque2 += np.mean(torque ** 2)
    return total.mean(), np.sqrt(x2 / (steps * substeps)), np.sqrt(torque2 / (steps * substeps))


def train(seed, args):

    len_episode = args.seconds # seconds
    agent_dt = 0.01
    gamma = 0.99995
    n_starts = 8            # different starting positions per update
    sims_per_start = 4      # simulations from each start (they differ only by the exploration noise)
    n_envs = n_starts * sims_per_start   # 32; up to ~128 costs about the same time per update
    x_range = 0.2           # starting cart position drawn from [-x_range, x_range] m
    theta_range = 0.3       # starting pendulum angle drawn from [-theta_range, theta_range] rad
    eval_every = 1         # updates between evaluations / checkpoints
    np.random.seed(seed)
    policy = Policy()

    # fixed starts for evaluation, so scores are comparable across updates
    eval_x0     = np.array([-0.2, -0.1, 0.1, 0.2, 0.15, -0.15])
    eval_theta0 = np.array([ 0.0,  0.0, 0.0, 0.0, 0.2,  -0.2 ])
    best_score = -np.inf
    baseline = evaluate_metrics(None, eval_x0, eval_theta0, len_episode, agent_dt)
    print(f"seed {seed} | zero torque: return {baseline[0]:+.4f}, cart RMS {baseline[1]:.4f}, torque RMS {baseline[2]:.4f}", flush=True)

    for update in range(args.updates):
        # np.repeat keeps the sims_per_start copies of each start next to each other: [a, a, a, a, b, b, b, b, ...]
        x0     = np.repeat(np.random.uniform(-x_range, x_range, n_starts), sims_per_start)
        theta0 = np.repeat(np.random.uniform(-theta_range, theta_range, n_starts), sims_per_start)
        env = Env(x=x0, theta=theta0, n_envs=n_envs)
        state = env.state

        n_agent_steps = round(len_episode/agent_dt)
        substeps = round(agent_dt/env.delta_t)       # physics steps per agent step
        rewards = np.zeros((n_agent_steps, n_envs))  # time first, so rewards[t] lines up with policy.cache[t]

        # n_envs complete episodes, stepped together
        for step in range(n_agent_steps):
            obs = env.obs(state)                     # (n_envs, 5)
            action = policy.action_sampled(obs)      # (n_envs,), unclipped: its log-prob is what backward() uses
            torque = np.clip(action, -env.N_max, env.N_max)   # what the motor can actually apply

            for _ in range(substeps):
                state = env.integrator(state, torque)
                rewards[step] += env.reward(state, torque) * env.delta_t

        g = discounted_returns(rewards, gamma)       # (n_agent_steps, n_envs)

        # Baseline: at each time step, subtract the mean return of the OTHER simulations from the SAME start.
        # It removes what they share (where they started, and that early steps always have more cost ahead);
        # leaving the simulation itself out keeps the gradient unbiased.
        g_groups = g.reshape(n_agent_steps, n_starts, sims_per_start)
        others = (g_groups.sum(axis=2, keepdims=True) - g_groups) / (sims_per_start - 1)
        advantages = (g_groups - others).reshape(n_agent_steps, n_envs)
        advantages /= advantages.std() + 1e-8        # unit scale, so lr does not depend on the size of the rewards

        #Update policy
        grads_W1 = 0
        grads_W2 = 0
        grads_b1 = 0
        grads_b2 = 0

        for t in range(n_agent_steps):
            policy.backward(t, advantages[t])        # summed over the n_envs simulations
            grads_W1+=policy.grad_W1
            grads_W2+=policy.grad_W2
            grads_b1+=policy.grad_b1
            grads_b2+=policy.grad_b2

        n_samples = n_agent_steps * n_envs
        policy.update(grads_W1/n_samples, grads_W2/n_samples, grads_b1/n_samples, grads_b2/n_samples)

        line = f"update {update:4d}  mean return {rewards.sum(axis=0).mean():+.4f}"
        if update % eval_every == 0:
            score, cart_rms, torque_rms = evaluate_metrics(policy, eval_x0, eval_theta0, len_episode, agent_dt)
            line += f"  |  eval {score:+.4f}, cart RMS {cart_rms:.4f}, torque RMS {torque_rms:.4f}"
            policy.save(f'policy_last_seed{seed}.npz')
            if score > best_score:
                best_score = score
                policy.save(f'policy_best_seed{seed}.npz')
                line += "  saved best"
        print(line, flush=True)

    policy.save(f'policy_last_seed{seed}.npz')
    policy.load(f'policy_best_seed{seed}.npz')
    test_x0 = np.array([-0.18, -0.07, 0.08, 0.19, 0.12, -0.12])
    test_theta0 = np.array([0.1, -0.15, 0.12, -0.1, -0.2, 0.2])
    for name, candidate in [('zero torque', None), ('best policy', policy)]:
        score, cart_rms, torque_rms = evaluate_metrics(candidate, test_x0, test_theta0, len_episode, agent_dt)
        print(f'seed {seed} | held-out {name}: return {score:+.4f}, cart RMS {cart_rms:.4f}, torque RMS {torque_rms:.4f}', flush=True)


FEEDBACK_FEATURES = [0, 2, 3, 4]  # sin(theta), angular velocity, cart displacement and velocity
DEMO_CONTROL_DT = 0.02


def feedback_rollout(gains, x0, theta0, seconds, physics_dt, record=False):
    """Run each candidate on the same initial conditions with bounded torque."""
    shape = (len(gains), len(x0))
    env = Env(x=np.tile(x0, len(gains)), theta=np.tile(theta0, len(gains)),
              n_envs=len(gains) * len(x0), delta_t=physics_dt)
    state = env.state
    steps = round(seconds / DEMO_CONTROL_DT)
    substeps = round(DEMO_CONTROL_DT / physics_dt)
    returns = np.zeros(shape)
    if record:
        positions = np.empty((steps + 1, *shape))
        torques = np.empty((steps, *shape))
        positions[0] = state['x'].reshape(shape)
    for step in range(steps):
        features = env.obs(state)[:, FEEDBACK_FEATURES].reshape(*shape, 4)
        torque = (features * gains[:, None, :]).sum(axis=-1)
        torque = np.clip(torque, -env.N_max, env.N_max).ravel()
        for _ in range(substeps):
            env.integrator(state, torque)
            returns += env.reward(state, torque).reshape(shape) * physics_dt
        if record:
            positions[step + 1] = state['x'].reshape(shape)
            torques[step] = torque.reshape(shape)
    if record:
        return returns, positions, torques
    return returns


def train_feedback(seed, updates, seconds):
    rng = np.random.default_rng(seed)
    gains = np.zeros(4)
    scale = np.array([5, 2, 20, 20])
    for update in range(updates):
        x0 = rng.uniform(-0.2, 0.2, 16)
        theta0 = rng.uniform(-0.3, 0.3, 16)
        perturbations = rng.normal(size=(24, 4)) * scale * max(0.15, 0.91 ** update)
        candidates = np.vstack([gains, gains + perturbations, gains - perturbations])
        scores = feedback_rollout(candidates, x0, theta0, seconds, 0.005).mean(axis=1)
        gains = candidates[scores.argmax()]
    return gains


def run_demo(args):
    from matplotlib.figure import Figure

    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    candidates = [np.zeros(4)]
    for seed in args.seeds:
        gains = train_feedback(seed, args.updates, args.seconds)
        candidates.append(gains)
        print(f'Seed {seed} trained: gains {gains.round(3)}', flush=True)

    # Fixed independent test starts, plus one predefined trajectory for the plot.
    rng = np.random.default_rng(2026)
    x0 = np.r_[0.18, rng.uniform(-0.2, 0.2, 32)]
    theta0 = np.r_[0.15, rng.uniform(-0.3, 0.3, 32)]
    returns, positions, torques = feedback_rollout(
        np.array(candidates), x0, theta0, args.seconds, Env().delta_t, record=True)
    rms_by_start = np.sqrt(np.mean(positions[1:] ** 2, axis=0))
    rms = np.sqrt(np.mean(positions[1:] ** 2, axis=(0, 2)))
    torque_rms = np.sqrt(np.mean(torques ** 2, axis=(0, 2)))
    print(f'Zero torque: cart RMS {rms[0]:.4f} m, mean return {returns[0].mean():+.4f}')
    for index, seed in enumerate(args.seeds, start=1):
        improved = np.count_nonzero(rms_by_start[index] < rms_by_start[0])
        reduction = 100 * (1 - rms[index] / rms[0])
        print(f'Seed {seed}: cart RMS {rms[index]:.4f} m ({reduction:.1f}% lower), '
              f'improved {improved}/{len(x0)} starts, torque RMS {torque_rms[index]:.3f} N m, '
              f'mean return {returns[index].mean():+.4f}')
        # Encode linear feedback as ReLU(z) - ReLU(-z) for the existing Policy loader.
        policy = Policy()
        policy.W1.fill(0)
        policy.W2.fill(0)
        policy.b2[0] = 0
        policy.W1[FEEDBACK_FEATURES, 0] = candidates[index]
        policy.W1[:, 1] = -policy.W1[:, 0]
        policy.W2[:2, 0] = [1, -1]
        policy.save(output / f'feedback_seed{seed}.npz')

    time = np.arange(len(positions)) * DEMO_CONTROL_DT
    fig = Figure(figsize=(8, 5), layout='constrained')
    cart, motor = fig.subplots(2, 1, sharex=True)
    cart.plot(time, positions[:, 0, 0], label='Zero torque', color='0.5')
    cart.plot(time, positions[:, 1, 0], label=f'Learned feedback (seed {args.seeds[0]})')
    cart.set_title('Free decay from x = 0.18 m, θ = 0.15 rad')
    cart.set_ylabel('Cart displacement (m)')
    cart.legend()
    motor.stairs(torques[:, 1, 0], time, baseline=None)
    motor.set_xlabel('Time (s)')
    motor.set_ylabel('Motor torque (N m)')
    for axis in (cart, motor):
        axis.grid(alpha=0.25)
    plot = output / 'damping.png'
    fig.savefig(plot, dpi=160)
    print(f'Saved comparison to {plot}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run a small reproducible training pilot.')
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    parser.add_argument('--updates', type=int)
    parser.add_argument('--seconds', type=float)
    parser.add_argument('--demo', action='store_true', help='Train and evaluate the damping demo')
    parser.add_argument('--output-dir', type=Path, default=Path('damping_demo'))
    args = parser.parse_args()
    args.updates = 20 if args.updates is None else args.updates
    args.seconds = (25.0 if args.demo else 10.0) if args.seconds is None else args.seconds
    minimum_duration = DEMO_CONTROL_DT if args.demo else 0.01
    if args.updates < 1 or not np.isfinite(args.seconds) or args.seconds < minimum_duration:
        parser.error(f'updates must be positive and seconds must be at least {minimum_duration}')
    if args.demo:
        run_demo(args)
    else:
        for seed in args.seeds:
            train(seed, args)
