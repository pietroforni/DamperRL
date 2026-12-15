import os, sys
import numpy as np
from env import Env, Policy, discounted_returns


def rollout(torque_fn, x0, theta0, len_episode, agent_dt, delta_t=0.0001):
    """Runs B simulations without exploration noise. Returns the return (B,), and x, theta and torque
    at every agent step (B, T)."""
    env     = Env(x=x0, theta=theta0, n_envs=len(x0), delta_t=delta_t)
    state   = env.state
    n_steps = round(len_episode/agent_dt)
    total   = np.zeros(len(x0))
    xs, thetas, torques = (np.zeros((n_steps, len(x0))) for _ in range(3))
    for step in range(n_steps):
        torque = np.clip(torque_fn(env.obs(state)), -env.N_max, env.N_max)
        for _ in range(round(agent_dt/delta_t)):
            state  = env.integrator(state, torque)
            total += env.reward(state, torque) * delta_t
        xs[step], thetas[step], torques[step] = state['x'], state['theta'], torque
    return total, xs.T, thetas.T, torques.T


zero_torque = lambda obs: 0 * obs[:, 0]


def report(name, total, xs, thetas, torques):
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
    The first start of seed 0 is animated to damping.gif."""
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
    for name, run in runs.items():
        improved = (np.sqrt(np.mean(run[1]**2, axis=1)) < rms_zero).sum()
        report(f'{name} ({improved}/{len(x0)} starts improved)', *run)

    # start 0 only, with the starting state in front, one frame every 0.1 s
    off, on = [[np.r_[start, v[0]][::10] for start, v in ((x0[0], run[1]), (theta0[0], run[2]))]
               for run in (runs['zero torque'], runs[f'seed {seeds[0]}'])]
    animate(off, on, agent_dt * 10)


def animate(off, on, frame_dt, path='damping.gif'):
    """Side by side cart + pendulum with the motor off and with the policy, and the two x(t) traces below.
    off, on: [x, theta], one value per frame."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    bg, ink, grey, teal, bob = '#f4f7fa', '#1f2d3d', '#66778c', '#0e8073', '#e3a050'
    e, wall, cart_w, mid = 1.0, -1.7, 0.55, 0.185     # arm length, wall position, cart width, cart centre height [m]
    fig = plt.figure(figsize=(9.27, 5.71), facecolor=bg)
    fig.text(0.085, 0.93, 'Cart vibration damper', size=22, weight='bold', color=ink)
    fig.text(0.085, 0.88, 'Free decay  /  Same initial displacement and angle', size=10.5, color=grey)
    clock = fig.text(0.965, 0.93, '', size=13, family='monospace', ha='right', color=ink)

    scenes = []
    for left, (label, color) in zip((0.108, 0.57), (('Motor off', grey), ('Learned torque', teal))):
        ax = fig.add_axes([left, 0.435, 0.37, 0.35], facecolor=bg)
        ax.set(xlim=(wall - 0.15, 1.45), ylim=(-1.25, 0.65), aspect='equal', xticks=[], yticks=[])
        for side in ax.spines.values():
            side.set_color('#d5dde6')
        ax.text(0.05, 0.88, label, transform=ax.transAxes, size=12, weight='bold', color=color)
        ax.plot([wall, 1.25], [0, 0], color=grey, lw=1.2)
        ax.axvline(0, color='#d5dde6', ls='--', lw=0.8)
        ax.add_patch(plt.Rectangle((wall - 0.08, 0), 0.08, 0.36, fc=bg, ec=grey, hatch='////'))
        scenes.append(dict(
            spring = ax.plot([], [], color=ink, lw=1.6)[0],
            cart   = ax.add_patch(plt.Rectangle((0, 0.07), cart_w, 0.23, fc=color, ec=ink, lw=1.2)),
            wheels = [ax.add_patch(plt.Circle((0, 0.05), 0.05, fc=bg, ec=ink, lw=1)) for _ in range(2)],
            rod    = ax.plot([], [], color=ink, lw=2.2)[0],
            bob    = ax.add_patch(plt.Circle((0, -e), 0.09, fc=bob, ec=ink, lw=1.2, zorder=3)),
            pivot  = ax.add_patch(plt.Circle((0, mid), 0.03, fc='white', ec=ink, lw=1, zorder=4))))

    time = np.arange(len(off[0])) * frame_dt
    plot = fig.add_axes([0.085, 0.125, 0.88, 0.225], facecolor=bg)
    plot.set(xlim=(0, time[-1]), ylim=(-0.2, 0.2), xlabel='Simulation time (s)', ylabel='Cart displacement (m)')
    plot.axhline(0, color='#d5dde6', lw=0.8)
    for side in plot.spines.values():
        side.set_color('#d5dde6')
    plot.tick_params(colors=grey, labelsize=8)
    traces = [plot.plot([], [], color=c, lw=1.6, label=l)[0] for c, l in ((grey, 'Motor off'), (teal, 'Learned torque'))]
    dots   = [plot.plot([], [], 'o', color=c, ms=4)[0] for c in (grey, teal)]
    cursor = plot.axvline(0, color=grey, lw=0.6)
    plot.legend(loc='upper right', frameon=False, fontsize=8)

    def frame(i):
        clock.set_text(f'{time[i]:04.1f} s')
        cursor.set_xdata([time[i]])
        for scene, run, trace, dot in zip(scenes, (off, on), traces, dots):
            x, theta = run[0][i], run[1][i]
            end = x - cart_w/2
            scene['spring'].set_data(np.r_[wall, np.linspace(wall + 0.1, end - 0.1, 14), end],
                                     mid + np.r_[0, 0.06 * (-1)**np.arange(14), 0])
            scene['cart'].set_x(x - cart_w/2)
            for wheel, dx in zip(scene['wheels'], (-0.17, 0.17)):
                wheel.center = (x + dx, 0.05)
            scene['pivot'].center = (x, mid)
            scene['bob'].center   = (x + e * np.sin(theta), mid - e * np.cos(theta))
            scene['rod'].set_data([x, x + e * np.sin(theta)], [mid, mid - e * np.cos(theta)])
            trace.set_data(time[:i+1], run[0][:i+1])
            dot.set_data([time[i]], [x])

    FuncAnimation(fig, frame, frames=len(time)).save(path, writer=PillowWriter(fps=round(1/frame_dt)), dpi=100)


if __name__ == '__main__':
    # python training.py       -> trains seeds 0, 1, 2 with REINFORCE, saves policy_best_seed*.npz
    # python training.py demo  -> those policies against zero torque, animation in damping.gif (trains them if missing)
    if sys.argv[1:] == ['demo']:
        demo()
    else:
        for seed in (0, 1, 2):
            train_reinforce(seed)
