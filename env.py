import math
import numpy as np

class Env():
    def __init__(self, theta=0, x=0, F_t= lambda t : 0, M=10, m=1, K=10, e=1, g=9.81, delta_t=0.0001, n_envs=None,
                 N_max=5.0, c_torque=2e-4):
        # N_max   : torque limit [N m]; the training loop clips the action to +-N_max before applying it
        # c_torque: weight of the torque cost in the reward
        # n_envs=None: one simulation, every state entry is a float (this is what viz.py uses)
        # n_envs=B   : B simulations stepped together, every state entry is an array of shape (B,).
        #              theta and x can be a number (same start for all) or an array with one value per simulation.
        if n_envs is None:
            init = lambda v: float(v)
        else:
            init = lambda v: np.broadcast_to(np.asarray(v, dtype=float), (n_envs,)).copy()
        self.n_envs = n_envs

        self.theta    = init(theta)   #angle pendulum
        self.d_theta  = init(0)
        self.dd_theta = init(0)

        self.x   =      init(x)       #pos cart
        self.d_x =      init(0)
        self.dd_x=      init(0)

        self.F_t =      F_t     #disturbance force (function)
        self.M   =      M       #mass cart
        self.m   =      m       #mass pendulum
        self.K   =      K       #spring stiffness 
        self.e   =      e       #lenght arm pendulum
        self.g   =      g       #gravity
        self.N_max    = N_max
        self.c_torque = c_torque

        self.delta_t  = delta_t
        self.time     = 0

        self.state = {
            'theta'     : self.theta, 
            'd_theta'   : self.d_theta,
            'dd_theta'  : self.dd_theta,
            'x'         : self.x,
            'd_x'       : self.d_x,
            'dd_x'      : self.dd_x,
            'F_t'       : self.F_t,
            'M'         : self.M,
            'm'         : self.m,
            'K'         : self.K,
            'e'         : self.e,
            'g'         : self.g,
            'N_max'     : self.N_max,
            'c_torque'  : self.c_torque,
            'delta_t'   : self.delta_t,
            'time'      : self.time,}

    @staticmethod
    def obs(state):
        """[sin_theta, cos_theta, d_theta, x, d_x]: shape (5,) for one simulation, (B, 5) for B simulations"""
        return np.stack([np.sin(state['theta']), np.cos(state['theta']), state['d_theta'], state['x'], state['d_x']], axis=-1)

    @staticmethod
    def energy(state):
        kinetic = (0.5 * (state['M'] + state['m']) * state['d_x']**2
                   + 0.5 * state['m'] * state['e']**2 * state['d_theta']**2
                   + state['m'] * state['e'] * np.cos(state['theta'])
                   * state['d_x'] * state['d_theta'])
        elastic = 0.5 * state['K'] * state['x']**2
        gravitational = state['m'] * state['g'] * state['e'] * (1 - np.cos(state['theta']))
        return kinetic + elastic + gravitational

    @staticmethod
    def dynamics(state, action):
        # action: one torque, or an array with one torque per simulation
        me              = state['m'] * state['e']
        F_t             = state['F_t'](state['time'])
        N_t             = action
        theta           = state['theta']
        if isinstance(theta, float):   # one simulation: math is several times faster than numpy on plain floats
            cos, sin    = math.cos(theta), math.sin(theta)
        else:
            cos, sin    = np.cos(theta), np.sin(theta)

        D               = (state['M'] + state['m']) * (state['m'] * state['e']**2) - (me * cos)**2
        b_1             = F_t - state['K'] * state['x'] + me * state['d_theta']**2 * sin
        b_2             = N_t - me * state['g'] * sin

        state['dd_x']      = (state['m'] * state['e']**2 * b_1 - me * cos * b_2)/D
        state['dd_theta']  = ((state['M'] + state['m'])*b_2 - me * cos * b_1)/D

        return state

    @staticmethod
    def integrator(state, action): # we assume constant acceleration during delta_t
    
        state = Env.dynamics(state,action)
        
        state['theta']     += state['d_theta']  * state['delta_t'] + 0.5 * state['dd_theta'] * state['delta_t']**2
        state['d_theta']   += state['dd_theta'] * state['delta_t']
        
        state['x']         += state['d_x']  * state['delta_t'] + 0.5 * state['dd_x'] * state['delta_t']**2
        state['d_x']       += state['dd_x'] * state['delta_t']

        state['time']      += state['delta_t']

        return state

    @staticmethod
    def reward(state, torque):
        """-(vibration energy of the cart) - (torque cost), per second.
        d_x^2 + omega^2 x^2 is the cart's spring + kinetic energy divided by (M+m)/2. Unlike d_x^2 alone,
        it does not drop to zero at every turning point, so it only goes down when energy is really removed.
        torque: the torque actually applied (after clipping to +-N_max)."""
        omega2 = state['K'] / (state['M'] + state['m'])
        return - (state['d_x']**2 + omega2 * state['x']**2) - state['c_torque'] * torque**2



class Policy():
    def __init__(self, input_size = 5, output_size = 2, h_size=32, log_std_min=-3.0, log_std_max=0.5):
        self.W1 = np.random.rand(input_size, h_size)
        self.b1 = np.zeros(h_size)
        self.W2 = 0.01 * np.random.rand(h_size, output_size) # this very small so that mu and log_std are near 0
        self.b2 = np.array([0,-0.7])

        self.lr = 1.0       # large because the advantages are normalised to std 1 (0.03 did not move at all)
        self.cache = []     # one entry per action_sampled() call, emptied by update()

        # std = exp(log_std) is kept between 0.05 and 1.65: without a bound it can run away,
        # the torques explode and the simulation ends in NaN
        self.log_std_min = log_std_min
        self.log_std_max = log_std_max

        #TODO: check if we want to be able to increase the number of hidden layers 
        # W1 [input_size,h_size]
        #n_hidd_layers x W2 [h_size,h_size]
        #W3 [h_size, output_size]

    def relu(self, x):
        return  x * (x > 0)
    
    def forward(self, obs):
        self.h1 = obs @ self.W1 + self.b1
        self.a1 = self.relu(self.h1)
        self.out = self.a1 @ self.W2 + self.b2
        return self.out

    def action_sampled(self, obs):
        # obs: shape (5,) -> one action, or (B, 5) -> B actions
        out = self.forward(obs)
        self.mu = out[..., 0]
        self.log_std = np.clip(out[..., 1], self.log_std_min, self.log_std_max)
        # where the clip is active, log_std no longer depends on the weights, so its gradient is 0 there
        self.log_std_free = (out[..., 1] > self.log_std_min) & (out[..., 1] < self.log_std_max)
        self.std = np.exp(self.log_std)
        self.a = self.mu + self.std * np.random.randn(*np.shape(self.mu))
        # self.h1, self.a1, ... are overwritten at every forward pass, so we keep them for backward()
        self.cache.append((obs, self.h1, self.a1, self.mu, self.std, self.a, self.log_std_free))
        return self.a

    def mean_action(self, obs):
        """The action without exploration noise, for evaluation. Nothing is cached."""
        return self.forward(obs)[..., 0]

    def save(self, path):
        np.savez(path, W1=self.W1, b1=self.b1, W2=self.W2, b2=self.b2)

    def load(self, path):
        w = np.load(path)
        self.W1, self.b1, self.W2, self.b2 = (w[k].copy() for k in ('W1', 'b1', 'W2', 'b2'))

    def backward(self, t, G):
        """Gradients of loss = -G * log_prob(action_t | obs_t), using the activations saved at step t.
        The minus sign is there because update() does gradient descent.
        With B simulations, G has one value per simulation and the gradients are SUMMED over them."""
        obs, h1, a1, mu, std, a, log_std_free = self.cache[t]
        z = (a - mu) / std

        # dloss/dout, with out = [mu, log_std]; shape (2,) or (B, 2)
        d_out = -np.asarray(G)[..., None] * np.stack([z / std, (z**2 - 1) * log_std_free], axis=-1)

        # rows(v): (n,) -> (1, n) and (B, n) -> (B, n), so u^T @ v is the outer product summed over the batch
        rows = lambda v: v.reshape(-1, v.shape[-1])

        # output layer: out = a1 @ W2 + b2
        self.grad_W2 = rows(a1).T @ rows(d_out)
        self.grad_b2 = rows(d_out).sum(0)

        # hidden layer: a1 = relu(h1), h1 = obs @ W1 + b1
        d_h1 = (d_out @ self.W2.T) * (h1 > 0)
        self.grad_W1 = rows(obs).T @ rows(d_h1)
        self.grad_b1 = rows(d_h1).sum(0)

    def update(self, grad_W1, grad_W2, grad_b1, grad_b2):
        self.W1 -= self.lr * grad_W1
        self.W2 -= self.lr * grad_W2
        self.b1 -= self.lr * grad_b1
        self.b2 -= self.lr * grad_b2
        self.cache.clear()      # saved activations belong to the old weights


def discounted_returns(rewards, gamma):
    """g[t] = rewards[t] + gamma * g[t+1], in O(T). rewards: shape (T,) or (T, B), time first."""
    g = np.zeros_like(rewards, dtype=float)
    G = np.zeros_like(rewards[0], dtype=float)
    for t in reversed(range(len(rewards))):
        G = rewards[t] + gamma * G
        g[t] = G
    return g


def evaluate(policy, x0, theta0, len_episode, agent_dt):
    """Mean return of the noise-free policy (mean action) from fixed starting positions."""
    env = Env(x=x0, theta=theta0, n_envs=len(x0))
    state = env.state
    total = np.zeros(len(x0))
    for _ in range(round(len_episode/agent_dt)):
        torque = np.clip(policy.mean_action(env.obs(state)), -env.N_max, env.N_max)
        for _ in range(round(agent_dt/env.delta_t)):
            state = env.integrator(state, torque)
            total += env.reward(state, torque) * env.delta_t
    return total.mean()


if __name__ == '__main__':

    len_episode = 20 #seconds
    agent_dt = 0.01
    gamma = 0.99995
    n_starts = 8            # different starting positions per update
    sims_per_start = 4      # simulations from each start (they differ only by the exploration noise)
    n_envs = n_starts * sims_per_start   # 32; up to ~128 costs about the same time per update
    x_range = 0.2           # starting cart position drawn from [-x_range, x_range] m
    theta_range = 0.3       # starting pendulum angle drawn from [-theta_range, theta_range] rad
    eval_every = 10         # updates between evaluations / checkpoints
    policy = Policy()

    # fixed starts for evaluation, so scores are comparable across updates
    eval_x0     = np.array([-0.2, -0.1, 0.1, 0.2, 0.15, -0.15])
    eval_theta0 = np.array([ 0.0,  0.0, 0.0, 0.0, 0.2,  -0.2 ])
    best_score = -np.inf

    for update in range(1000):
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
            score = evaluate(policy, eval_x0, eval_theta0, len_episode, agent_dt)
            line += f"  |  eval (no noise) {score:+.4f}"
            policy.save('policy_last.npz')
            if score > best_score:
                best_score = score
                policy.save('policy_best.npz')
                line += "  saved best"
        print(line, flush=True)

    policy.save('policy_last.npz')



