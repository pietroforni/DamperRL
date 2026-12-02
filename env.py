import math


class Env():
    def __init__(self, theta=0, x=0, F_t= lambda t : 0, M=10, m=1, K=10, e=1, g=9.81, delta_t=0.0001):

        self.theta    = theta   #angle pendulum
        self.d_theta  = 0
        self.dd_theta = 0

        self.x   =      x       #pos cart
        self.d_x =      0
        self.dd_x=      0

        self.F_t =      F_t     #disturbance force (function)
        self.M   =      M       #mass cart
        self.m   =      m       #mass pendulum
        self.K   =      K       #spring stiffness 
        self.e   =      e       #lenght arm pendulum
        self.g   =      g       #gravity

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
            'delta_t'   : self.delta_t,
            'time'      : self.time,}

    @staticmethod
    def obs(state):
        return {'sin_theta': math.sin(state['theta']),
                'cos_theta': math.cos(state['theta']),
                'd_theta'  : state['d_theta'], 
                'x'      : state['x'],
                'd_x'    : state['d_x']}

    @staticmethod
    def energy(state):
        kinetic = (0.5 * (state['M'] + state['m']) * state['d_x']**2
                   + 0.5 * state['m'] * state['e']**2 * state['d_theta']**2
                   + state['m'] * state['e'] * math.cos(state['theta'])
                   * state['d_x'] * state['d_theta'])
        elastic = 0.5 * state['K'] * state['x']**2
        gravitational = state['m'] * state['g'] * state['e'] * (1 - math.cos(state['theta']))
        return kinetic + elastic + gravitational

    @staticmethod
    def dynamics(state, action):
        me              = state['m'] * state['e']
        F_t             = state['F_t'](state['time'])
        N_t             = state['delta_t'] * action 
        
        D               = (state['M'] + state['m']) * (state['m'] * state['e']**2) - (me * math.cos(state['theta']))**2
        b_1             = F_t - state['K'] * state['x'] + me * state['d_theta']**2 * math.sin(state['theta'])
        b_2             = N_t - me * state['g'] * math.sin(state['theta'])

        state['dd_x']      = (state['m'] * state['e']**2 * b_1 - me * math.cos(state['theta']) * b_2)/D
        state['dd_theta']  = ((state['M'] + state['m'])*b_2 - me * math.cos(state['theta']) * b_1)/D
        
        return state 


    @staticmethod
    def integrator(state, action):
    
        state = Env.dynamics(state,action)
        
        state['theta']     += state['d_theta']  * state['delta_t'] + 0.5 * state['dd_theta'] * state['delta_t']**2
        state['d_theta']   += state['dd_theta'] * state['delta_t']
        
        state['x']         += state['d_x']  * state['delta_t'] + 0.5 * state['dd_x'] * state['delta_t']**2
        state['d_x']       += state['dd_x'] * state['delta_t']

        state['time']      += state['delta_t']

        return state


    @staticmethod
    def reward(state):
        return - state['d_x']**2 - state['time']





class Policy():
    def __init__(self, input_size = 5, output_size = 1, h_size=32, n_hidd_layers= 2):
        self.input_size = input_size,
        self.output_size = output_size,
        self.h_size = h_size,
        self.n_hidd_layers = n_hidd_layers

        # W1 [input_size,h_size]
        #n_hidd_layers x W2 [h_size,h_size]
        #W3 [h_size, output_size]

    def forward(obs):
        return 0

    def backward(loss):
        return None


def reinforce(trajectory):
    loss = None
    return  loss   
        

if __name__ == '__main__':

    env = Env(x= 0.1)
    state = env.state
    len_episode = 20 #seconds

    policy = Policy()

    #episode traj
    observations = []
    actions = []
    rewards = []

    for step in range(20/env.delta_t):
        obs = env.obs(state)
        action = policy.forward(obs)

        state = env.integrator(state)
        rew = env.reward(state)

        observations.append(obs)
        actions.append(action)
        rewards.append(rew)







    


