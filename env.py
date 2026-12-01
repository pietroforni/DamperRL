import math


class Env():
    def __init__(self, theta=0, x=0, F_t= lambda t : 2*math.sin(t), M=10, m=1, K=10, e=1, g=9.81, delta_t=0.1):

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
            'theta'     : self.theta, # possibile errore perche' non connesso a theta sopra se cambio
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

        self.obs = {
                'sin_theta': math.sin(self.theta),
                'cos_theta': math.cos(self.theta),
                'd_theta'  : self.d_theta, 
                'x'      : self.x,
                'd_x'    : self.d_x}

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


def f_t(t):
    return 0

if __name__ == '__main__':
    import matplotlib.pyplot as plt

    fig, (energy_ax, error_ax) = plt.subplots(2, 1, sharex=True)
    duration = 10
    for dt in (0.01, 0.001, 0.0001):
        env = Env(x=1, F_t=f_t, delta_t=dt)
        initial_energy = Env.energy(env.state)
        times = [0]
        energies = [initial_energy]
        errors = [0]
        for i in range(round(duration / dt)):
            Env.integrator(env.state, 0)
            energy = Env.energy(env.state)
            times.append((i + 1) * dt)
            energies.append(energy)
            errors.append(abs(energy - initial_energy) / abs(initial_energy))

        print(f'dt = {dt:g}: maximum relative energy error = {max(errors):.6g}')
        energy_ax.plot(times, energies, label=f'dt = {dt:g}')
        error_ax.plot(times, errors, label=f'dt = {dt:g}')

    energy_ax.set_ylabel('Total energy')
    energy_ax.legend()
    error_ax.set_xlabel('Time')
    error_ax.set_ylabel('Relative energy error')
    error_ax.legend()
    fig.tight_layout()
    plt.show()




    


