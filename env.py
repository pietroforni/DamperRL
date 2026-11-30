import math


class Env():
    def __init__(self, theta, x, F_t, M, m, K, e=1, g=9.81):

        self.theta    = theta   #angle pendulum
        self.d_theta  = 0
        self.dd_theta = 0

        self.x   =      x         #pos cart
        self.d_x =      0
        self.dd_x=      0

        self.F_t =      F_t     #disturbance force (function)
        self.M   =      M       #mass cart
        self.m   =      m       #mass pendulum
        self.K   =      K       #spring stiffness 
        self.e   =      e       #lenght arm pendulum
        self.g   =      g       #gavity

        self.time=      0

        self.state = { # essendo dizionario dopo devo accedere con [..] e non con state.m ...
            'theta'     : self.theta, # possibile errore perche' non connesso a theta sopra se cambio
            'd_theta'   : self.d_theta,
            'dd_theta'  : self.dd_theta,
            'x'       : self.x,
            'd_x'       : self.d_x,
            'dd_x'      : self.dd_x,
            'F_t'       : self.F_t,
            'M'         : self.M,
            'm'         : self.m,
            'K'         : self.K,
            'e'         : self.e,
            'g'         : self.g,
            'time'       :self.time,}

        self.obs = {
                'sin_theta': math.sin(self.theta),
                'cos_theta': math.cos(self.theta),
                'd_theta'  : self.d_theta, 
                'x'      : self.x,
                'd_x'    : self.d_x}

    @staticmethod
    def integrator(state, action): # potremmo separare dinamica(calcolo di theta punto ...) da integrator
        # questo che stiamo usando epr integrare e' metodo eulero implicito che ha dt=1 ma penso sia troppo grande
        # come dt per questo sistema, io userei runge kutta (lo uso per la mia tesi) e inserire un dt
        
        me              = state.m * state.e
        D               = (state.M + state.m)(state.m * state.e**2) - (me * math.cos(state.theta))**2
        state.dd_x      = ( (state.m * state.e**2)(me * state.d_theta**2 * math.sin(state.theta) - state.K * state.x - state) - me * math.cos(state.theta) * action )/D
        state.dd_theta  = ( (state.M + state.m) * action - me * math.cos(state.theta)(me * state.d_theta**2 * math.sin(state.theta) - state.K * state.x) )/D

        state.d_theta   += state.dd_theta
        state.theta     += state.d_theta

        state.d_x       += state.dd_x
        state.x         += state.d_x

        state.time      += 1

        return state

    # dobbiamo fare dei test prima perche' in assenza di disturbo (la forzantre F), coppia (la N) e attrito (assumiamo no attrito), il sistema è conservativo quindi al derivata della energia deve essere nulla, se no abbiamo sbagliato a implementare sistema 
       


