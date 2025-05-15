#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
from scipy.integrate import odeint, ode
from DE_library import ODE_library

__all__ = [
    "solve_ODE",
    "simulate_phase_portrait",
    "simulate_trajectories",
    "add_noise",
    "sample_2d",
]

def solve_ODE(f, jac, time_points, initial_conditions, solver='standard'):
    """
    Solve an ODE using the specified solver.

    Parameters:
        f (callable): ODE function.
        jac (callable): Jacobian of the ODE function.
        time_points (array): Time steps for the solution.
        initial_conditions (array): Initial condition of the ODE.
        solver (str): Solver type ('standard' or 'zvode').

    Returns:
        tuple: Solution and its derivatives.
    """
        
    if solver == "standard":
        solution = odeint(f, initial_conditions, time_points, Dfun=jac, tfirst=True)
        derivatives = [f(t, x) for t, x in zip(time_points, solution)]
        
    elif solver == "zvode":
        integrator = ode(f, jac).set_integrator("zvode", method="bdf")
        # r.set_integrator('dopri5')
        integrator.set_initial_value(initial_conditions, time_points[0])
          
        #Run ODE integrator
        solution, derivatives = [initial_conditions], [f(0.0, initial_conditions)]
        
        for t in time_points[1:]:
            integrator.integrate(t)
            solution.append(np.real(integrator.y))
            derivatives.append(f(t, np.real(integrator.y)))
    else:
        raise ValueError("Unsupported solver type. Choose 'standard' or 'zvode'.")
        
    return np.vstack(solution), np.vstack(derivatives)


def simulate_phase_portrait(model, X0_range, grid_size=100, sampling_method='uniform', parameters=None, seed=0, **noise_pars):
    """
    Compute the phase portrait of an ODE system.

    Parameters:
        model (str): Name of the ODE model in ODE_library.
        X0_range (list): 2D range of initial conditions [[x_min, y_min], [x_max, y_max]].
        grid_size (int): Number of grid points.
        sampling_method (str): Sampling method ('uniform' or 'random').
        parameters (dict, optional): Parameters for the ODE model.
        seed (int, optional): Random seed for reproducibility.

    Returns:
        tuple: Grids and vector fields (X, Y, U, V).
    """
    
    assert len(X0_range)==2, 'Works only in 2D.'

    f, _ = ODE_library.load_ODE(model, parameters=parameters)
    X, Y = sample_2d(grid_size, X0_range, sampling_method, seed=seed)
    U, V = np.vectorize(lambda x, y: f(0, [x, y]))(X, Y)
    
    return X, Y, U, V


def simulate_trajectories(model, initial_conditions, time_points, parameters=None, **noise_pars):
    """
    Compute trajectories from the given initial conditions.

    Parameters:
        model (str): Name of the ODE model in ODE_library.
        initial_conditions (list(array)):  List of initial conditions.
        time_points (array): Time steps for evaluation.
        parameters (dict, optional): Parameters for the ODE model.
        noise_params (dict, optional): Noise parameters.

    Returns
    -------
    X_list : list(list)
        Solution for all trajectories.
    Xprime_list : list
        Time derivative of solution for all trajectories.

    """

    #For continuous ODEs
    if not model.endswith('brian2'):

        assert isinstance(initial_conditions, list), 'Initial conditions should be a list of arrays.'

        f, jac = ODE_library.load_ODE(model, parameters=parameters)

        X_list, Xprime_list = [], []    
        for ic in initial_conditions:
            X, Xprime = solve_ODE(f, jac, time_points, ic, solver='standard')

            if noise_pars != {}:
                X = add_noise(X, **noise_pars)

            X_list.append(X)
            Xprime_list.append(Xprime)
        
        return X_list, Xprime_list
    


    else:
        #For spiking neuron models


        assert isinstance(initial_conditions, list), 'Initial conditions should be a list of arrays.'

        import brian2 as b2

        
        X_list, Xprime_list = [], []

        time_horizon = int(len(time_points)/10) #The standard delta t is 0.1ms, so we take the desired amount of tsteps and divide by 10 to get the time horizon

        #Load eqs and parameters instead of f and jac
        eqs, reset, threshold, params =  ODE_library.load_ODE_brian2(model, parameters=parameters)

        for ic in initial_conditions:
            G = b2.NeuronGroup(1, eqs, threshold=threshold, reset=reset, method='rk4')

            G.set_states(params)

            # Set initial state variables from ic (assuming ic = [v, u])
            G.v = np.array(ic[0])
            G.u = np.array(ic[1])


            # Setup monitoring
            spike_mon = b2.SpikeMonitor(G)
            state_mon = b2.StateMonitor(G, ['v', 'u'], record=True)

            # Run simulation
            b2.run(time_horizon*b2.ms)

            # Get the results
            X = np.array([state_mon.v[0], state_mon.u[0]])
            Xprime = np.array([np.gradient(state_mon.v[0], state_mon.t), np.gradient(state_mon.u[0], state_mon.t)])


            if noise_pars != {}:
                X = add_noise(X, **noise_pars)

            X_list.append(X)
            Xprime_list.append(Xprime)


        X_list = np.array(X_list).transpose(0,2,1)
        Xprime_list = np.array(Xprime_list).transpose(0,2,1)
        return X_list, Xprime_list


    

def add_noise(X, **noise_pars):
    """
    Add noise to trajectories

    Parameters
    ----------
    X : np array
        Trajectories.
    **noise_pars : additional keyword argument to specify noise parameters

    Returns
    -------
    X : len(t)xlen(X0) numpy array
        Trajectory.

    """
    
    if noise_pars['noise'] == 'Gaussian':
        mu = noise_pars['mu']
        sigma = noise_pars['sigma']
        X += np.random.normal(mu, sigma, size = X.shape)
    else:
        raise ValueError("Unsupported noise type.")
        
    return X


def sample_2d(num_points=100, interval=[[-1, -1], [1, 1]], method="uniform", seed=0):
    """
    Sample points in a 2D area.

    Parameters:
        num_points (int): Number of points to sample.
        interval (list): Range for sampling [[x_min, y_min], [x_max, y_max]].
        method (str): Sampling method ('uniform' or 'random').
        seed (int, optional): Random seed for reproducibility.

    Returns:
        tuple: 2D grids or sampled points.
    """
    if method == "uniform":
        x = np.linspace(interval[0][0], interval[1][0], int(np.sqrt(num_points)))
        y = np.linspace(interval[0][1], interval[1][1], int(np.sqrt(num_points)))
        return np.meshgrid(x, y)
    elif method == "random":
        np.random.seed(seed)
        points = np.random.uniform(low=interval[0], high=interval[1], size=(num_points, 2))
        return points[:, 0], points[:, 1]
    else:
        raise ValueError("Unsupported sampling method.")
