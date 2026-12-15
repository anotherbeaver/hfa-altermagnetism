import numpy as np
from joblib import Parallel, delayed
import matplotlib.pyplot as plt

def H_s(k, a1, a2, s, t, a, tminus, tplus, U, S):
    """
    Diagonal block from HFA Hamiltonian.

    Args:
        k (2x1 vector): momentum vector
        a1 (2x1 vector): first lattice vector
        a2 (2x1 vector): second lattice vector
        s (int): spin of this block
        t (float): nn hopping integral
        a (float): lattice constant
        tminus (float): hopping integral in the a1 direction
        tplus (float): hopping integral in the a2 direction
        U (float): on-site Hubbard interaction
        S (float): altermagnetic order parameter

    Returns: 
        2x2 numpy array: diagonal block of the Hamiltonian for spin s
    """
    hAAs = -2 * tminus * np.cos(np.dot(k, a1)) - 2 * tplus * np.cos(np.dot(k, a2)) - s * U * S
    hBBs = -2 * tplus * np.cos(np.dot(k, a1)) - 2 * tminus * np.cos(np.dot(k, a2)) + s * U * S
    hABs = -2 * t * (np.cos(k[0] * a) + np.cos(k[1] * a))
    hBAs = np.conjugate(hABs) # complex conj. but it's real so it'll just output the same thing

    return np.array([[hAAs, hABs], [hBAs, hBBs]])

def diagonalize_H(k_list, N, a1, a2, t, a, tminus, tplus, U, S_in):
    """
    In the same order as the k_list momenta, we diagonalize each H(k) and store the energies and eigenfunctions.
    Faster than diagonalizing in all of the self-consistency equations and lets us calculate the Fermi energy easier too.

    Quadruples the k_list grid as we have four eigenvalues per momentum

    NOTE: swapping the component order of the down eigenvectors makes it possible to do equation (7) without tracking which is which.
    The issue with this is obviously the eigenvectors are not actually eigenvectors.

    Args:
        k_list (2xN list of float): grid of momenta
        N: number of sites
        a1 (2x1 vector): first lattice vector
        a2 (2x1 vector): second lattice vector
        s_list (int list): spins of each block
        t (float): nn hopping integral
        a (float): lattice constant
        tminus (float): hopping integral in the a1 direction
        tplus (float): hopping integral in the a2 direction
        U (float): on-site Hubbard interaction
        S_in (float): input altermagnetic order parameter

    Returns:
        list of floats: sorted list of eigenvalues (energies) for each k (same order as k_list, ordered as up, down with 2 eigenvalues per k)
        list of 2x2 numpy arrays: sorted list of eigenvectors (sorted by energy) for each k (ordered as up, down with 2 eigenvectors per k)
        2x(4N) list of float: grid of sorted momenta according to energies
    """
    energies = []
    eigenvectors = []
    sigmas = []
    new_k_list = []

    for k in k_list:
        H_up = H_s(k, a1, a2, 1, t, a, tminus, tplus, U, S_in)
        epsilons, psis = np.linalg.eigh(H_up)
        energies.extend(epsilons)
        eigenvectors.extend(psis.T)
        new_k_list.extend([k, k])  # Add the same k twice for the two eigenvalues
        sigmas.extend([1, 1])  # Add the same sigma twice for the two eigenvalues


        H_down = H_s(k, a1, a2, -1, t, a, tminus, tplus, U, S_in)
        epsilons, psis = np.linalg.eigh(H_down)
        energies.extend(epsilons)
        eigenvectors.extend(psis.T)
        new_k_list.extend([k, k])  # Add the same k twice for the two eigenvalues
        sigmas.extend([-1, -1])  # Add the same sigma twice for the two eigenvalues

    sorted_indices = np.argsort(energies)
    sorted_energies = [energies[i] for i in sorted_indices]
    sorted_eigenvectors = [eigenvectors[i] for i in sorted_indices]
    sorted_k_list = [new_k_list[i] for i in sorted_indices]
    sorted_sigmas = [sigmas[i] for i in sorted_indices]

    return sorted_energies, sorted_eigenvectors, sorted_k_list, sorted_sigmas

def fermi_dist(epsilon, E_F):
    """
    Fermi-Dirac distribution, returns average number at state with epsilon, with E_F as the Fermi energy.
    Seeing as we're doing a low temperature calculation, we may as well just use the Heaviside function

    ARgs:
        epsilon (float): energy of state
        E_F (float): Fermi energy

    Returns:
       float: average number at state
    """
    return 1.0 if epsilon < E_F else 0.0

def fermi_energy(sorted_energies, n, N):
    """
    Using n = (# of eigenvalues < E_F) / N, we can get a Fermi energy from the sorted energies

    Args:
        sorted_energies (list of floats): 
        n (float): electron density
        N (int): number of sites/number of unique momenta (note that we have 4 energies per momentum)
    
    Returns:
        float: Fermi energy
    """

    num_energies = int(np.floor(n * 2 * N))
    if num_energies < (4 * N - 1):
        return (sorted_energies[num_energies - 1] + sorted_energies[num_energies]) / 2
    return sorted_energies[-1]

    

def t_plusminus(tp, delta):
    """
    Calculate tplus and tminus based on tp and delta

    Args:
        tp (float): hopping integral
        delta (float): parameter for hopping

    Returns:
        tuple: (tplus, tminus)
    """
    tplus = tp * (1 + delta)
    tminus = tp * (1 - delta)
    return tplus, tminus

def self_consistency_S(sorted_energies, sorted_eigenvectors, sorted_sigmas, N, E_F):
    """
    Using equation (7), we go through every element in the k_list to get the altermagnetic order parameter S

    Args:
        k_list (2xN list of float): grid of momenta
        N: number of sites
        a1 (2x1 vector): first lattice vector
        a2 (2x1 vector): second lattice vector
        s_list (int list): spins of each block
        t (float): nn hopping integral
        a (float): lattice constant
        tminus (float): hopping integral in the a1 direction
        tplus (float): hopping integral in the a2 direction
        U (float): on-site Hubbard interaction
        S_in (float): input altermagnetic order parameter
        E_F (float): Fermi energy

    Returns:
        float: output altermagnetic order parameter S
    """

    S_out = 0
    for epsilon, psi, sigma in zip(sorted_energies, sorted_eigenvectors, sorted_sigmas):
        S_out += sigma * (np.abs(psi[0]) ** 2 - np.abs(psi[1]) ** 2) * fermi_dist(epsilon, E_F) # each term in sum (upper left block)           
    
    return S_out / (4 * N)

def self_consistency_E_F(sorted_energies, N, E_F):
    """
    Using equation (8), we go through every element in the k_list to get the average number of electrons n

    Args:
        sorted_energies (list of floats): sorted list of eigenvalues (energies) for each k (same order as k_list, ordered as up, down with 2 eigenvalues per k)
        N (int): number of sites
        E_F (float): Fermi energy

    Returns:
        float: average number of electrons n
    """

    n = 0
    
    for energy in sorted_energies:
        n += fermi_dist(energy, E_F) # each term in sum (lower right block)        
        
    return n / (2 * N)



def solve_S(U, S_in, tol=1e-6, max_iter=1000):
    """
    Solve for the altermagnetic order parameter S using self-consistency
    equations with mixing.

    Args:
        U (float): on-site Hubbard interaction
        S_in (float): initial guess for the altermagnetic order parameter
        tol (float): tolerance for convergence
        max_iter (int): maximum number of iterations

    Returns:
        (U, S_out, E_F, converged)
    """

    for iteration in range(max_iter):
        sorted_energies, sorted_eigenvectors, sorted_k_list, sorted_sigmas = diagonalize_H(
            k_list, N, a1, a2, t, a, tminus, tplus, U, S_in
        )
        E_F = fermi_energy(sorted_energies, n, N)
        S_new = self_consistency_S(sorted_energies, sorted_eigenvectors, sorted_sigmas, N, E_F)

        if np.abs(S_new - S_in) < tol:
            # print(f"U={U:.3f}: S={S_new:.6f}, E_F={E_F:.6f} ({iteration + 1} iterations)")
            return U, S_new, E_F, True, iteration + 1

        S_next = 0.6 * S_new + 0.4 * S_in
        S_in = S_next

    # print(f"U={U:.3f}: not converged after {max_iter} iterations")
    return U, S_in, E_F, False, max_iter


if __name__ == "__main__":
    a = 1
    a1 = np.array([a, a])
    a2 = np.array([a, -a])
    tp = 0.3
    t = 1.0
    delta = 0.2
    tplus, tminus = t_plusminus(tp, delta)
    U = 3.5
    S_in = 0.1
    N_s = 105
    N = N_s*N_s
    n = 1.0 # half-filling

    # construct a unit square
    unit_x, unit_y = np.meshgrid(np.linspace(-1/2, 1/2, N_s+1)[:-1], np.linspace(-1/2, 1/2, N_s+1)[:-1]) # we do NOT want to repeat the endpoints
    k_list_x = np.pi / a * (unit_x + unit_y)
    k_list_y = np.pi / a * (unit_x - unit_y)
    k_list = list(zip(k_list_x.flatten(), k_list_y.flatten()))

    # creating phase diagram for S vs U/t
    U_list = np.linspace(0, 4, 25)
    S_list = []
    E_F_list = []
    converged_list = []
    iter_list = []
    n_jobs = 18  # Use some, don't throttle

    results = Parallel(n_jobs=n_jobs, verbose=10)(delayed(solve_S)(U, delta) for U in U_list)
        
    results_sorted = sorted(results, key=lambda t: t[0])

    # unpack
    U_list, S_list, E_F_list, converged_list, iter_list = zip(*results_sorted)

    # convert to numpy arrays, faster for plotting/processing
    S_list = np.array(S_list)
    U_list = np.array(U_list)

    fig, ax = plt.subplots(figsize=(10, 7))

    ax.plot(U_list, S_list, color="black", linewidth=2)

    ax.set_title(r"Altermagnetic order parameter $S$ vs. Hubbard interaction $U/t$", fontsize=18)
    ax.set_xlabel(r"Hubbard interaction $U/t$", fontsize=16)
    ax.set_ylabel(r"Altermagnetic order parameter $S$", fontsize=16)

    ax.tick_params(axis="both", labelsize=14)
    ax.minorticks_on()

    plt.tight_layout()
    plt.show()

    # Calculating band structure for U/t = 3.5, delta = 0.9, t'/t = 0.3
    a = 1
    a1 = np.array([a, a])
    a2 = np.array([a, -a])
    tp = 0.3
    t = 1.0
    delta = 0.9
    tplus, tminus = t_plusminus(tp, delta)
    U = 3.5
    n = 1.0 # half-filling
    S = 0.209206851825425
    E_F = 0.4423188487135712

    # construct path in momentum space to calculate band structure
    k_path_x = np.concatenate((np.linspace(0, -np.pi/2, 50, endpoint=False),
                            np.linspace(-np.pi/2, 0, 50, endpoint=False),
                            np.linspace(0, np.pi/2, 50, endpoint=False), 
                            np.linspace(np.pi/2, 0, 50, endpoint=False)))
    k_path_y = np.concatenate((np.linspace(np.pi, np.pi/2, 50, endpoint=False), 
                            np.linspace(np.pi/2, 0, 50, endpoint=False), 
                            np.linspace(0, np.pi/2, 50, endpoint=False), 
                            np.linspace(np.pi/2, np.pi, 50, endpoint=False)))

    k_path = np.vstack((k_path_x, k_path_y)).T

    down_eigenvalues_lower = []
    up_eigenvalues_lower = []
    down_eigenvalues_upper = []
    up_eigenvalues_upper = []

    for k in k_path:
        H_up = H_s(k, a1, a2, 1, t, a, tminus, tplus, U, S)
        epsilons_up, _ = np.linalg.eigh(H_up)
        if epsilons_up[0] < epsilons_up[1]:
            up_eigenvalues_lower.append(epsilons_up[0])
            up_eigenvalues_upper.append(epsilons_up[1])
        else:
            up_eigenvalues_lower.append(epsilons_up[1])
            up_eigenvalues_upper.append(epsilons_up[0])

        H_down = H_s(k, a1, a2, -1, t, a, tminus, tplus, U, S)
        epsilons_down, _ = np.linalg.eigh(H_down)
        if epsilons_down[0] < epsilons_down[1]:
            down_eigenvalues_lower.append(epsilons_down[0])
            down_eigenvalues_upper.append(epsilons_down[1])
        else:
            down_eigenvalues_lower.append(epsilons_down[1])
            down_eigenvalues_upper.append(epsilons_down[0])

    fig = plt.figure(figsize=(10, 6))
    plt.plot(range(len(k_path)), up_eigenvalues_lower, label='Up Lower Band', color='blue')
    plt.plot(range(len(k_path)), up_eigenvalues_upper, label='Up Upper Band', color='blue')
    plt.plot(range(len(k_path)), down_eigenvalues_lower, label='Down Lower Band', color='red')
    plt.plot(range(len(k_path)), down_eigenvalues_upper, label='Down Upper Band', color='red')
    plt.title(r"Band structure for $U/t = 3.5$, $\delta = 0.9$, t'/t = 0.3")
    plt.xlabel("k-path index")
    plt.ylabel(r"Energy E/t")
    plt.axhline(y=E_F, linestyle='--', label='Fermi Energy')
    plt.legend()
    plt.grid(True)
    plt.show() 

