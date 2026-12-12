
"""
Competitive Lotka-Volterra model for SA (S) and PA (P):
    dS/dt = r_s S (1 - (S + alpha_sp P) / K_s)
    dP/dt = r_p P (1 - (P + alpha_ps S) / K_p)
Equations, the four fixed points, and Jacobian stability. Imported by the other scripts.
"""

import numpy as np
from sympy import (
    symbols, Matrix, simplify, matrix2numpy
)

# ==========================================
# 1. COMPETITIVE LOTKA-VOLTERRA MODEL
# ==========================================

def competition_model(t, y, r_s, r_p, K_s, K_p,
                      alpha_sp, alpha_ps):
    """
    Right-hand side of the LV competition ODEs, in the form solve_ivp expects.

    t is unused (the system is autonomous); it is kept because solve_ivp passes it.
    y = [S, P]. Returns [dS/dt, dP/dt].
    Each species grows logistically towards its own K; the other species uses up part of that
    capacity in proportion to its abundance, scaled by the competition coefficient alpha.
    """

    S, P = y

    # Staphylococcus growth
    dS_dt = r_s * S * (
        1 - (S + alpha_sp * P) / K_s
    )

    # Pseudomonas growth
    dP_dt = r_p * P * (
        1 - (P + alpha_ps * S) / K_p
    )

    return [dS_dt, dP_dt]


# ==========================================
# 2. CALCULATE EQUILIBRIA
# ==========================================

def calculate_equilibria(K_s, K_p, alpha_sp, alpha_ps):
    """
    The four fixed points of the model (where dS/dt = dP/dt = 0), as a dict of (S, P) pairs.

    Setting each equation to zero gives S = 0 or S + alpha_sp P = K_s, and P = 0 or
    P + alpha_ps S = K_p. Combining these gives extinction, SA only, PA only, and the coexistence
    point. The coexistence point solves the two linear equations together; it is
    biologically meaningful only when both coordinates are >= 0 (callers check this).
    It is None when 1 - alpha_sp*alpha_ps = 0 (the two lines are parallel).
    The growth rates r do not affect where the fixed points are, only how fast they are reached.
    """

    equilibria = {}

    # Equilibrium 1: Extinction
    equilibria["Extinction"] = (0, 0)

    # Equilibrium 2: SA-only
    equilibria["SA-only"] = (K_s, 0)

    # Equilibrium 3: PA-only
    equilibria["PA-only"] = (0, K_p)

    # Equilibrium 4: Coexistence
    denominator = 1 - alpha_sp * alpha_ps

    if np.isclose(denominator, 0):

        equilibria["Coexistence"] = None

    else:

        S_star = (
            K_s - alpha_sp * K_p
        ) / denominator

        P_star = (
            K_p - alpha_ps * K_s
        ) / denominator
        equilibria["Coexistence"] = (S_star, P_star)

    return equilibria


# ==========================================
# 3. CALCULATE EQUILIBRIUM STABILITY
# ==========================================

def calculate_stability(S, P, r_s, r_p, K_s, K_p,
                        alpha_sp, alpha_ps):
    """
    Linear stability of the fixed point (S, P).

    Builds the Jacobian matrix J (partial derivatives of [dS/dt, dP/dt] with respect to [S, P])
    at that point and returns (eigenvalues, label). A small disturbance changes like
    exp(lambda t), so:
        both real parts < 0  -> "Stable"   (disturbances die out)
        both real parts > 0  -> "Unstable" (disturbances grow)
        one of each sign     -> "Saddle"   (attracting in one direction, repelling in the other)
        otherwise            -> a zero real part, where the linear test cannot decide
    The 1e-10 tolerance keeps round-off near zero from deciding the label.
    """

    # Row 1: d(dS/dt)/dS, d(dS/dt)/dP.  Row 2: d(dP/dt)/dS, d(dP/dt)/dP.
    J = np.array([
        [
            r_s * (1 - (2*S + alpha_sp*P)/K_s),
            -r_s * alpha_sp * S / K_s
        ],
        [
            -r_p * alpha_ps * P / K_p,
            r_p * (1 - (2*P + alpha_ps*S)/K_p)
        ]
    ])

    eigenvalues = np.linalg.eigvals(J)

    real_parts = np.real(eigenvalues)

    if np.all(real_parts < -1e-10):
        stability = "Stable"

    elif np.all(real_parts > 1e-10):
        stability = "Unstable"

    elif (
        np.any(real_parts > 1e-10)
        and np.any(real_parts < -1e-10)
    ):
        stability = "Saddle"

    else:
        stability = "Inconclusive / Non-hyperbolic"

    return eigenvalues, stability

# ==========================================
# 4. SYMBOLIC FIXED-POINT ANALYSIS
# ==========================================

def symbolic_fixed_point_analysis(params):
    """
    Compute eigenvalues, trace, determinant, and
    stability classification for all four fixed points
    using the symbolic Jacobian.

    params: dict with keys r_s, r_p, K_s, K_p,
            alpha_sp, alpha_ps (all numeric)
    """

    r_s, r_p, K_s, K_p, alpha_sp, alpha_ps = symbols(
        'r_s r_p K_s K_p alpha_sp alpha_ps', positive=True
    )

    S, P = symbols('S P')

    sym_params = {
        r_s:      params["r_s"],
        r_p:      params["r_p"],
        K_s:      params["K_s"],
        K_p:      params["K_p"],
        alpha_sp: params["alpha_sp"],
        alpha_ps: params["alpha_ps"],
    }

    # Symbolic Jacobian
    J11 = r_s - (r_s / K_s) * (2*S + alpha_sp*P)
    J12 = -r_s * alpha_sp * S / K_s
    J21 = -r_p * alpha_ps * P / K_p
    J22 = r_p - (r_p / K_p) * (2*P + alpha_ps*S)

    J = Matrix([[J11, J12], [J21, J22]])

    # Coexistence fixed point (symbolic)
    S_star = (K_s - alpha_sp*K_p) / (1 - alpha_sp*alpha_ps)
    P_star = (K_p - alpha_ps*K_s) / (1 - alpha_sp*alpha_ps)

    fixed_points = {
        "(0, 0)":   {S: 0,      P: 0},
        "(K_s, 0)": {S: K_s,    P: 0},
        "(0, K_p)": {S: 0,      P: K_p},
        "(S*, P*)": {S: S_star,  P: P_star},
    }

    print("\nSYMBOLIC FIXED-POINT ANALYSIS")

    for name, point in fixed_points.items():

        print(f"\n--- Fixed point {name} ---")

        # Substitute fixed point then numerical params
        J_eval = J.subs(point).subs(sym_params)
        J_num = matrix2numpy(J_eval, dtype=float)

        eigenvalues = np.linalg.eigvals(J_num)
        print("Eigenvalues:", eigenvalues)

        det = eigenvalues[0] * eigenvalues[1]
        print("Determinant:", det)

        tr = eigenvalues[0] + eigenvalues[1]
        print("Trace:      ", tr)

        discriminant = tr**2 - 4*det
        print("Discriminant:", discriminant)

        if det < 0:
            stability = "Saddle"
        elif det > 0:
            if discriminant < 0:
                stability = (
                    "Stable Spiral" if tr < 0
                    else "Unstable Spiral"
                )
            elif discriminant > 0:
                stability = (
                    "Stable Node" if tr < 0
                    else "Unstable Node"
                )
            elif discriminant == 0:
                stability = "Degenerate Node"
            elif tr == 0:
                stability = "Center"
            else:
                stability = "Non-isolated fixed points"
        else:
            stability = "Inconclusive"

        print("Stability:  ", stability)

    print("\nSYMBOLIC JACOBIAN ANALYSIS (simplified)")

    for name, point in fixed_points.items():

        print(f"\nFixed point: {name}")

        J_sym = simplify(J.subs(point))
        print("Jacobian:")
        print(J_sym)

        eigenvalues_sym = J_sym.eigenvals()
        for eigenvalue, multiplicity in eigenvalues_sym.items():
            print(
                f"Eigenvalue: {eigenvalue}  "
                f"Multiplicity: {multiplicity}"
            )

        trace = simplify(J_sym.trace())
        determinant = simplify(J_sym.det())
        print("Trace:      ", trace)
        print("Determinant:", determinant)