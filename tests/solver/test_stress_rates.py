"""Hencky model vs. hypoelastic stress rates on homogeneous deformations of a single element,
the test counterpart of docs/large_strain/stress_rates.ipynb.

All deformations are isochoric (J = 1), so Kirchhoff and Cauchy stress coincide.
"""

from __future__ import annotations

import dolfinx as df
import numpy as np
import pytest
from dolfinx.nls.petsc import NewtonSolver
from mpi4py import MPI

from fenics_constitutive.models import HenckyElasticity3D
from fenics_constitutive.models.rust_models import LinearElasticity3D
from fenics_constitutive.models.utils import mandel_to_tensor
from fenics_constitutive.solver import CorotationalIncrSmallStrainProblem, LargeStrainProblem

MU, KAPPA = 1.0, 2.0
PARAMETERS = {"mu": np.array([MU]), "kappa": np.array([KAPPA])}


def deformation_gradient(stretch: float, shear: float) -> np.ndarray:
    return np.array([[stretch, shear, 0.0], [0.0, 1.0 / stretch, 0.0], [0.0, 0.0, 1.0]])


def path(corners: list[tuple[float, float]], steps_per_leg: int) -> list[np.ndarray]:
    """Deformation gradients along straight legs between (stretch, shear) corners."""
    gradients = [deformation_gradient(*corners[0])]
    for (stretch_0, shear_0), (stretch_1, shear_1) in zip(corners[:-1], corners[1:]):
        for s in np.linspace(0.0, 1.0, steps_per_leg + 1)[1:]:
            gradients.append(
                deformation_gradient(
                    stretch_0 + s * (stretch_1 - stretch_0), shear_0 + s * (shear_1 - shear_0)
                )
            )
    return gradients


def run_fe(solver_type: str, gradients: list[np.ndarray]) -> np.ndarray:
    """Kirchhoff stresses of a single hexahedron with u = (F - I) X on the boundary."""
    mesh = df.mesh.create_unit_cube(MPI.COMM_SELF, 1, 1, 1, df.mesh.CellType.hexahedron)
    V = df.fem.functionspace(mesh, ("Lagrange", 1, (3,)))
    u = df.fem.Function(V)
    u_bc = df.fem.Function(V)
    # reference coordinates, the corotational solver moves the mesh
    X = V.tabulate_dof_coordinates().copy()
    mesh.topology.create_connectivity(2, 3)
    boundary = df.mesh.exterior_facet_indices(mesh.topology)
    bcs = [df.fem.dirichletbc(u_bc, df.fem.locate_dofs_topological(V, 2, boundary))]
    if solver_type == "corotational":
        problem = CorotationalIncrSmallStrainProblem(
            LinearElasticity3D(PARAMETERS), u, bcs, q_degree=1
        )
        stress = lambda: problem.stress_0.x.array[:6]
    else:
        problem = LargeStrainProblem(HenckyElasticity3D(PARAMETERS), u, bcs, q_degree=1)
        stress = lambda: problem.tau.x.array[:6]
    solver = NewtonSolver(MPI.COMM_SELF, problem)
    solver.atol = 1e-12
    solver.rtol = 1e-12
    stresses = [np.zeros((3, 3))]
    for F in gradients[1:]:
        u_bc.x.array[:] = (X @ (F - np.eye(3)).T).flatten()
        assert solver.solve(u)[1]
        problem.update()
        stresses.append(mandel_to_tensor(stress()))
    return np.array(stresses)


def hencky_simple_shear(gamma: np.ndarray) -> np.ndarray:
    """Closed-form Hencky stress in simple shear."""
    amplitude = 2.0 * MU * np.arcsinh(gamma / 2.0) / np.sqrt(gamma**2 + 4.0)
    tau = np.zeros((len(gamma), 3, 3))
    tau[:, 0, 0] = amplitude * gamma
    tau[:, 1, 1] = -amplitude * gamma
    tau[:, 0, 1] = tau[:, 1, 0] = 2.0 * amplitude
    return tau


def work(gradients: list[np.ndarray], stresses: np.ndarray) -> float:
    """Work of P = tau F^-T along the path (trapezoidal rule), per unit reference volume."""
    total = 0.0
    for n in range(len(gradients) - 1):
        P_n = stresses[n] @ np.linalg.inv(gradients[n]).T
        P_m = stresses[n + 1] @ np.linalg.inv(gradients[n + 1]).T
        total += 0.5 * np.sum((P_n + P_m) * (gradients[n + 1] - gradients[n]))
    return total


def test_simple_shear_hencky_fe():
    gamma = np.linspace(0.0, 8.0, 41)
    stresses = run_fe("large strain", path([(1.0, 0.0), (1.0, 8.0)], 40))
    assert np.allclose(stresses, hencky_simple_shear(gamma), rtol=0.0, atol=1e-12 * MU)


def test_simple_shear_corotational_follows_jaumann_rate():
    """The corotational solver integrates the Jaumann rate: tau_12 = mu sin(gamma),
    tau_11 = mu (1 - cos(gamma)), up to the error of the incremental rotation."""
    gamma = np.linspace(0.0, 2.0 * np.pi, 201)
    stresses = run_fe("corotational", path([(1.0, 0.0), (1.0, 2.0 * np.pi)], 200))
    assert np.allclose(stresses[:, 0, 1], MU * np.sin(gamma), rtol=0.0, atol=1e-3 * MU)
    assert np.allclose(stresses[:, 0, 0], MU * (1.0 - np.cos(gamma)), rtol=0.0, atol=1e-3 * MU)


def log_spin(F: np.ndarray, l: np.ndarray) -> np.ndarray:
    """Logarithmic spin (Xiao, Bruhns and Meyers, 1997)."""
    d, w = 0.5 * (l + l.T), 0.5 * (l - l.T)
    eigenvalues, Q = np.linalg.eigh(F @ F.T)
    projections = [np.outer(Q[:, i], Q[:, i]) for i in range(3)]
    omega = w.copy()
    for i in range(3):
        for j in range(3):
            ratio = eigenvalues[i] / eigenvalues[j]
            if i != j and abs(ratio - 1.0) > 1e-10:
                omega += ((1 + ratio) / (1 - ratio) + 2 / np.log(ratio)) * projections[i] @ d @ projections[j]
    return omega


@pytest.mark.parametrize(
    "corners",
    [
        [(1.0, 0.0), (1.0, 5.0)],
        [(1.0, 0.0), (1.5, 0.0), (1.5, 1.0), (0.8, -0.5)],
    ],
    ids=["simple_shear", "stretch_and_shear"],
)
def test_logarithmic_rate_equals_hencky(corners):
    """Integrating tau_dot = C : d + Omega_log tau - tau Omega_log reproduces the Hencky model,
    which is evaluated directly from F without any rate."""

    def elastic(strain):
        return 2.0 * MU * (strain - np.trace(strain) / 3.0 * np.eye(3)) + KAPPA * np.trace(strain) * np.eye(3)

    law = HenckyElasticity3D(PARAMETERS)
    tau = np.zeros((3, 3))
    substeps = 20
    for (stretch_0, shear_0), (stretch_1, shear_1) in zip(corners[:-1], corners[1:]):

        def tau_dot(s, tau):
            stretch = stretch_0 + s * (stretch_1 - stretch_0)
            F = deformation_gradient(stretch, shear_0 + s * (shear_1 - shear_0))
            dF = np.array(
                [
                    [stretch_1 - stretch_0, shear_1 - shear_0, 0.0],
                    [0.0, -(stretch_1 - stretch_0) / stretch**2, 0.0],
                    [0.0, 0.0, 0.0],
                ]
            )
            l = dF @ np.linalg.inv(F)
            omega = log_spin(F, l)
            return elastic(0.5 * (l + l.T)) + omega @ tau - tau @ omega

        n = 100 * substeps
        ds = 1.0 / n
        for k in range(n):
            s = k * ds
            k1 = tau_dot(s, tau)
            k2 = tau_dot(s + ds / 2, tau + ds / 2 * k1)
            k3 = tau_dot(s + ds / 2, tau + ds / 2 * k2)
            k4 = tau_dot(s + ds, tau + ds * k3)
            tau = tau + ds / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

        hencky = np.zeros(6)
        law.evaluate(0.0, 0.0, deformation_gradient(stretch_1, shear_1).flatten(), hencky, None, None)
        assert np.allclose(tau, mandel_to_tensor(hencky), rtol=0.0, atol=1e-9 * MU)


def test_closed_cycle():
    """Stretch, shear, unstretch, unshear: the Hencky model returns to the stress-free state
    without net work, the Jaumann rate of the corotational solver does not."""
    gradients = path([(1.0, 0.0), (1.5, 0.0), (1.5, 1.0), (1.0, 1.0), (1.0, 0.0)], 50)
    hencky = run_fe("large strain", gradients)
    corotational = run_fe("corotational", gradients)

    assert np.abs(hencky[-1]).max() <= 1e-12 * MU
    assert abs(work(gradients, hencky)) <= 1e-5 * MU
    # residual stress and net work of the Jaumann rate, see the docs notebook
    assert np.linalg.norm(corotational[-1]) == pytest.approx(0.722 * MU, rel=1e-2)
    assert work(gradients, corotational) == pytest.approx(0.130 * MU, rel=2e-2)
