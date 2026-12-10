# Copyright 2020 D-Wave Systems Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import sys
import random
import unittest
import itertools
import subprocess

from parameterized import parameterized

from qiskit.quantum_info import SparsePauliOp, Operator, Pauli
from qiskit.result import QuasiDistribution

import dimod
from dwave.system import DWaveSampler, EmbeddingComposite, DWaveCliqueSampler
from dwave.cloud.exceptions import ConfigFileError

from dwave.plugins.qiskit import DWaveMinimumEigensolver
from dwave.plugins.qiskit.minimum_eigen_solvers import DWaveMinimumEigensolverResult

# qiskit-optimization is an optional integration, not a dependency
try:
    from qiskit_optimization import QuadraticProgram
    from qiskit_optimization.algorithms import (
        MinimumEigenOptimizer, OptimizationResultStatus)
    from qiskit_optimization.minimum_eigensolvers import NumPyMinimumEigensolver
    from qiskit_optimization.translators import to_ising
except ImportError:
    qiskit_optimization_installed = False
else:
    qiskit_optimization_installed = True


def create_random_qubo_qp(size=3, min_bias=-1, max_bias=1, seed=None):
    rng = random.Random(seed)

    qp = QuadraticProgram()
    for v in range(size):
        qp.binary_var(str(v))

    qp.minimize(
        linear={i: rng.randint(min_bias, max_bias) for i in range(size)},
        quadratic={(i, j): rng.randint(min_bias, max_bias)
                   for i, j in itertools.combinations(range(size), 2)},
        constant=0.0)
    return qp


class TestMinimumEigensolver(unittest.TestCase):

    @parameterized.expand([
        ("Z", SparsePauliOp('Z'), ({0: -1}, {})),
        ("IZ", SparsePauliOp('IZ'), ({0: -1, 1: 0}, {})),
        ("ZZ", SparsePauliOp('ZZ'), ({}, {(0, 1): 1})),
        ("IZZI", SparsePauliOp('IZZI'), ({0: 0, 1: 0, 2: 0, 3: 0}, {(1, 2): 1})),
        ("IZZ+ZIZ", SparsePauliOp(['IZZ', 'ZIZ'], coeffs=[1, 2]),
         ({}, {(0, 1): 1, (0, 2): 2})),
        ("Z_matrix", SparsePauliOp.from_operator(Operator([[1, 0], [0, -1]])),
         ({0: -1}, {})),
        ("Z_pauli", Pauli('Z'), ({0: -1}, {})),
        ("II", SparsePauliOp('II', coeffs=[3]), ({0: 0, 1: 0}, {}, 3)),
        ("scaled", SparsePauliOp(['ZZ', 'IZ', 'ZI', 'II'], coeffs=[0.5, -2, 3, 1.5]),
         ({0: 2, 1: -3}, {(0, 1): 0.5}, 1.5)),
        ("unsimplified", SparsePauliOp(['Z', 'Z', 'I', 'I'], coeffs=[1, 2, 3, 4]),
         ({0: -3}, {}, 7)),
    ])
    def test_operator_conversion(self, name, operator, ising):
        mes = DWaveMinimumEigensolver(operator)
        bqm = dimod.BQM.from_ising(*ising)
        self.assertEqual(mes.operator, operator)
        self.assertIs(mes.bqm.vartype, dimod.BINARY)
        self.assertEqual(mes.bqm.spin, bqm)

    def test_operator_conversion_energies(self):
        """BQM energies match the operator's diagonal, with bit `x_i` of qubit
        `i` mapped to the +1/-1 eigenstate of `Z_i` for `x_i` of 0/1."""

        rng = random.Random(123)
        n = 4
        labels = [''.join('Z' if q in qubits else 'I' for q in reversed(range(n)))
                  for k in range(3) for qubits in itertools.combinations(range(n), k)]
        operator = SparsePauliOp(labels, coeffs=[rng.uniform(-1, 1) for _ in labels])
        diagonal = operator.to_matrix().diagonal().real

        bqm = DWaveMinimumEigensolver(operator).bqm

        self.assertEqual(sorted(bqm.variables), list(range(n)))
        for state in range(2 ** n):
            sample = {q: (state >> q) & 1 for q in range(n)}
            self.assertAlmostEqual(bqm.energy(sample), diagonal[state])

    @parameterized.expand([
        ("ZZZ", SparsePauliOp('ZZZ')),
        ("X", SparsePauliOp('X')),
        ("Y", SparsePauliOp('Y')),
        ("ZZ+XI", SparsePauliOp(['ZZ', 'XI'])),
        ("imaginary", SparsePauliOp('Z', coeffs=[1j])),
    ])
    def test_non_ising_operator(self, name, operator):
        with self.assertRaises(ValueError):
            DWaveMinimumEigensolver(operator)

    def test_interface(self):
        """Expected output format and exceptions."""

        # ising hamiltonian for a trivial qp (minimize -x), ground state: [1]
        operator = SparsePauliOp('Z', coeffs=[0.5])

        # use exact solver as sampler
        sampler = dimod.ExactSolver()
        dwave_mes = DWaveMinimumEigensolver(sampler=sampler)

        self.assertIsNone(dwave_mes.operator)
        self.assertEqual(dwave_mes.aux_operators, [])

        # test no operator provided error
        with self.assertRaises(ValueError):
            dwave_mes.compute_minimum_eigenvalue()

        # manually set operator
        result = dwave_mes.compute_minimum_eigenvalue(operator=operator)
        self.assertIsInstance(result, DWaveMinimumEigensolverResult)
        self.assertEqual(dwave_mes.operator, operator)
        self.assertEqual(result.eigenvalue, -0.5)
        self.assertIsInstance(result.eigenstate, QuasiDistribution)
        self.assertDictEqual(result.eigenstate.binary_probabilities(), {'1': 1.0})
        self.assertEqual(result.best_measurement['bitstring'], '1')
        self.assertEqual(result.best_measurement['value'], -0.5)

        # test aux operator
        result = dwave_mes.compute_minimum_eigenvalue(aux_operators=[operator])
        self.assertEqual(dwave_mes.aux_operators, [operator])
        self.assertEqual(len(result.aux_operators_evaluated), 1)

        # test .run
        result = dwave_mes.run()
        self.assertEqual(result.eigenvalue, -0.5)

    def test_degenerate_ground_states(self):
        # ground states: '0', '1'
        operator = SparsePauliOp('Z', coeffs=[0])

        # use exact solver as sampler
        dwave_mes = DWaveMinimumEigensolver(sampler=dimod.ExactSolver())

        result = dwave_mes.compute_minimum_eigenvalue(operator)
        self.assertEqual(result.eigenvalue, 0)
        self.assertDictEqual(result.eigenstate.binary_probabilities(),
                             {'0': 0.5, '1': 0.5})

    def test_ground_states_returned_only(self):
        # two ground states, six excited states
        operator = SparsePauliOp(['IZZ', 'ZIZ'], coeffs=[1, 2])
        # in Qiskit's little-endian convention (variable/qubit 0 rightmost)
        ground_states = ['001', '110']

        # use exact solver as sampler
        dwave_mes = DWaveMinimumEigensolver(sampler=dimod.ExactSolver())

        result = dwave_mes.compute_minimum_eigenvalue(operator)
        eigenstate = result.eigenstate.binary_probabilities()
        self.assertEqual(set(eigenstate), set(ground_states))
        self.assertAlmostEqual(sum(eigenstate.values()), 1)

    def test_aux_operators_as_list(self):
        # two ground states: '01', '10'
        operator = SparsePauliOp('ZZ')
        bqm = dimod.BQM.from_ising({}, {(0, 1): 1}).binary

        aux_operators = [SparsePauliOp('IZ'), SparsePauliOp('ZI')]
        aux_bqms = [dimod.BQM.from_ising({0: -1, 1: 0}, {}).binary,
                    dimod.BQM.from_ising({0: 0, 1: -1}, {}).binary]

        # use exact solver as sampler
        dwave_mes = DWaveMinimumEigensolver(sampler=dimod.ExactSolver())
        result = dwave_mes.compute_minimum_eigenvalue(operator, aux_operators)

        # verify conversion to bqm
        self.assertEqual(dwave_mes.bqm, bqm)
        self.assertEqual(dwave_mes.aux_bqms, aux_bqms)

        # verify aux_operator expectations over the two degenerate ground
        # states average out to zero: (-1 + 1)/2 and (+1 - 1)/2
        self.assertEqual(result.aux_operators_evaluated[0][0], 0)
        self.assertEqual(result.aux_operators_evaluated[1][0], 0)

    def test_aux_operators_as_dict(self):
        # two ground states: '01', '10'
        operator = SparsePauliOp('ZZ')
        bqm = dimod.BQM.from_ising({}, {(0, 1): 1}).binary

        aux_operators = {'01': SparsePauliOp('IZ'), '10': SparsePauliOp('ZI')}
        aux_bqms = {'01': dimod.BQM.from_ising({0: -1, 1: 0}, {}).binary,
                    '10': dimod.BQM.from_ising({0: 0, 1: -1}, {}).binary}

        # use exact solver as sampler
        dwave_mes = DWaveMinimumEigensolver(sampler=dimod.ExactSolver())
        result = dwave_mes.compute_minimum_eigenvalue(operator, aux_operators)

        # verify conversion to bqm
        self.assertEqual(dwave_mes.bqm, bqm)
        self.assertEqual(dwave_mes.aux_bqms, aux_bqms)

        # verify aux_operator expectations over the two degenerate ground
        # states average out to zero: (-1 + 1)/2 and (+1 - 1)/2
        self.assertEqual(result.aux_operators_evaluated['01'][0], 0)
        self.assertEqual(result.aux_operators_evaluated['10'][0], 0)

    def test_qiskit_optimization_not_required(self):
        """Solver is importable and usable when qiskit-optimization is not available."""

        code = "\n".join([
            "import sys",
            "sys.modules['qiskit_optimization'] = None      # block import",
            "import dimod",
            "from qiskit.quantum_info import SparsePauliOp",
            "from dwave.plugins.qiskit import DWaveMinimumEigensolver",
            "mes = DWaveMinimumEigensolver(sampler=dimod.ExactSolver())",
            "result = mes.compute_minimum_eigenvalue(SparsePauliOp('ZZ'))",
            "assert result.eigenvalue == -1, result",
        ])
        subprocess.run([sys.executable, "-c", code], check=True)


@unittest.skipUnless(qiskit_optimization_installed, "qiskit-optimization not installed")
class TestMinimumEigenOptimizerFlow(unittest.TestCase):
    """Test MinimumEigenOptimizer interfaces correctly with
    DWaveMinimumEigensolver. An exact solver is used instead of QPU.
    """

    @parameterized.expand([(size, ) for size in range(1, 5)])
    def test_to_ising_conversion(self, size):
        """BQM matches the QUBO that the Ising Hamiltonian was derived from."""

        qp = create_random_qubo_qp(size=size, min_bias=-10, max_bias=10, seed=12345)
        operator, offset = to_ising(qp)

        bqm = DWaveMinimumEigensolver(operator).bqm

        self.assertEqual(sorted(bqm.variables), list(range(size)))
        for x in itertools.product((0, 1), repeat=size):
            self.assertAlmostEqual(
                bqm.energy(dict(enumerate(x))) + offset, qp.objective.evaluate(list(x)))

    def test_unique_solution(self):
        # ground state: [1, 1]
        qp = QuadraticProgram()
        qp.binary_var('x')
        qp.binary_var('y')
        qp.minimize(quadratic={'xy': -1})

        dwave_mes = DWaveMinimumEigensolver(sampler=dimod.ExactSolver())
        optimizer = MinimumEigenOptimizer(dwave_mes)
        result = optimizer.solve(qp)

        self.assertEqual(list(result.x), [1.0, 1.0])
        self.assertEqual(result.fval, -1.0)

    def test_multiple_solutions(self):
        # ground states: [0, 0], [0, 1], [1, 0]
        qp = QuadraticProgram()
        qp.binary_var('x')
        qp.binary_var('y')
        qp.minimize(quadratic={'xy': 1})
        ground_states = set(['00', '01', '10'])

        dwave_mes = DWaveMinimumEigensolver(sampler=dimod.ExactSolver())
        optimizer = MinimumEigenOptimizer(dwave_mes)
        result = optimizer.solve(qp)

        self.assertEqual(result.fval, 0.0)

        # verify all ground states are present
        self.assertEqual(len(result.x), qp.get_num_vars())
        self.assertEqual(len(result.samples), len(ground_states))
        self.assertSetEqual(
            set(''.join(str(int(v)) for v in sample.x) for sample in result.samples),
            ground_states)

        # verify raw sampleset is accessible
        self.assertEqual(len(result.min_eigen_solver_result.sampleset), 2 ** qp.get_num_vars())

    def test_asymmetric_solution(self):
        # regression check for bit ordering: unique ground state [0, 1]
        qp = QuadraticProgram()
        qp.binary_var('x')
        qp.binary_var('y')
        qp.minimize(linear=[1, -2], quadratic={'xy': 1})

        dwave_mes = DWaveMinimumEigensolver(sampler=dimod.ExactSolver())
        optimizer = MinimumEigenOptimizer(dwave_mes)
        result = optimizer.solve(qp)

        self.assertEqual(list(result.x), [0.0, 1.0])
        self.assertEqual(result.fval, -2.0)


@unittest.skipUnless(qiskit_optimization_installed, "qiskit-optimization not installed")
class TestMinimumEigenOptimizerOnDWave(unittest.TestCase):
    """Test MinimumEigenOptimizer works with DWaveMinimumEigensolver backed by
    the default D-Wave QPU.
    """

    @classmethod
    def setUpClass(cls):
        try:
            cls.qpu = DWaveSampler()
        except (ValueError, ConfigFileError):
            raise unittest.SkipTest("no qpu available")

        cls.sampler = EmbeddingComposite(cls.qpu)

    @classmethod
    def tearDownClass(cls):
        cls.qpu.client.close()

    def test_default_sampler(self):
        """QP is solved with the default QPU sampler."""

        qp = create_random_qubo_qp(size=2, seed=123)

        mes = DWaveMinimumEigensolver()
        result = MinimumEigenOptimizer(mes).solve(qp)

        self.assertEqual(result.status, OptimizationResultStatus.SUCCESS)

    def test_solver_selection(self):
        """QP is solved on a QPU with Zephyr topology and embedded with a clique embedder."""

        qp = create_random_qubo_qp(size=3, seed=123)

        sampler = DWaveCliqueSampler(solver=dict(topology__type='zephyr'))
        mes = DWaveMinimumEigensolver(sampler=sampler)
        result = MinimumEigenOptimizer(mes).solve(qp)

        self.assertEqual(result.status, OptimizationResultStatus.SUCCESS)

    def test_sampling_params(self):
        """Sampling parameters are correctly propagated."""

        qp = create_random_qubo_qp(size=2, seed=123)
        num_reads = 1000

        mes = DWaveMinimumEigensolver(sampler=self.sampler, num_reads=num_reads)
        result = MinimumEigenOptimizer(mes).solve(qp)

        total_samples = sum(result.min_eigen_solver_result.sampleset.record.num_occurrences)
        self.assertEqual(total_samples, num_reads)

    @parameterized.expand([(size, ) for size in range(1, 5)])
    def test_random_qp(self, size):
        """QP solutions from NumPy exact solver and DWave MES match."""

        qp = create_random_qubo_qp(size=size, min_bias=-10, max_bias=10, seed=12345)

        # solve with Numpy MES
        numpy_mes = NumPyMinimumEigensolver()
        numpy_result = MinimumEigenOptimizer(numpy_mes).solve(qp)

        # solve with DWave MES
        dwave_mes = DWaveMinimumEigensolver(sampler=self.sampler)
        dwave_result = MinimumEigenOptimizer(dwave_mes).solve(qp)

        # test only energy, actual ground states might differ
        self.assertEqual(numpy_result.fval, dwave_result.fval)

    def test_quadratic_program(self):
        """MEO with DWave MES works for a non-QUBO QP."""

        # Minimize
        #  obj: a + [ - 2 a*b - 2 a*c + 2 b^2 ]/2 + 3
        # Subject To
        #  lin_geq: a + c >= 1
        #  lin_leq: b <= 3
        # Bounds
        #        a <= 7
        #        b <= 7
        #  0 <= c <= 1
        # Solution
        #  a = 7
        #  b = 3
        #  c = 1
        qp = QuadraticProgram()
        qp.integer_var(0, 7, 'a')
        qp.integer_var(0, 7, 'b')
        qp.binary_var('c')
        qp.minimize(constant=3, linear={'a': 1}, quadratic={'ab': -1, 'bb': 1, 'ac': -1})
        qp.linear_constraint(linear={'a': 1, 'c': 1}, sense='>=', rhs=1, name='lin_geq')
        qp.linear_constraint(linear={'b': 1}, sense='<=', rhs=3, name='lin_leq')

        # NOTE: auto penalty in LinearEqualityToPenalty is >100, resulting with
        # big dynamic range of QUBO coefficients. Try with penalty=1

        # solve with Numpy MES
        numpy_mes = NumPyMinimumEigensolver()
        numpy_meo = MinimumEigenOptimizer(numpy_mes, penalty=1)
        numpy_result = numpy_meo.solve(qp)

        # solve with DWave MES
        dwave_mes = DWaveMinimumEigensolver(sampler=self.sampler)
        dwave_meo = MinimumEigenOptimizer(dwave_mes, penalty=1)
        dwave_result = dwave_meo.solve(qp)

        # test only energy, actual ground states might differ
        self.assertEqual(numpy_result.fval, dwave_result.fval)
