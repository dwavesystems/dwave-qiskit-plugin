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

import logging
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, TypeVar, Union

import dimod
from dwave.system import DWaveSampler, AutoEmbeddingComposite

from qiskit.quantum_info import SparsePauliOp
from qiskit.quantum_info.operators.base_operator import BaseOperator
from qiskit.result import QuasiDistribution

__all__ = ['DWaveMinimumEigensolver', 'DWaveMinimumEigensolverResult']

logger = logging.getLogger(__name__)

_T = TypeVar('_T')
ListOrDict = Union[List[Optional[_T]], Dict[str, _T]]


@dataclass
class DWaveMinimumEigensolverResult:
    """Result of :meth:`DWaveMinimumEigensolver.compute_minimum_eigenvalue`.

    Provides the attributes of a sampling minimum eigensolver result, as
    defined in ``qiskit-optimization`` and ``qiskit-algorithms``
    (``SamplingMinimumEigensolverResult``), without depending on either.

    Attributes:
        eigenvalue:
            Lowest energy sampled.
        eigenstate:
            Quasi-distribution over the lowest-energy (ground state) samples.
        best_measurement:
            Best sample, as a mapping with keys ``state``, ``bitstring``,
            ``value`` and ``probability``.
        aux_operators_evaluated:
            Auxiliary operators' expectation values over ``eigenstate``,
            formatted as ``(value, metadata)`` tuples.
        sampleset:
            All samples returned by the D-Wave sampler.
    """

    eigenvalue: Optional[float] = None
    eigenstate: Optional[QuasiDistribution] = None
    best_measurement: Optional[Dict[str, Any]] = None
    aux_operators_evaluated: Optional[ListOrDict[Tuple[float, Dict[str, Any]]]] = None
    sampleset: Optional[dimod.SampleSet] = None


class DWaveMinimumEigensolver:
    """Obtain ground state(s) of an Ising Hamiltonian using D-Wave's QPU.

    Implements the sampling minimum eigensolver interface, as defined in
    ``qiskit-optimization`` and ``qiskit-algorithms``
    (``SamplingMinimumEigensolver``), without depending on either.

    Args:
        operator:
            Ising Hamiltonian qubit operator, with at most 2 Pauli Zs in
            any Pauli term.
        aux_operators:
            Auxiliary operators to be evaluated at each eigenvalue.
        sampler:
            Instantiated D-Wave sampler. Defaults to
            ~dwave.system.AutoEmbeddingComposite`-wrapped
           :class:`~dwave.system.AutoEmbeddingComposite`-wrapped
           :class:`~dwave.system.DWaveSampler` over a QPU solver.
        num_reads:
            Number of QPU reads.

    Note:
        Configured access to D-Wave API/Leap is a prerequisite.

    Example:
        # define a simple Ising Hamiltonian
        operator = SparsePauliOp(['ZZ', 'IZ'], coeffs=[1, 0.5])

        # find its ground state(s) using D-Wave QPU
        dwave_mes = DWaveMinimumEigensolver()
        result = dwave_mes.compute_minimum_eigenvalue(operator)

    Example:
        # define a simple quadratic program (requires qiskit-optimization)
        qp = QuadraticProgram()
        qp.binary_var('x')
        qp.binary_var('y')
        qp.minimize(linear=[1,-2], quadratic={('x', 'y'): 1})

        # solve it with a minimum eigen optimizer that uses D-Wave QPU
        dwave_mes = DWaveMinimumEigensolver()
        optimizer = MinimumEigenOptimizer(dwave_mes)
        result = optimizer.solve(qp)

    """

    def __init__(self,
                 operator: Optional[BaseOperator] = None,
                 aux_operators: Optional[ListOrDict[BaseOperator]] = None,
                 sampler: Optional[dimod.Sampler] = None,
                 num_reads: int = 100,
                 ) -> None:
        self.operator = operator
        self.aux_operators = aux_operators

        self._sampler = sampler
        self._num_reads = num_reads

    @classmethod
    def supports_aux_operators(cls) -> bool:
        # NOTE: qiskit-optimization's MinimumEigenOptimizer refuses to work with
        # solvers that do not claim aux operator support (it uses the flag as a
        # proxy for "returns an eigenstate"), so this has to return True
        return True

    def _operator_to_bqm(self, operator: BaseOperator) -> dimod.BinaryQuadraticModel:
        """Convert an Ising Hamiltonian operator (with at most 2 Pauli Zs in
        any Pauli term) to a `~dimod.BinaryQuadraticModel` suitable for
        submission to a D-Wave sampler.

        Variable ``i`` of the BQM corresponds to qubit ``i`` of the operator,
        with binary value ``x_i = (1 - Z_i) / 2``, i.e. bit 0/1 for the +1/-1
        eigenstate of Pauli Z.

        Raises:
            ValueError:
                If the operator is not an Ising Hamiltonian.
        """
        if not isinstance(operator, SparsePauliOp):
            operator = SparsePauliOp(operator)

        paulis = operator.paulis
        if paulis.x.any():
            raise ValueError(f"Pauli X or Y exists in the operator: {operator!r}")

        # include all qubits, to make sure implied, but not used, variables
        # are present in the BQM
        bqm = dimod.BinaryQuadraticModel(
            {v: 0.0 for v in range(operator.num_qubits)}, {}, 0.0, dimod.SPIN)

        # NOTE: `Z_i == -s_i`, for dimod's spin variable `s_i == 2*x_i - 1`
        for z, coeff in zip(paulis.z, operator.coeffs):
            if not math.isclose(coeff.imag, 0.0, abs_tol=1e-10):
                raise ValueError(
                    f"Imaginary coefficient exists in the operator: {operator!r}")

            qubits = z.nonzero()[0].tolist()
            match len(qubits):
                case 0:
                    bqm.offset += coeff.real
                case 1:
                    bqm.add_linear(qubits[0], -coeff.real)
                case 2:
                    bqm.add_quadratic(*qubits, coeff.real)
                case _:
                    raise ValueError("There are more than 2 Pauli Zs in a Pauli "
                                     f"term of the operator: {operator!r}")

        return bqm.change_vartype(dimod.BINARY, inplace=True)

    @property
    def operator(self) -> Optional[BaseOperator]:
        return self._operator

    @operator.setter
    def operator(self, operator: Optional[BaseOperator]) -> None:
        """Convert an Ising Hamiltonian operator to a binary quadratic model
        suitable for submission to a D-Wave sampler.

        Args:
            operator:
                Ising Hamiltonian qubit operator, with at most 2 Pauli Zs in
                any Pauli term.

        Raises:
            ValueError:
                If there are Pauli Xs or Ys in any Pauli term, if there are
                more than 2 Pauli Zs in any Pauli term, or if any Pauli term
                has an imaginary coefficient.

        """
        self._operator = operator
        logger.debug('operator set to %r', operator)

        if operator is not None:
            self._bqm = self._operator_to_bqm(operator)
            logger.debug('BQM set to %s', self._bqm)

    @property
    def aux_operators(self) -> Optional[List[Optional[BaseOperator]]]:
        return self._aux_operators

    @aux_operators.setter
    def aux_operators(self, aux_operators: Optional[ListOrDict[BaseOperator]] = None) -> None:
        if aux_operators is None:
            aux_operators = []

        self._aux_operators = aux_operators
        self._aux_bqms = None

    @property
    def bqm(self) -> dimod.BinaryQuadraticModel:
        """Binary quadratic model representation of Ising Hamiltonian operator.
        """
        bqm = getattr(self, '_bqm', None)
        if bqm is None:
            raise ValueError('operator not yet set, so bqm not yet available')
        return bqm

    @property
    def aux_bqms(self) -> ListOrDict[dimod.BinaryQuadraticModel]:
        """Binary quadratic model representations of auxiliary Ising Hamiltonian
        operators.
        """
        bqms = getattr(self, '_aux_bqms', None)

        if bqms is None:
            if isinstance(self.aux_operators, list):
                bqms = [None] * len(self.aux_operators)
                key_op_iterator = enumerate(self.aux_operators)
            else:
                bqms = {}
                key_op_iterator = self.aux_operators.items()

            for key, operator in key_op_iterator:
                bqms[key] = self._operator_to_bqm(operator)

            self._aux_bqms = bqms

        return bqms

    @property
    def sampler(self) -> dimod.Sampler:
        """Configured D-Wave sampler to use."""
        _sampler = getattr(self, '_sampler', None)
        if _sampler is None:
            _sampler = self._sampler = AutoEmbeddingComposite(DWaveSampler())
        return _sampler

    def compute_minimum_eigenvalue(
            self,
            operator: Optional[BaseOperator] = None,
            aux_operators: Optional[List[Optional[BaseOperator]]] = None
    ) -> DWaveMinimumEigensolverResult:
        self.operator = operator
        self.aux_operators = aux_operators
        return self._run()

    def _sample(self) -> dimod.SampleSet:
        params = {}
        if 'num_reads' in self.sampler.parameters:
            params['num_reads'] = self._num_reads
        return self.sampler.sample(self.bqm, **params)

    @staticmethod
    def _stringify(sample: Dict, variables: Sequence) -> str:
        """Convert a sample (mapping of variable to 0/1 value) to a bit string
        in Qiskit's little-endian convention (variable/qubit 0 rightmost).
        """
        return ''.join(str(sample[v]) for v in reversed(variables))

    def _eval_aux_operators(
            self, samples: List[Tuple[Dict, float]]) -> ListOrDict[Tuple[float, Dict[str, float]]]:
        """Evaluate all aux_operators as expectation values over the
        probability-weighted (ground state) samples.
        """
        if isinstance(self.aux_bqms, list):
            values = [None] * len(self.aux_bqms)
            key_bqm_iterator = enumerate(self.aux_bqms)
        else:
            values = {}
            key_bqm_iterator = self.aux_bqms.items()

        for key, bqm in key_bqm_iterator:
            values[key] = (sum(p * bqm.energy(sample) for sample, p in samples), {})

        return values

    def _run(self) -> DWaveMinimumEigensolverResult:
        """Sample the Ising Hamiltonian provided on a D-Wave QPU to obtain the
        ground state(s).

        Returns:
            DWaveMinimumEigensolverResult:
                Results, namely a quasi-distribution over ground state samples
                in `eigenstate` and the lowest energy in `eigenvalue`.

        Raises:
            ValueError:
                if no operator has been provided
        """

        sampleset = self._sample()

        logger.debug('sampleset: %r', sampleset)

        if sampleset.vartype is not dimod.BINARY:   # pragma: no cover
            logger.critical("Unexpected result: sampleset=%r", sampleset)
            raise TypeError('expected binary vartype of result sampleset')

        # approximate ground state(s) with lowest-energy samples returned
        ground = sampleset.lowest(rtol=0)
        logger.debug('ground states (%d): %r', len(ground), ground)

        variables = sorted(ground.variables)
        total = int(ground.record.num_occurrences.sum())

        # probability-weighted ground state samples
        samples = [(datum.sample, datum.num_occurrences / total)
                   for datum in ground.data(fields=['sample', 'num_occurrences'])]

        result = DWaveMinimumEigensolverResult()
        result.eigenvalue = ground.first.energy

        # NOTE: qiskit-optimization's `MinimumEigenOptimizer` interprets
        # eigenstate bitstrings in Qiskit's little-endian convention, i.e.
        # variable/qubit 0 rightmost
        result.eigenstate = QuasiDistribution(
            {self._stringify(sample, variables): p for sample, p in samples})

        best = self._stringify(ground.first.sample, variables)
        result.best_measurement = {
            'state': int(best, 2),
            'bitstring': best,
            'value': ground.first.energy,
            'probability': ground.first.num_occurrences / total,
        }

        # optionally, evaluate aux_operators
        if self._aux_operators:
            result.aux_operators_evaluated = self._eval_aux_operators(samples)

        # include all samples for inspection
        result.sampleset = sampleset

        logger.debug('run result: %r', result)

        return result

    def run(self,
            operator: Optional[BaseOperator] = None,
            aux_operators: Optional[List[Optional[BaseOperator]]] = None
    ) -> DWaveMinimumEigensolverResult:
        """Obtain ground state(s) of an Ising Hamiltonian using D-Wave's QPU.
        """
        return self.compute_minimum_eigenvalue(operator, aux_operators)
