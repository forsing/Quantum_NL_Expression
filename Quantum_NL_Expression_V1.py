# Quantum_NL_Expression 



# ======================================================================
# Quantum_NL_Expression_V1.py
# ======================================================================
#
# Quantum NL Expression V1
#
# Rational Exponents
# Dual Coherent Quantum Paths
# Noncommutative Quantum Memory
# Qiskit Controlled Rotations
# Exact Density Transfer Normalization
# Exact Global MAP
#
# Python 3.11.13
# Qiskit 1.4.4
# Apple M1 Pro | 16 GB RAM
#
# Lokalna kvantna simulacija.
# Bez klasicnog ML regresora.
# Bez klasifikatora.
# Bez slucajnog izbora kombinacija.
# Bez Statevector -> 7 x 39 projekcije.
#
# ======================================================================


import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import math
import random
import re

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np

from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator, Statevector


# ======================================================================
# REPRODUKTIVNOST
# ======================================================================

random.seed(39)
np.random.seed(39)


# ======================================================================
# CSV
# ======================================================================



FILES = (
    Path("/Users/4c/Desktop/GHQ/data/loto7_4744_k103.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4744_k103_loto_2994.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4744_k103_loto_plus_1750.csv"),
)



# ======================================================================
# KONFIGURACIJA
# ======================================================================

N = 39
K = 7

TOTAL = math.comb(N, K)

TRAIN_RATIO = 0.70
VALID_RATIO = 0.15

MAX_RUN = 4

MAP_BLOCK = 128

DETAILS = False

TOL = 1.0e-9

LINE = "=" * 66


# ======================================================================
# PARAMETRI
# ======================================================================

@dataclass(frozen=True)
class Parameters:

    denominator: int
    path_numerator: int
    path_denominator: int
    measurement: float

    @property
    def path_fraction(self):

        return Fraction(
            self.path_numerator,
            self.path_denominator
        )


PARAMETERS = (

    Parameters(8, 1, 32, 0.85),
    Parameters(8, 1, 16, 0.70),

    Parameters(12, 1, 32, 0.85),
    Parameters(12, 1, 16, 0.70),

    Parameters(16, 1, 32, 0.85),
    Parameters(16, 1, 16, 0.70),

    Parameters(24, 1, 32, 0.85),
    Parameters(24, 1, 16, 0.70),

    Parameters(32, 1, 32, 0.85),
    Parameters(32, 1, 16, 0.70),

)


# ======================================================================
# POMOCNE FUNKCIJE
# ======================================================================

def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def dagger(matrix):

    return np.swapaxes(
        matrix.conj(),
        -1,
        -2
    )


def format_numbers(numbers):

    return " ".join(
        f"{int(x):02d}"
        for x in numbers
    )


def longest_run(numbers):

    numbers = tuple(
        sorted(int(x) for x in numbers)
    )

    if not numbers:
        return 0

    maximum = 1
    current = 1

    for a, b in zip(
        numbers,
        numbers[1:]
    ):

        if b == a + 1:
            current += 1
        else:
            current = 1

        maximum = max(
            maximum,
            current
        )

    return maximum


def check_probability(value):

    value = float(value)

    require(
        math.isfinite(value),
        "Verovatnoca nije konacna."
    )

    require(
        0.0 < value <= 1.0 + TOL,
        "Verovatnoca je van dozvoljenih granica."
    )

    return value


# ======================================================================
# UCITAVANJE CSV
# ======================================================================

def load_csv(path):

    if not path.is_file():

        raise FileNotFoundError(
            f"CSV nije pronadjen: {path}"
        )

    rows = []

    with path.open(
        "r",
        encoding="utf-8-sig"
    ) as handle:

        for line_number, line in enumerate(
            handle,
            start=1
        ):

            line = line.strip()

            if not line:
                continue

            line = line.replace('"', "")

            tokens = [
                x
                for x in re.split(
                    r"[,;\s]+",
                    line
                )
                if x
            ]

            if len(tokens) != K:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    f"ocekujem tacno {K} brojeva."
                )

            try:

                numbers = [
                    int(x)
                    for x in tokens
                ]

            except ValueError as error:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "neispravan ceo broj."
                ) from error

            if len(set(numbers)) != K:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "ponovljeni brojevi."
                )

            if min(numbers) < 1 or max(numbers) > N:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "broj izvan intervala 1-39."
                )

            rows.append(
                sorted(x - 1 for x in numbers)
            )

    require(
        len(rows) >= 100,
        f"{path.name}: nedovoljno istorijskih kola."
    )

    return np.asarray(
        rows,
        dtype=np.int16
    )


def incidence_matrix(draws, n):

    matrix = np.zeros(
        (len(draws), n),
        dtype=np.int8
    )

    matrix[
        np.arange(len(draws))[:, None],
        draws
    ] = 1

    require(
        np.all(
            matrix.sum(axis=1)
            == draws.shape[1]
        ),
        "Neispravna matrica kombinacija."
    )

    return matrix


# ======================================================================
# NL EXPRESSION
# ======================================================================
#
# Racionalni eksponent:
#
# p = numerator / denominator
#
# Rotaciona interpretacija:
#
# (-1)^p = cos(pi*p) + i*sin(pi*p)
#
# Eksponent se cuva kao Fraction do trenutka
# numerickog formiranja Qiskit rotacije.
#
# Ne koristi se Python kompleksno stepenovanje
# sa neodredjenim izborom grane logaritma.
#
# ======================================================================

def rational_angle(
    numerator,
    denominator
):

    exponent = Fraction(
        int(numerator),
        int(denominator)
    )

    return math.pi * float(
        exponent
    )


def rational_phase(
    numerator,
    denominator
):

    angle = rational_angle(
        numerator,
        denominator
    )

    return complex(
        math.cos(angle),
        math.sin(angle)
    )


# ======================================================================
# ISTORIJSKI KVANTNI DOGADJAJI
# ======================================================================
#
# Za svaki broj i svako kolo:
#
# 0 = odsutan u oba kola
# 1 = novi ulazak
# 2 = izlazak
# 3 = ponovno pojavljivanje
#
# Dodatni kontekst:
#
# - odstupanje od poslednjeg pojavljivanja
# - broj ponovljenih brojeva iz prethodnog kola
#
# Intervali se koriste samo kao ulaz kvantnih
# rotacija. Ne predstavljaju kombinaciju preko
# osam razmaka.
#
# ======================================================================

@dataclass
class EventHistory:

    codes: np.ndarray
    gaps: np.ndarray
    overlaps: np.ndarray


def build_events(incidence):

    count, n = incidence.shape

    previous = np.zeros(
        n,
        dtype=np.int16
    )

    age = np.zeros(
        n,
        dtype=np.int64
    )

    codes = np.empty(
        (count, n),
        dtype=np.int8
    )

    gaps = np.empty(
        (count, n),
        dtype=np.int8
    )

    overlaps = np.empty(
        count,
        dtype=np.int8
    )

    for t in range(count):

        current = incidence[t].astype(
            np.int16
        )

        codes[t] = (
            2 * previous
            + current
        )

        overlaps[t] = int(
            previous @ current
        )

        # Racionalna klasa intervala.
        #
        # Razlicite duzine cekanja menjaju
        # fazu kvantne memorije.

        gaps[t] = (
            age % 8
        ).astype(
            np.int8
        )

        age = np.where(
            current == 1,
            0,
            age + 1
        )

        previous = current

    return EventHistory(
        codes=codes,
        gaps=gaps,
        overlaps=overlaps
    )


# ======================================================================
# QISKIT DUAL PATH CIRCUIT
# ======================================================================
#
# q0 = memorijski kubit
# q1 = kubit putanje
#
# Dve putanje imaju razlicit redosled rotacija.
#
# Putanja A:
#
#     RZ -> RY -> RZ
#
# Putanja B:
#
#     RY -> RZ -> RY
#
# Kontrolisane rotacije cuvaju razliku putanja.
#
# Njihovo sabiranje vrsi se tek pri predikciji.
#
# ======================================================================

@lru_cache(maxsize=None)
def quantum_event_operator(
    denominator,
    code,
    gap,
    overlap
):

    denominator = int(denominator)
    code = int(code)
    gap = int(gap)
    overlap = int(overlap)

    require(
        0 <= code <= 3,
        "Neispravan kod kvantnog dogadjaja."
    )

    require(
        0 <= gap <= 7,
        "Neispravna klasa intervala."
    )

    require(
        0 <= overlap <= 7,
        "Neispravan presek kola."
    )

    # Racionalni eksponenti zavise od vrste
    # istorijskog prelaza.

    x_values = (0, 5, -3, 7)
    y_values = (0, -2, 4, 3)
    z_values = (0, 3, 1, -5)

    x = x_values[code]
    y = y_values[code]
    z = z_values[code]

    # Aktivna promena faze i za odsustvo.
    # Identicno odsustvo ne proizvodi
    # proizvoljnu novu kombinaciju.

    if code == 0:

        x = 0
        y = 0

        z = (
            1
            if gap == 0
            else 0
        )

    else:

        x += gap - 3
        y += overlap - 1
        z += (gap + overlap) % 5 - 2

    alpha = rational_angle(
        x,
        denominator
    )

    beta = rational_angle(
        y,
        denominator
    )

    gamma = rational_angle(
        z,
        2 * denominator
    )

    circuit = QuantumCircuit(2)

    # --------------------------------------------------------------
    # Putanja A, aktivna za q1 = 0.
    # --------------------------------------------------------------

    circuit.x(1)

    circuit.crz(
        alpha,
        1,
        0
    )

    circuit.cry(
        beta,
        1,
        0
    )

    circuit.crz(
        gamma,
        1,
        0
    )

    circuit.x(1)

    # --------------------------------------------------------------
    # Putanja B, aktivna za q1 = 1.
    # --------------------------------------------------------------

    circuit.cry(
        -gamma,
        1,
        0
    )

    circuit.crz(
        beta,
        1,
        0
    )

    circuit.cry(
        alpha,
        1,
        0
    )

    full = np.asarray(
        Operator(circuit).data,
        dtype=np.complex128
    )

    require(
        np.allclose(
            dagger(full) @ full,
            np.eye(4),
            atol=TOL,
            rtol=0.0
        ),
        "Qiskit dogadjaj nije unitaran."
    )

    require(
        np.max(
            np.abs(full[:2, 2:])
        ) < TOL,
        "Neispravna prva kontrolisana putanja."
    )

    require(
        np.max(
            np.abs(full[2:, :2])
        ) < TOL,
        "Neispravna druga kontrolisana putanja."
    )

    result = np.stack(
        (
            full[:2, :2],
            full[2:, 2:]
        )
    )

    result.setflags(
        write=False
    )

    return result


# ======================================================================
# QISKIT INTERFERENCIJA PUTANJA
# ======================================================================
#
# Priprema putanje:
#
# |p> = sqrt(1-r)|0> + sqrt(r)|1>
#
# Posle evolucije dve putanje dobijaju
# relativnu fazu i.
#
# Povratak u pocetnu bazu kubita putanje daje:
#
# M = (1-r) A + i*r B
#
# A i B su akumulirani Qiskit operatori.
#
# Ukupna amplituda se formira koherentno.
#
# ======================================================================

@lru_cache(maxsize=None)
def interference_coefficients(
    numerator,
    denominator
):

    fraction = Fraction(
        numerator,
        denominator
    )

    r = float(fraction)

    require(
        0.0 < r < 0.5,
        "Neispravna relativna masa kvantnih putanja."
    )

    angle = 2.0 * math.asin(
        math.sqrt(r)
    )

    preparation = QuantumCircuit(1)

    preparation.ry(
        angle,
        0
    )

    initial = np.asarray(
        Statevector.from_instruction(
            preparation
        ).data,
        dtype=np.complex128
    )

    recombination = QuantumCircuit(1)

    recombination.p(
        rational_angle(1, 2),
        0
    )

    recombination.ry(
        -angle,
        0
    )

    readout = np.asarray(
        Operator(
            recombination
        ).data,
        dtype=np.complex128
    )

    coefficient_a = (
        readout[0, 0] * initial[0]
    )

    coefficient_b = (
        readout[0, 1] * initial[1]
    )

    require(
        abs(
            coefficient_a - (1.0 - r)
        ) < TOL,
        "Neispravna amplituda prve putanje."
    )

    require(
        abs(
            coefficient_b - 1j * r
        ) < TOL,
        "Neispravna amplituda druge putanje."
    )

    return (
        complex(coefficient_a),
        complex(coefficient_b)
    )


# ======================================================================
# KVANTNA MEMORIJA CELE ISTORIJE
# ======================================================================
#
# Za svaki broj cuvamo dve unitarne evolucije.
#
# A_t = U_A(t) A_(t-1)
# B_t = U_B(t) B_(t-1)
#
# Redosled proizvoda je vazan.
#
# Sva kola ucestvuju u zavrsnom stanju.
#
# ======================================================================

def build_quantum_history(
    events,
    denominator
):

    count, n = events.codes.shape

    # Samo stvarno postojeci tipovi dogadjaja
    # zahtevaju konstruisanje Qiskit kola.

    keys = (
        events.codes.astype(np.int32) * 64
        + events.gaps.astype(np.int32) * 8
        + events.overlaps[:, None].astype(np.int32)
    )

    lookup = np.zeros(
        (256, 2, 2, 2),
        dtype=np.complex128
    )

    for key in np.unique(keys):

        key = int(key)

        code = key // 64
        gap = (key // 8) % 8
        overlap = key % 8

        lookup[key] = quantum_event_operator(
            denominator,
            code,
            gap,
            overlap
        )

    memory = np.broadcast_to(
        np.eye(
            2,
            dtype=np.complex128
        ),
        (n, 2, 2, 2)
    ).copy()

    history = np.empty(
        (count + 1, n, 2, 2, 2),
        dtype=np.complex128
    )

    history[0] = memory

    identity = np.eye(
        2,
        dtype=np.complex128
    )

    for t in range(count):

        current = lookup[
            keys[t]
        ]

        memory = (
            current @ memory
        )

        history[t + 1] = memory

        if (
            (t + 1) % 512 == 0
            or t == count - 1
        ):

            error = float(
                np.max(
                    np.abs(
                        dagger(memory)
                        @ memory
                        - identity
                    )
                )
            )

            require(
                error < 1.0e-8,
                "Akumulirana kvantna memorija nije unitarna."
            )

    return history


def combine_quantum_paths(
    history,
    parameters
):

    coefficient_a, coefficient_b = (
        interference_coefficients(
            parameters.path_numerator,
            parameters.path_denominator
        )
    )

    result = (
        coefficient_a
        * history[..., 0, :, :]
        +
        coefficient_b
        * history[..., 1, :, :]
    )

    require(
        np.all(np.isfinite(result)),
        "Kvantna interferencija sadrzi NaN ili Inf."
    )

    return result


# ======================================================================
# INITIAL QUANTUM STATE
# ======================================================================

@lru_cache(maxsize=1)
def initial_quantum_state():

    circuit = QuantumCircuit(1)

    circuit.ry(
        rational_angle(1, 3),
        0
    )

    circuit.rz(
        rational_angle(1, 4),
        0
    )

    state = np.asarray(
        Statevector.from_instruction(
            circuit
        ).data,
        dtype=np.complex128
    )

    require(
        abs(
            float(np.vdot(state, state).real)
            - 1.0
        ) < TOL,
        "Pocetno kvantno stanje nije normalizovano."
    )

    state.setflags(
        write=False
    )

    return state


# ======================================================================
# QISKIT FINAL MEASUREMENT
# ======================================================================
#
# Merni operator:
#
# E = diag(1, measurement)
#
# Realizacija pomocu pomocnog kubita i
# kontrolisane RY rotacije.
#
# Meri se verovatnoca pomocnog kubita u stanju 0.
#
# ======================================================================

@lru_cache(maxsize=None)
def final_measurement_operator(
    measurement
):

    measurement = float(measurement)

    require(
        0.0 < measurement < 1.0,
        "Neispravan parametar merenja."
    )

    angle = (
        2.0 * math.acos(
            math.sqrt(measurement)
        )
    )

    circuit = QuantumCircuit(2)

    # q0 = memorijski kubit
    # q1 = pomocni merni kubit

    circuit.cry(
        angle,
        0,
        1
    )

    full = np.asarray(
        Operator(circuit).data,
        dtype=np.complex128
    )

    # Ulaz pomocnog kubita je 0.
    # Zadrzavamo izlaz sa pomocnim kubitom 0.

    amplitude_block = (
        full[:2, :2]
    )

    effect = (
        dagger(amplitude_block)
        @ amplitude_block
    )

    expected = np.diag(
        [1.0, measurement]
    )

    require(
        np.allclose(
            effect,
            expected,
            atol=TOL,
            rtol=0.0
        ),
        "Qiskit zavrsno merenje nije dosledno."
    )

    effect.setflags(
        write=False
    )

    return effect


# ======================================================================
# ZAJEDNICKA RASPODELA SEDMORKE
# ======================================================================
#
# Za sortiranu kombinaciju:
#
# S = (s1 < s2 < ... < s7)
#
# |psi_S> = M_s7 ... M_s2 M_s1 |psi_0>
#
# score(S) = <psi_S|E|psi_S>
#
# P(S) = score(S) / Z
#
# Matrice u opstem slucaju nisu komutativne.
#
# Svaka sedmorka ima jedinstven kanonski redosled.
#
# ======================================================================

def combination_score(
    matrices,
    indices,
    effect
):

    amplitude = initial_quantum_state().copy()

    for index in sorted(
        int(x) for x in indices
    ):

        amplitude = (
            matrices[index]
            @ amplitude
        )

    value = np.vdot(
        amplitude,
        effect @ amplitude
    )

    require(
        abs(float(value.imag)) < TOL,
        "Kompleksna greska Bornovog merenja."
    )

    result = float(value.real)

    require(
        math.isfinite(result)
        and result > 0.0,
        "Nepozitivna masa kombinacije."
    )

    return result


def batch_observed_scores(
    matrices,
    draws,
    effect
):

    count = len(draws)

    require(
        len(matrices) == count,
        "Neuskladjene kvantne istorije i rezultati."
    )

    state = initial_quantum_state()

    amplitude = np.broadcast_to(
        state,
        (count, 2)
    ).copy()

    rows = np.arange(count)

    for position in range(
        draws.shape[1]
    ):

        selected = matrices[
            rows,
            draws[:, position]
        ]

        amplitude = np.einsum(
            "bij,bj->bi",
            selected,
            amplitude
        )

    values = np.einsum(
        "bi,ij,bj->b",
        amplitude.conj(),
        effect,
        amplitude
    )

    require(
        np.max(
            np.abs(values.imag)
        ) < 1.0e-8,
        "Kompleksna greska istorijskih masa."
    )

    scores = values.real

    require(
        np.all(np.isfinite(scores))
        and np.all(scores > 0.0),
        "Neispravne istorijske mase."
    )

    return scores


# ======================================================================
# EXACT DENSITY TRANSFER NORMALIZATION
# ======================================================================
#
# R_j predstavlja zbir nenormalizovanih matrica
# gustine svih do sada formiranih j-podskupova.
#
# Pocetno stanje:
#
# R_0 = |psi_0><psi_0|
#
# Rekurzija:
#
# R_j <- R_j + M_i R_(j-1) M_i^dagger
#
# Azuriranje ide od veceg j ka manjem.
#
# Z = Tr(E R_7)
#
# Ova rekurzija tacno obuhvata svaku sedmorku
# jednom bez nabrajanja svih kombinacija
# tokom validacije i testa.
#
# ======================================================================

def exact_partition_batch(
    matrices,
    effect,
    k
):

    count, n = matrices.shape[:2]

    require(
        1 <= k <= n,
        "Neispravna kardinalnost normalizacije."
    )

    state = initial_quantum_state()

    initial_density = np.outer(
        state,
        state.conj()
    )

    density = np.zeros(
        (count, k + 1, 2, 2),
        dtype=np.complex128
    )

    density[:, 0] = initial_density

    for index in range(n):

        matrix = matrices[
            :,
            index
        ]

        maximum = min(
            index + 1,
            k
        )

        # Desna strana se izracunava pre
        # upisivanja nove vrednosti.
        #
        # Time isti broj ne moze biti
        # izabran vise puta.

        previous = density[
            :,
            :maximum
        ]

        forward = (
            matrix[:, None]
            @ previous
            @ dagger(matrix)[:, None]
        )

        density[
            :,
            1:maximum + 1
        ] += forward

    result = np.einsum(
        "ij,bji->b",
        effect,
        density[:, k]
    )

    require(
        np.all(
            np.abs(result.imag)
            <= 1.0e-8
            * np.maximum(
                1.0,
                np.abs(result.real)
            )
        ),
        "Kompleksna greska normalizacije."
    )

    partition = result.real

    require(
        np.all(np.isfinite(partition)),
        "Normalizacija sadrzi NaN ili Inf."
    )

    require(
        np.all(partition > 0.0),
        "Normalizacija nije pozitivna."
    )

    return partition


def exact_partition(
    matrices,
    effect,
    k
):

    return float(
        exact_partition_batch(
            matrices[None, ...],
            effect,
            k
        )[0]
    )


# ======================================================================
# HRONOLOSKA EVALUACIJA
# ======================================================================
#
# history[t] sadrzi samo kola:
#
# 0, 1, ..., t-1
#
# Stvarno kolo t ulazi u history[t+1].
#
# Nema upotrebe buduceg rezultata.
#
# ======================================================================

def evaluate_interval(
    history,
    draws,
    parameters,
    start,
    stop
):

    require(
        1 <= start < stop <= len(draws),
        "Neispravan interval evaluacije."
    )

    matrices = combine_quantum_paths(
        history[start:stop],
        parameters
    )

    effect = final_measurement_operator(
        parameters.measurement
    )

    scores = batch_observed_scores(
        matrices,
        draws[start:stop],
        effect
    )

    partition = exact_partition_batch(
        matrices,
        effect,
        K
    )

    probabilities = (
        scores / partition
    )

    require(
        np.all(probabilities > 0.0),
        "Nepozitivna verovatnoca evaluacije."
    )

    require(
        np.all(probabilities <= 1.0 + TOL),
        "Verovatnoca evaluacije veca od jedan."
    )

    losses = (
        np.log(partition)
        - np.log(scores)
    )

    require(
        np.all(np.isfinite(losses)),
        "NLL nije konacan."
    )

    return float(
        losses.mean()
    )


# ======================================================================
# IZBOR PARAMETARA
# ======================================================================

def select_parameters(
    draws,
    incidence,
    train_end,
    valid_end
):

    # U izboru parametara nema test podataka.

    events = build_events(
        incidence[:valid_end]
    )

    denominators = sorted(
        set(
            parameters.denominator
            for parameters in PARAMETERS
        )
    )

    best_parameters = None
    best_loss = math.inf

    for denominator in denominators:

        history = build_quantum_history(
            events,
            denominator
        )

        for parameters in PARAMETERS:

            if parameters.denominator != denominator:
                continue

            loss = evaluate_interval(
                history=history,
                draws=draws[:valid_end],
                parameters=parameters,
                start=train_end,
                stop=valid_end
            )

            if DETAILS:

                print(
                    "PARAM",
                    parameters,
                    f"NLL {loss:.8f}"
                )

            if loss < best_loss:

                best_loss = loss

                best_parameters = parameters

        del history

    require(
        best_parameters is not None,
        "Izbor parametara nije uspeo."
    )

    return (
        best_parameters,
        best_loss
    )


# ======================================================================
# EXACT GLOBAL MAP
# ======================================================================
#
# Za sortiranu sedmorku koristimo cetvrti
# broj kao pivot.
#
# S = (a,b,c,p,d,e,f)
#
# a < b < c < p < d < e < f
#
# Leva amplituda:
#
# L = M_p M_c M_b M_a |psi_0>
#
# Desni operator:
#
# R = M_f M_e M_d
#
# score(S) = <RL|E|RL>
#
# Sve sedmorke pregledaju se tacno jednom.
#
# ======================================================================

def triple_array(start, stop):

    count = stop - start

    if count < 3:

        return np.empty(
            (0, 3),
            dtype=np.int16
        )

    values = np.asarray(
        list(
            combinations(
                range(start, stop),
                3
            )
        ),
        dtype=np.int16
    )

    require(
        len(values) == math.comb(count, 3),
        "Neispravan broj trojki."
    )

    return values


def triple_operators(
    matrices,
    triples
):

    first = matrices[
        triples[:, 0]
    ]

    second = matrices[
        triples[:, 1]
    ]

    third = matrices[
        triples[:, 2]
    ]

    return (
        third
        @ second
        @ first
    )


def left_pivot_runs(
    triples,
    pivot
):

    count = len(triples)

    result = np.ones(
        count,
        dtype=np.int16
    )

    active = (
        triples[:, 2] == pivot - 1
    )

    result += active.astype(
        np.int16
    )

    active &= (
        triples[:, 1] == pivot - 2
    )

    result += active.astype(
        np.int16
    )

    active &= (
        triples[:, 0] == pivot - 3
    )

    result += active.astype(
        np.int16
    )

    return result


def right_pivot_runs(
    triples,
    pivot
):

    count = len(triples)

    result = np.zeros(
        count,
        dtype=np.int16
    )

    active = (
        triples[:, 0] == pivot + 1
    )

    result += active.astype(
        np.int16
    )

    active &= (
        triples[:, 1] == pivot + 2
    )

    result += active.astype(
        np.int16
    )

    active &= (
        triples[:, 2] == pivot + 3
    )

    result += active.astype(
        np.int16
    )

    return result


@dataclass
class MAPResult:

    indices: tuple

    score: float
    probability: float

    visited: int
    allowed: int

    direct_partition: float


def exact_global_map(
    matrices,
    effect,
    partition,
    max_run=MAX_RUN,
    block_size=MAP_BLOCK
):

    n = len(matrices)

    require(
        n >= 7,
        "Nedovoljno brojeva za MAP."
    )

    require(
        max_run >= 3,
        "MAP zahteva ogranicenje najmanje tri."
    )

    require(
        block_size > 0,
        "Neispravna velicina bloka."
    )

    require(
        np.allclose(
            effect,
            np.diag(np.diag(effect)),
            atol=TOL,
            rtol=0.0
        ),
        "MAP zahteva dijagonalni merni efekat."
    )

    e0 = float(
        effect[0, 0].real
    )

    e1 = float(
        effect[1, 1].real
    )

    initial = initial_quantum_state()

    best_score = -math.inf
    best_indices = None

    visited = 0
    allowed = 0

    partial_sums = []

    for pivot in range(
        3,
        n - 3
    ):

        left = triple_array(
            0,
            pivot
        )

        right = triple_array(
            pivot + 1,
            n
        )

        if len(left) == 0 or len(right) == 0:
            continue

        visited += (
            len(left) * len(right)
        )

        left_operators = triple_operators(
            matrices,
            left
        )

        left_amplitudes = (
            left_operators @ initial
        )

        left_amplitudes = np.einsum(
            "ij,bj->bi",
            matrices[pivot],
            left_amplitudes
        )

        right_operators = triple_operators(
            matrices,
            right
        )

        left_runs = left_pivot_runs(
            left,
            pivot
        )

        right_runs = right_pivot_runs(
            right,
            pivot
        )

        left_0 = left_amplitudes[
            :,
            0,
            None
        ]

        left_1 = left_amplitudes[
            :,
            1,
            None
        ]

        for start in range(
            0,
            len(right),
            block_size
        ):

            end = min(
                start + block_size,
                len(right)
            )

            current = right_operators[
                start:end
            ]

            amplitude_0 = (
                left_0
                * current[None, :, 0, 0]
                +
                left_1
                * current[None, :, 0, 1]
            )

            amplitude_1 = (
                left_0
                * current[None, :, 1, 0]
                +
                left_1
                * current[None, :, 1, 1]
            )

            scores = (
                e0 * np.abs(amplitude_0) ** 2
                +
                e1 * np.abs(amplitude_1) ** 2
            )

            require(
                np.all(np.isfinite(scores)),
                "MAP sadrzi neispravne mase."
            )

            require(
                np.all(scores > 0.0),
                "MAP sadrzi nepozitivne mase."
            )

            # Direktna suma svih kombinacija.
            #
            # Mora se podudarati sa nezavisnom
            # normalizacijom preko matrica gustine.

            partial_sums.append(
                float(
                    scores.sum(
                        dtype=np.float64
                    )
                )
            )

            # Ogranicenje maksimalno cetiri
            # uzastopna broja primenjuje se
            # tokom globalne pretrage.

            forbidden = (
                left_runs[:, None]
                + right_runs[None, start:end]
                > max_run
            )

            allowed += (
                scores.size
                - int(np.count_nonzero(forbidden))
            )

            scores[forbidden] = -np.inf

            flat = int(
                np.argmax(scores)
            )

            i, j = np.unravel_index(
                flat,
                scores.shape
            )

            score = float(
                scores[i, j]
            )

            if not math.isfinite(score):
                continue

            indices = (
                tuple(int(x) for x in left[i])
                + (pivot,)
                + tuple(
                    int(x)
                    for x in right[start + j]
                )
            )

            if (
                score > best_score
                or
                (
                    score == best_score
                    and
                    (
                        best_indices is None
                        or indices < best_indices
                    )
                )
            ):

                best_score = score
                best_indices = indices

    require(
        visited == math.comb(n, 7),
        "MAP nije pregledao sve kombinacije."
    )

    require(
        best_indices is not None,
        "Globalni maksimum nije pronadjen."
    )

    require(
        longest_run(best_indices) <= max_run,
        "MAP sadrzi nedozvoljen niz."
    )

    direct_partition = math.fsum(
        partial_sums
    )

    require(
        math.isclose(
            direct_partition,
            partition,
            rel_tol=1.0e-9,
            abs_tol=1.0e-9
        ),
        "Direktna i rekurzivna normalizacija se razlikuju."
    )

    direct_score = combination_score(
        matrices,
        best_indices,
        effect
    )

    require(
        math.isclose(
            direct_score,
            best_score,
            rel_tol=1.0e-9,
            abs_tol=1.0e-12
        ),
        "MAP masa nije dosledna kvantnim amplitudama."
    )

    probability = check_probability(
        direct_score / partition
    )

    return MAPResult(
        indices=best_indices,
        score=direct_score,
        probability=probability,
        visited=visited,
        allowed=allowed,
        direct_partition=direct_partition
    )


# ======================================================================
# TACNE MARGINALNE VEROVATNOCE
# ======================================================================
#
# P(i pripada S) =
#
# 1 - Z(bez broja i) / Z
#
# Marginale se koriste za internu proveru
# raspodele i proveru istih NEXT rezultata.
#
# Ne koriste se za izbor sedmorke.
#
# ======================================================================

def exact_marginals(
    matrices,
    effect,
    partition,
    k
):

    n = len(matrices)

    reduced = np.stack(
        [
            np.delete(
                matrices,
                index,
                axis=0
            )
            for index in range(n)
        ]
    )

    excluded = exact_partition_batch(
        reduced,
        effect,
        k
    )

    marginals = (
        1.0 - excluded / partition
    )

    require(
        np.all(marginals >= -TOL),
        "Negativna marginalna verovatnoca."
    )

    require(
        np.all(marginals <= 1.0 + TOL),
        "Marginalna verovatnoca veca od jedan."
    )

    require(
        abs(
            float(marginals.sum())
            - k
        ) < 1.0e-8,
        "Zbir marginalnih verovatnoca nije sedam."
    )

    return marginals


# ======================================================================
# NEZAVISNA QISKIT PROVERA PUTANJA
# ======================================================================

def check_path_interference():

    parameters = PARAMETERS[1]

    r = float(
        parameters.path_fraction
    )

    angle = (
        2.0 * math.asin(
            math.sqrt(r)
        )
    )

    first = quantum_event_operator(
        parameters.denominator,
        1,
        3,
        1
    )

    second = quantum_event_operator(
        parameters.denominator,
        2,
        1,
        2
    )

    memory = (
        second @ first
    )

    coefficient_a, coefficient_b = (
        interference_coefficients(
            parameters.path_numerator,
            parameters.path_denominator
        )
    )

    effective = (
        coefficient_a * memory[0]
        + coefficient_b * memory[1]
    )

    # Nezavisne dve putanje spojene
    # u jednom Qiskit kolu.

    controlled = np.zeros(
        (4, 4),
        dtype=np.complex128
    )

    controlled[:2, :2] = memory[0]
    controlled[2:, 2:] = memory[1]

    circuit = QuantumCircuit(2)

    circuit.ry(
        angle,
        1
    )

    circuit.unitary(
        controlled,
        [0, 1]
    )

    circuit.p(
        math.pi / 2.0,
        1
    )

    circuit.ry(
        -angle,
        1
    )

    direct = np.asarray(
        Operator(circuit).data,
        dtype=np.complex128
    )

    require(
        np.allclose(
            direct[:2, :2],
            effective,
            atol=TOL,
            rtol=0.0
        ),
        "Interferencija nije dosledna Qiskit kolu."
    )

    require(
        np.linalg.norm(
            memory[0] - memory[1]
        ) > 1.0e-8,
        "Kvantne putanje su degenerisane."
    )


# ======================================================================
# PROVERA NEKOMUTATIVNOSTI
# ======================================================================

def check_noncommutativity():

    first = quantum_event_operator(
        12,
        1,
        4,
        2
    )

    second = quantum_event_operator(
        12,
        3,
        2,
        1
    )

    difference = (
        first @ second
        - second @ first
    )

    require(
        np.linalg.norm(difference) > 1.0e-8,
        "Izabrani kvantni prelazi ne razlikuju redosled."
    )


# ======================================================================
# PROVERA MALOG PROBLEMA
# ======================================================================

def check_small_problem():

    n = 11
    k = 7

    draws = np.asarray(
        [
            [0, 1, 2, 3, 5, 7, 9],
            [1, 2, 3, 4, 6, 8, 10],
            [0, 2, 4, 5, 6, 7, 10],
            [1, 3, 4, 5, 7, 8, 9],
            [0, 1, 2, 6, 7, 9, 10],
            [0, 2, 3, 4, 5, 8, 10],
            [1, 2, 4, 6, 7, 8, 9],
            [0, 1, 3, 5, 6, 9, 10],
            [0, 2, 3, 6, 7, 8, 10],
            [1, 2, 4, 5, 6, 8, 9],
        ],
        dtype=np.int16
    )

    incidence = incidence_matrix(
        draws,
        n
    )

    events = build_events(
        incidence
    )

    parameters = PARAMETERS[3]

    history = build_quantum_history(
        events,
        parameters.denominator
    )

    matrices = combine_quantum_paths(
        history[-1],
        parameters
    )

    effect = final_measurement_operator(
        parameters.measurement
    )

    partition = exact_partition(
        matrices,
        effect,
        k
    )

    result = exact_global_map(
        matrices=matrices,
        effect=effect,
        partition=partition,
        max_run=4,
        block_size=5
    )

    brute_scores = []

    brute_best = -math.inf

    brute_allowed = 0

    brute_marginals = np.zeros(
        n,
        dtype=np.float64
    )

    for indices in combinations(
        range(n),
        k
    ):

        score = combination_score(
            matrices,
            indices,
            effect
        )

        brute_scores.append(score)

        brute_marginals[
            np.asarray(
                indices,
                dtype=np.int64
            )
        ] += score

        if longest_run(indices) <= MAX_RUN:

            brute_allowed += 1

            brute_best = max(
                brute_best,
                score
            )

    brute_partition = math.fsum(
        brute_scores
    )

    require(
        math.isclose(
            brute_partition,
            partition,
            rel_tol=1.0e-10,
            abs_tol=1.0e-10
        ),
        "Mala eksplicitna normalizacija nije prosla."
    )

    require(
        abs(
            brute_best - result.score
        ) < 1.0e-10,
        "Globalni MAP nije pronasao pravi maksimum."
    )

    require(
        brute_allowed == result.allowed,
        "Pogresan broj dozvoljenih sedmorki."
    )

    marginals = exact_marginals(
        matrices,
        effect,
        partition,
        k
    )

    require(
        np.allclose(
            marginals,
            brute_marginals / brute_partition,
            atol=1.0e-9,
            rtol=0.0
        ),
        "Provera marginalnih verovatnoca nije prosla."
    )


# ======================================================================
# PROVERA HRONOLOGIJE
# ======================================================================

def check_chronology():

    draws = np.asarray(
        [
            [0, 1, 2, 3, 4, 6, 8],
            [0, 1, 3, 5, 6, 7, 9],
            [1, 2, 3, 4, 5, 7, 8],
            [0, 2, 4, 5, 6, 8, 9],
            [0, 1, 2, 4, 6, 7, 9],
            [1, 2, 3, 5, 6, 7, 8],
            [0, 2, 3, 4, 7, 8, 9],
            [0, 1, 3, 4, 5, 6, 9],
        ],
        dtype=np.int16
    )

    incidence = incidence_matrix(
        draws,
        10
    )

    parameters = PARAMETERS[4]

    history = build_quantum_history(
        build_events(incidence),
        parameters.denominator
    )

    batch_nll = evaluate_interval(
        history=history,
        draws=draws,
        parameters=parameters,
        start=4,
        stop=len(draws)
    )

    individual = []

    effect = final_measurement_operator(
        parameters.measurement
    )

    for t in range(
        4,
        len(draws)
    ):

        past_events = build_events(
            incidence[:t]
        )

        past_history = build_quantum_history(
            past_events,
            parameters.denominator
        )

        require(
            np.allclose(
                past_history[-1],
                history[t],
                atol=TOL,
                rtol=0.0
            ),
            "Buduci podatak utice na ranije stanje."
        )

        matrices = combine_quantum_paths(
            past_history[-1],
            parameters
        )

        partition = exact_partition(
            matrices,
            effect,
            K
        )

        score = combination_score(
            matrices,
            draws[t],
            effect
        )

        individual.append(
            math.log(partition)
            - math.log(score)
        )

    direct_nll = float(
        np.mean(individual)
    )

    require(
        abs(
            direct_nll - batch_nll
        ) < 1.0e-9,
        "Hronoloska i grupna evaluacija nisu dosledne."
    )


# ======================================================================
# GLAVNE INTERNE PROVERE
# ======================================================================

def run_internal_checks():

    require(
        TOTAL == 15380937,
        "Pogresan broj Loto 7/39 kombinacija."
    )

    require(
        len(FILES) == 3,
        "Potrebna su tri CSV fajla."
    )

    require(
        len(set(FILES)) == 3,
        "CSV putanje nisu jedinstvene."
    )

    require(
        len(PARAMETERS) > 0,
        "Nema parametara za validaciju."
    )

    require(
        abs(
            rational_phase(1, 2) - 1j
        ) < TOL,
        "Racionalna faza p=1/2 nije ispravna."
    )

    require(
        abs(
            rational_phase(1, 1) + 1.0
        ) < TOL,
        "Racionalna faza p=1 nije ispravna."
    )

    for parameters in PARAMETERS:

        require(
            parameters.denominator > 0,
            "Neispravan imenilac."
        )

        require(
            0.0 < float(parameters.path_fraction) < 0.5,
            "Neispravna masa putanje."
        )

        require(
            0.0 < parameters.measurement < 1.0,
            "Neispravno merenje."
        )

    check_path_interference()

    check_noncommutativity()

    check_small_problem()

    check_chronology()


# ======================================================================
# REZULTAT
# ======================================================================

@dataclass
class PredictionResult:

    path: Path

    validation_nll: float
    test_nll: float

    numbers: tuple

    probability: float

    parameters: Parameters

    matrices: np.ndarray
    effect: np.ndarray

    partition: float
    marginals: np.ndarray

    visited: int
    allowed: int

    history_size: int


# ======================================================================
# OBRADA JEDNOG CSV FAJLA
# ======================================================================

def process_file(path):

    draws = load_csv(
        path
    )

    count = len(draws)

    incidence = incidence_matrix(
        draws,
        N
    )

    train_end = int(
        count * TRAIN_RATIO
    )

    valid_end = int(
        count
        * (TRAIN_RATIO + VALID_RATIO)
    )

    require(
        2 <= train_end < valid_end < count,
        "Neispravne granice istorijskih podataka."
    )

    # --------------------------------------------------------------
    # 1. HRONOLOSKA VALIDACIJA
    # --------------------------------------------------------------

    parameters, validation_nll = select_parameters(
        draws=draws,
        incidence=incidence,
        train_end=train_end,
        valid_end=valid_end
    )

    # --------------------------------------------------------------
    # 2. KVANTNA EVOLUCIJA CELE ISTORIJE
    # --------------------------------------------------------------

    events = build_events(
        incidence
    )

    history = build_quantum_history(
        events,
        parameters.denominator
    )

    require(
        len(history) == count + 1,
        "Nepotpuna kvantna istorija."
    )

    # --------------------------------------------------------------
    # 3. PONOVLJENA VALIDACIONA PROVERA
    # --------------------------------------------------------------

    repeated_validation = evaluate_interval(
        history=history,
        draws=draws,
        parameters=parameters,
        start=train_end,
        stop=valid_end
    )

    require(
        abs(
            repeated_validation
            - validation_nll
        ) < 1.0e-9,
        "Validacija nije dosledna."
    )

    # --------------------------------------------------------------
    # 4. NEZAVISNI HRONOLOSKI TEST
    # --------------------------------------------------------------

    test_nll = evaluate_interval(
        history=history,
        draws=draws,
        parameters=parameters,
        start=valid_end,
        stop=count
    )

    # --------------------------------------------------------------
    # 5. NEXT
    # --------------------------------------------------------------
    #
    # history[count] sadrzi svako dostupno
    # istorijsko kolo.
    # --------------------------------------------------------------

    matrices = combine_quantum_paths(
        history[count],
        parameters
    )

    del history

    effect = final_measurement_operator(
        parameters.measurement
    )

    # --------------------------------------------------------------
    # 6. PROVERA KVANTNIH OPERATORA
    # --------------------------------------------------------------

    singular_values = np.linalg.svd(
        matrices,
        compute_uv=False
    )

    minimum_expected = (
        1.0
        - 2.0 * float(
            parameters.path_fraction
        )
    )

    require(
        float(singular_values.min())
        >= minimum_expected - 1.0e-8,
        "Kvantna interferencija je izgubila pozitivnost."
    )

    require(
        float(singular_values.max())
        <= 1.0 + 1.0e-8,
        "Kvantna amplituda prelazi dozvoljenu normu."
    )

    # --------------------------------------------------------------
    # 7. TACNA NORMALIZACIJA
    # --------------------------------------------------------------

    partition = exact_partition(
        matrices,
        effect,
        K
    )

    marginals = exact_marginals(
        matrices,
        effect,
        partition,
        K
    )

    # --------------------------------------------------------------
    # 8. GLOBALNI MAKSIMUM
    # --------------------------------------------------------------

    result = exact_global_map(
        matrices=matrices,
        effect=effect,
        partition=partition,
        max_run=MAX_RUN,
        block_size=MAP_BLOCK
    )

    require(
        result.visited == TOTAL,
        "Nisu pregledane sve kombinacije."
    )

    numbers = tuple(
        int(x) + 1
        for x in result.indices
    )

    require(
        len(numbers) == K,
        "NEXT nema sedam brojeva."
    )

    require(
        len(set(numbers)) == K,
        "NEXT sadrzi duplikate."
    )

    require(
        min(numbers) >= 1
        and max(numbers) <= N,
        "NEXT je izvan intervala 1-39."
    )

    require(
        longest_run(numbers) <= MAX_RUN,
        "NEXT ima vise od cetiri uzastopna broja."
    )

    return PredictionResult(
        path=path,
        validation_nll=validation_nll,
        test_nll=test_nll,
        numbers=numbers,
        probability=result.probability,
        parameters=parameters,
        matrices=matrices.copy(),
        effect=effect.copy(),
        partition=partition,
        marginals=marginals,
        visited=result.visited,
        allowed=result.allowed,
        history_size=count
    )


# ======================================================================
# PROVERA ISTIH NEXT REZULTATA
# ======================================================================

def check_duplicate_predictions(results):

    for first, second in combinations(
        results,
        2
    ):

        if first.numbers != second.numbers:
            continue

        print()
        print("PROVERA ISTOG NEXT REZULTATA")
        print(first.path.name)
        print(second.path.name)

        marginal_difference = float(
            np.max(
                np.abs(
                    first.marginals
                    - second.marginals
                )
            )
        )

        probability_difference = abs(
            first.probability
            - second.probability
        )

        operator_difference = float(
            np.max(
                np.abs(
                    first.matrices
                    - second.matrices
                )
            )
        )

        if (
            marginal_difference > 1.0e-10
            or probability_difference > 1.0e-15
        ):

            print(
                "Razlicite kvantne raspodele imaju isti MAP."
            )

        elif (
            operator_difference < 1.0e-11
            and np.allclose(
                first.effect,
                second.effect,
                atol=1.0e-11,
                rtol=0.0
            )
        ):

            print(
                "Kvantni operatori su numericki isti."
            )

            print(
                "Potrebna je provera degeneracije."
            )

        else:

            print(
                "Razliciti operatori daju isti NEXT."
            )

            print(
                "Marginalna provera nije utvrdila razliku raspodela."
            )

        if DETAILS:

            print(
                f"Razlika margina   | {marginal_difference:.12e}"
            )

            print(
                f"Razlika operatora | {operator_difference:.12e}"
            )

            print(
                f"Razlika MAP P     | {probability_difference:.12e}"
            )


# ======================================================================
# ISPIS
# ======================================================================

def print_header():

    print(LINE)
    print("Quantum NL Expression V1")
    print("Rational Exponents | Dual Coherent Quantum Paths")
    print("Qiskit Controlled Rotations | Noncommutative Memory")
    print("Exact Density Transfer | Exact Global MAP")
    print(LINE)


def print_result(result):

    print()

    print(result.path.name)

    print(
        f"VALIDACIJA | NLL {result.validation_nll:.8f}"
    )

    print(
        f"TEST       | NLL {result.test_nll:.8f}"
    )

    print(
        f"NEXT       | {format_numbers(result.numbers)}"
    )

    if DETAILS:

        print(
            f"ISTORIJA   | {result.history_size}"
        )

        print(
            f"MAP P      | {result.probability:.12e}"
        )

        print(
            f"PARTITION  | {result.partition:.12e}"
        )

        print(
            f"PREGLEDANO | {result.visited}"
        )

        print(
            f"DOZVOLJENO | {result.allowed}"
        )

        print(
            f"PARAMETRI  | {result.parameters}"
        )


# ======================================================================
# MAIN
# ======================================================================

def main():

    print_header()

    run_internal_checks()

    results = []

    for path in FILES:

        result = process_file(
            path
        )

        print_result(
            result
        )

        results.append(
            result
        )

    require(
        len(results) == 3,
        "Nisu obradjena sva tri CSV fajla."
    )

    check_duplicate_predictions(
        results
    )

    print()
    print(LINE)


if __name__ == "__main__":

    main()



"""
==================================================================
Quantum NL Expression V1
Rational Exponents | Dual Coherent Quantum Paths
Qiskit Controlled Rotations | Noncommutative Memory
Exact Density Transfer | Exact Global MAP
==================================================================

loto7_4744_k103.csv
VALIDACIJA | NLL 16.55175263
TEST       | NLL 16.54741584
NEXT       | 01 04 11 17 31 37 39

loto7_4744_k103_loto_2994.csv
VALIDACIJA | NLL 16.54906640
TEST       | NLL 16.55318093
NEXT       | 18 24 25 27 28 38 39

loto7_4744_k103_loto_plus_1750.csv
VALIDACIJA | NLL 16.53588287
TEST       | NLL 16.57520386
NEXT       | 04 07 08 18 21 23 26

==================================================================
"""



"""
Tomio Kobayashi razvija NL Algebra sa racionalnim eksponentima, kompleksnim rotacijama i hiperboličkim transformacijama. 

Za NEXT izdvajam:
- Kodiranje istorijskih prelaza racionalnim eksponentima.
- Akumulaciju kvantnih faza kroz istorijska kola.
- Interferenciju različitih putanja koje završavaju istim stanjem.
- Qiskit kontrolisane rotacije.
- Zajedničku raspodelu sedmorki i Exact Global MAP.
Posebno je interesantno očuvanje informacija o faznim putanjama pre njihovog objedinjavanja.

Racionalni eksponenti direktno utiču na Qiskit amplitude i izbor sedmorke.


- Racionalni eksponenti i kompleksne faze.
- Dve koherentne kvantne putanje za svaki broj.
- Qiskit kontrolisane rotacije i interferencija amplituda.
- Nekomutativna evolucija kvantne memorije.
- Tačna normalizacija zajedničke raspodele.
- Exact Global MAP preko svih 15.380.937 kombinacija.


Posebnost ovog modela je očuvanje dve odvojene kompleksne kvantne putanje kroz celu istoriju. 
Njihova interferencija neposredno određuje verovatnoću svake sedmorke.

Qiskit formira kvantne operatore, amplitude i završno merenje. 
NumPy obavlja njihovu lokalnu numeričku simulaciju i pretragu maksimuma.

Ugrađene su nezavisne provere normalizacije, interferencije, hronologije i globalnog maksimuma. 
"""
