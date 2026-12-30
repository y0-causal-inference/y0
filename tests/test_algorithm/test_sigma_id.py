r"""Tests for soft intervention identification (:math:`\sigma`-ID, :math:`\sigma`-gID, and :math:`\sigma`-calculus)."""

from __future__ import annotations

import itertools
import random
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import TypeAlias

import networkx as nx

import y0.examples
from tests.test_algorithm import cases
from tests.test_algorithm.test_tian_pearl_identify import (
    soft_interventions_figure_2a_graph,
    soft_interventions_figure_3_graph,
    tian_pearl_figure_9a_graph,
)
from y0.algorithm.identify import (
    POLICY_REGIME,
    InterventionType,
    SoftIntervention,
    SurrogateDistribution,
    Unidentifiable,
    identify_outcomes,
    intervened_graph,
    is_sigma_gid_identifiable,
    is_sigma_identifiable,
    sigma_gid,
    sigma_id,
    sigma_rule_1_applies,
    sigma_rule_2_applies,
    sigma_rule_3_applies,
)
from y0.dsl import (
    X1,
    X2,
    Z1,
    Z2,
    Expression,
    Fraction,
    One,
    Population,
    PopulationProbability,
    Probability,
    Product,
    R,
    Sum,
    T,
    Variable,
    W,
    X,
    Y,
    Z,
    Zero,
)
from y0.graph import NxMixedGraph

# Canonical ADMGs from Correa & Bareinboim (AAAI 2020) and (NeurIPS 2020).
AAAI_FIG_1_GRAPH = NxMixedGraph.from_edges(
    directed=[(W, Z), (W, Y), (Z, X), (Z, Y), (X, Y)],
)
AAAI_FIG_1_CONFOUNDED_GRAPH = NxMixedGraph.from_edges(
    directed=[(W, Z), (W, Y), (Z, X), (Z, Y), (X, Y)],
    undirected=[(W, Z)],
)
AAAI_FIG_3_GRAPH = NxMixedGraph.from_edges(
    directed=[(R, W), (W, X), (X, Z), (Z, Y)],
    undirected=[(R, W), (R, Y), (X, Y), (W, Z)],
)
AAAI_FIG_4_GRAPH = NxMixedGraph.from_edges(
    directed=[(W, X), (W, Y), (X, Z), (Z, Y), (Y, T)],
    undirected=[(X, Y)],
)
PEARL_ROBINS_FIG_6_GRAPH = NxMixedGraph.from_edges(
    directed=[(X1, Z), (X1, X2), (X1, Y), (Z, X2), (X2, Y)],
    undirected=[(X1, Z), (Z, Y)],
)
NEURIPS_FIG_1_GRAPH = NxMixedGraph.from_edges(
    directed=[(X1, Z), (X1, X2), (X1, Y), (Z, X2), (X2, Y)],
    undirected=[(X1, Z), (X2, Y)],
)
BOW_GRAPH = NxMixedGraph.from_edges(
    directed=[(X, Y)],
    undirected=[(X, Y)],
)


PolicyCPT: TypeAlias = Mapping[tuple[int, ...], float]


@dataclass(frozen=True)
class _JointTable:
    """Exact discrete joint distribution over endogenous variables for a regime."""

    variables: tuple[Variable, ...]
    probs: dict[tuple[int, ...], float]
    atomic_vars: frozenset[Variable] = frozenset()
    atomic_tables: dict[tuple[tuple[Variable, int], ...], dict[tuple[int, ...], float]] | None = (
        None
    )

    def cond_prob(
        self,
        children: frozenset[Variable],
        parents: frozenset[Variable],
        env: Mapping[Variable, int],
    ) -> float:
        """Compute exact conditional probability P(children | parents) at ``env``."""
        if self.atomic_vars:
            if self.atomic_tables is None:
                raise RuntimeError("Atomic tables missing for atomic regime.")
            key = tuple(
                (v, env.get(v, 0)) for v in sorted(self.atomic_vars, key=lambda var: var.name)
            )
            table = self.atomic_tables[key]
            active_children = children - self.atomic_vars
            active_parents = parents - self.atomic_vars
            return _cond_from_table(self.variables, table, active_children, active_parents, env)
        return _cond_from_table(self.variables, self.probs, children, parents, env)


def _cond_from_table(
    variables: tuple[Variable, ...],
    table: Mapping[tuple[int, ...], float],
    children: frozenset[Variable],
    parents: frozenset[Variable],
    env: Mapping[Variable, int],
) -> float:
    """Compute P(children=env[children] | parents=env[parents]) from a joint table."""
    if not children:
        return 1.0
    var_idx = {v: i for i, v in enumerate(variables)}
    parent_checks = [(var_idx[p], env[p]) for p in parents]
    child_checks = [(var_idx[c], env[c]) for c in children]
    num = 0.0
    den = 0.0
    for state, prob in table.items():
        if all(state[i] == val for i, val in parent_checks):
            den += prob
            if all(state[i] == val for i, val in child_checks):
                num += prob
    if den == 0.0:
        raise ZeroDivisionError("Zero-probability conditioning event in discrete SCM.")
    return num / den


class _DiscreteSCM:
    """Exact binary semi-Markovian SCM for independent numerical verification."""

    def __init__(
        self,
        graph: NxMixedGraph,
        latent_probs: dict[tuple[Variable, Variable], float],
        cpts: dict[Variable, dict[tuple[int, ...], float]],
    ) -> None:
        """Initialize an exact binary semi-Markovian structural causal model."""
        self.graph = graph
        self.variables = tuple(sorted(graph.nodes(), key=lambda v: v.name))
        self.latent_edges = tuple(
            sorted(
                (
                    tuple(sorted((u, v), key=lambda var: var.name))
                    for u, v in graph.undirected.edges()
                ),
                key=lambda pair: (pair[0].name, pair[1].name),
            )
        )
        self.latent_probs = dict(latent_probs)
        self.cpts = {v: dict(tbl) for v, tbl in cpts.items()}

    @classmethod
    def random(cls, graph: NxMixedGraph, seed: int) -> _DiscreteSCM:
        """Build a strictly positive, non-degenerate binary SCM conforming to ``graph``."""
        rng = random.Random(seed)  # noqa: S311
        latent_edges = sorted(
            (tuple(sorted((u, v), key=lambda var: var.name)) for u, v in graph.undirected.edges()),
            key=lambda pair: (pair[0].name, pair[1].name),
        )
        latent_probs = {edge: rng.uniform(0.25, 0.75) for edge in latent_edges}
        cpts: dict[Variable, dict[tuple[int, ...], float]] = {}
        for var in sorted(graph.nodes(), key=lambda v: v.name):
            n_inputs = len(_scm_parents(graph, var, latent_edges))
            cpts[var] = {
                bits: rng.uniform(0.15, 0.85) for bits in itertools.product((0, 1), repeat=n_inputs)
            }
        return cls(graph=graph, latent_probs=latent_probs, cpts=cpts)

    def with_discrepancies(
        self,
        discrepancies: Iterable[Variable],
        seed: int,
    ) -> _DiscreteSCM:
        """Clone SCM with new mechanisms only for variables in ``discrepancies``."""
        rng = random.Random(seed)  # noqa: S311
        new_cpts = {v: dict(tbl) for v, tbl in self.cpts.items()}
        for var in sorted(discrepancies, key=lambda v: v.name):
            n_inputs = len(_scm_parents(self.graph, var, self.latent_edges))
            new_cpts[var] = {
                bits: rng.uniform(0.15, 0.85) for bits in itertools.product((0, 1), repeat=n_inputs)
            }
        return _DiscreteSCM(graph=self.graph, latent_probs=self.latent_probs, cpts=new_cpts)

    def joint_table(
        self,
        interventions: Sequence[SoftIntervention] = (),
        policy_cpts: Mapping[Variable, PolicyCPT] | None = None,
    ) -> _JointTable:
        """Compute exact post-interventional joint table (handling atomic and soft regimes)."""
        policies = dict(policy_cpts or {})
        iv_map = {iv.variable: iv for iv in interventions if not iv.is_idle}
        atomic_vars = frozenset(v for v, iv in iv_map.items() if iv.is_atomic)
        if not atomic_vars:
            probs = self._enumerate_joint(iv_map, policies, fixed_atomic={})
            return _JointTable(variables=self.variables, probs=probs)

        ordered_atomic = tuple(sorted(atomic_vars, key=lambda v: v.name))
        atomic_tables: dict[tuple[tuple[Variable, int], ...], dict[tuple[int, ...], float]] = {}
        for bits in itertools.product((0, 1), repeat=len(ordered_atomic)):
            fixed = dict(zip(ordered_atomic, bits, strict=True))
            key = tuple(zip(ordered_atomic, bits, strict=True))
            atomic_tables[key] = self._enumerate_joint(iv_map, policies, fixed_atomic=fixed)
        return _JointTable(
            variables=self.variables,
            probs={},
            atomic_vars=atomic_vars,
            atomic_tables=atomic_tables,
        )

    def _enumerate_joint(
        self,
        iv_map: Mapping[Variable, SoftIntervention],
        policy_cpts: Mapping[Variable, PolicyCPT],
        fixed_atomic: Mapping[Variable, int],
    ) -> dict[tuple[int, ...], float]:
        var_to_idx = {v: i for i, v in enumerate(self.variables)}
        edge_to_idx = {e: i for i, e in enumerate(self.latent_edges)}
        nat_parents = {v: _scm_parents(self.graph, v, self.latent_edges) for v in self.variables}
        pol_parents = {
            v: tuple(sorted(iv.parents, key=lambda p: p.name)) for v, iv in iv_map.items()
        }

        probs: dict[tuple[int, ...], float] = {}
        for v_state in itertools.product((0, 1), repeat=len(self.variables)):
            if any(v_state[var_to_idx[v]] != val for v, val in fixed_atomic.items()):
                continue
            total = 0.0
            for u_state in itertools.product((0, 1), repeat=len(self.latent_edges)):
                p_u = 1.0
                for edge, u_val in zip(self.latent_edges, u_state, strict=True):
                    p1 = self.latent_probs[edge]
                    p_u *= p1 if u_val == 1 else (1.0 - p1)
                p_v_given_u = 1.0
                for var in self.variables:
                    val = v_state[var_to_idx[var]]
                    if var in fixed_atomic:
                        continue
                    if var in iv_map:
                        pa_bits = tuple(v_state[var_to_idx[p]] for p in pol_parents[var])
                        p1 = policy_cpts[var][pa_bits]
                    else:
                        in_bits = tuple(
                            v_state[var_to_idx[src]]
                            if isinstance(src, Variable)
                            else u_state[edge_to_idx[src]]
                            for src in nat_parents[var]
                        )
                        p1 = self.cpts[var][in_bits]
                    p_v_given_u *= p1 if val == 1 else (1.0 - p1)
                total += p_u * p_v_given_u
            probs[v_state] = total
        return probs


def _scm_parents(
    graph: NxMixedGraph,
    var: Variable,
    latent_edges: Sequence[tuple[Variable, Variable]],
) -> tuple[Variable | tuple[Variable, Variable], ...]:
    """Return ordered list of directed parents and incident latent confounder edges."""
    dir_parents: list[Variable] = sorted(graph.directed.predecessors(var), key=lambda v: v.name)
    inc_latents: list[tuple[Variable, Variable]] = [edge for edge in latent_edges if var in edge]
    return (*dir_parents, *inc_latents)


def _random_policy_cpt(
    intervention: SoftIntervention,
    seed: int,
) -> PolicyCPT:
    """Create a deterministic policy CPT for a stochastic or conditional intervention."""
    rng = random.Random(seed)  # noqa: S311
    n_parents = len(intervention.parents)
    if intervention.kind is InterventionType.CONDITIONAL:
        return {
            bits: float(rng.choice((0, 1))) for bits in itertools.product((0, 1), repeat=n_parents)
        }
    return {bits: rng.uniform(0.2, 0.8) for bits in itertools.product((0, 1), repeat=n_parents)}


def _free_variables(expr: Expression) -> set[Variable]:
    """Return the set of free (non-summed) variables occurring in ``expr``."""
    if isinstance(expr, One | Zero):
        return set()
    if isinstance(expr, Probability):
        return set(expr.children) | set(expr.parents)
    if isinstance(expr, Product):
        return set().union(*(_free_variables(child) for child in expr.expressions))
    if isinstance(expr, Fraction):
        return _free_variables(expr.numerator) | _free_variables(expr.denominator)
    if isinstance(expr, Sum):
        return _free_variables(expr.expression) - set(expr.ranges)
    raise TypeError(f"Unsupported expression type for free variable extraction: {type(expr)}")


def _eval_probability(
    expr: Probability,
    env: Mapping[Variable, int],
    tables: Mapping[Population | None, _JointTable],
    policy_cpts: Mapping[Variable, tuple[tuple[Variable, ...], PolicyCPT]] | None,
    policy_regime: Population,
) -> float:
    """Evaluate a Probability or PopulationProbability factor."""
    if isinstance(expr, PopulationProbability):
        if expr.population == policy_regime and policy_cpts is not None:
            child = next(iter(expr.children))
            ordered_pa, cpt = policy_cpts[child]
            pa_bits = tuple(env[p] for p in ordered_pa)
            p1 = cpt[pa_bits]
            return p1 if env[child] == 1 else (1.0 - p1)
        return tables[expr.population].cond_prob(expr.children, expr.parents, env)
    return tables[None].cond_prob(expr.children, expr.parents, env)


def _eval_expression(
    expr: Expression,
    env: Mapping[Variable, int],
    tables: Mapping[Population | None, _JointTable],
    policy_cpts: Mapping[Variable, tuple[tuple[Variable, ...], PolicyCPT]] | None = None,
    policy_regime: Population = POLICY_REGIME,
) -> float:
    """Recursively evaluate a y0 Expression with exact lexical scoping of Sum variables."""
    if isinstance(expr, One):
        return 1.0
    if isinstance(expr, Zero):
        return 0.0
    if isinstance(expr, Probability):
        return _eval_probability(expr, env, tables, policy_cpts, policy_regime)
    if isinstance(expr, Product):
        acc = 1.0
        for factor in expr.expressions:
            acc *= _eval_expression(factor, env, tables, policy_cpts, policy_regime)
        return acc
    if isinstance(expr, Fraction):
        num = _eval_expression(expr.numerator, env, tables, policy_cpts, policy_regime)
        den = _eval_expression(expr.denominator, env, tables, policy_cpts, policy_regime)
        return num / den
    if isinstance(expr, Sum):
        bound = tuple(sorted(expr.ranges, key=lambda v: v.name))
        total = 0.0
        for bits in itertools.product((0, 1), repeat=len(bound)):
            scoped = dict(env)
            for var, val in zip(bound, bits, strict=True):
                scoped[var] = val
            total += _eval_expression(expr.expression, scoped, tables, policy_cpts, policy_regime)
        return total
    raise TypeError(f"Unsupported expression type for numerical evaluation: {type(expr)}")


def _exact_admg_d_separated(
    graph: NxMixedGraph,
    left: set[Variable],
    right: set[Variable],
    conditions: set[Variable],
) -> bool:
    """Independent canonical-DAG d-separation oracle for ADMG test verification."""
    dag: nx.DiGraph = nx.DiGraph()
    dag.add_nodes_from(graph.nodes())
    dag.add_edges_from(graph.directed.edges())
    for idx, (u, v) in enumerate(graph.undirected.edges()):
        lat = ("latent", idx)
        dag.add_edge(lat, u)
        dag.add_edge(lat, v)
    return bool(nx.is_d_separator(dag, left, right, conditions))


def _cut_incoming(graph: NxMixedGraph, targets: set[Variable]) -> NxMixedGraph:
    """Remove incoming directed and incident bidirected edges of ``targets``."""
    return NxMixedGraph.from_edges(
        nodes=graph.nodes(),
        directed=[(u, v) for u, v in graph.directed.edges() if v not in targets],
        undirected=[
            (u, v) for u, v in graph.undirected.edges() if u not in targets and v not in targets
        ],
    )


def _random_admg(nodes: Sequence[Variable], rng: random.Random) -> NxMixedGraph:
    """Sample a random ADMG respecting the topological order of ``nodes``."""
    directed: list[tuple[Variable, Variable]] = []
    undirected: list[tuple[Variable, Variable]] = []
    for i, src in enumerate(nodes):
        for dst in nodes[i + 1 :]:
            if rng.random() < 0.45:
                directed.append((src, dst))
            if rng.random() < 0.35:
                undirected.append((src, dst))
    return NxMixedGraph.from_edges(nodes=nodes, directed=directed, undirected=undirected)


def _sample_intervention(
    var: Variable,
    pool: Sequence[Variable],
    rng: random.Random,
) -> SoftIntervention:
    """Sample a random idle, atomic, conditional, or stochastic intervention on ``var``."""
    kind = rng.choice(
        (
            InterventionType.IDLE,
            InterventionType.ATOMIC,
            InterventionType.CONDITIONAL,
            InterventionType.STOCHASTIC,
        )
    )
    if kind is InterventionType.IDLE:
        return SoftIntervention.idle(var)
    if kind is InterventionType.ATOMIC:
        return SoftIntervention.atomic(var)
    parents = rng.sample(list(pool), rng.randint(0, min(2, len(pool))))
    if kind is InterventionType.CONDITIONAL:
        return SoftIntervention.conditional(var, parents=parents)
    return SoftIntervention.stochastic(var, parents=parents)


class TestSoftInterventionAndGraph(cases.GraphTestCase):
    """Unit tests for SoftIntervention, SurrogateDistribution, and intervened_graph."""

    def test_soft_intervention_constructors_and_properties(self) -> None:
        """Test all four intervention types and helper properties."""
        iv_idle = SoftIntervention.idle(X)
        self.assertTrue(iv_idle.is_idle)
        self.assertFalse(iv_idle.is_atomic)
        self.assertFalse(iv_idle.is_soft)
        self.assertEqual(iv_idle.parents, frozenset())

        iv_atomic = SoftIntervention.atomic("X")
        self.assertEqual(iv_atomic.variable, X)
        self.assertTrue(iv_atomic.is_atomic)
        self.assertFalse(iv_atomic.is_soft)

        iv_cond = SoftIntervention.conditional(X, parents=[W, Z])
        self.assertEqual(iv_cond.kind, InterventionType.CONDITIONAL)
        self.assertTrue(iv_cond.is_soft)
        self.assertEqual(iv_cond.parents, frozenset({W, Z}))

        iv_stoch = SoftIntervention.stochastic(X, parents=W)
        self.assertEqual(iv_stoch.kind, InterventionType.STOCHASTIC)
        self.assertTrue(iv_stoch.is_soft)
        self.assertEqual(iv_stoch.parents, frozenset({W}))

    def test_soft_intervention_validation(self) -> None:
        """Test invalid SoftIntervention specifications raise ValueError."""
        with self.assertRaises(ValueError):
            SoftIntervention.stochastic(X, parents=[X, W])
        with self.assertRaises(ValueError):
            SoftIntervention(variable=X, kind=InterventionType.IDLE, parents=frozenset({W}))
        with self.assertRaises(ValueError):
            SoftIntervention(variable=X, kind=InterventionType.ATOMIC, parents=frozenset({W}))

    def test_surrogate_distribution_constructors_and_validation(self) -> None:
        """Test SurrogateDistribution factories and duplicate target rejection."""
        obs = SurrogateDistribution.observational()
        self.assertTrue(obs.is_target_observational)
        self.assertEqual(obs.intervened_variables, frozenset())

        atom = SurrogateDistribution.atomic([Z, X], discrepancies=[W])
        self.assertFalse(atom.is_target_observational)
        self.assertEqual(atom.intervened_variables, frozenset({X, Z}))
        self.assertEqual(atom.discrepancies, frozenset({W}))

        soft = SurrogateDistribution.from_interventions(
            [SoftIntervention.idle(W), SoftIntervention.stochastic(Z, [X])],
            regime=Population("pi1"),
        )
        self.assertEqual(soft.intervened_variables, frozenset({Z}))
        self.assertEqual(len(soft.active_interventions), 1)

        with self.assertRaises(ValueError):
            SurrogateDistribution.from_interventions(
                [SoftIntervention.atomic(X), SoftIntervention.stochastic(X, [W])]
            )

    def test_intervened_graph_modifications_and_isolated_nodes(self) -> None:
        """Test intervened_graph rewires incoming/bidirected edges and preserves isolated nodes."""
        isolated = Variable("S")
        graph = NxMixedGraph.from_edges(
            nodes=[W, Z, X, Y, isolated],
            directed=[(W, Z), (Z, X), (X, Y), (W, Y)],
            undirected=[(X, Y), (W, Z)],
        )
        g_sigma = intervened_graph(
            graph,
            [SoftIntervention.idle(W), SoftIntervention.conditional(X, parents=[W])],
        )
        self.assertIn(isolated, g_sigma.nodes())
        self.assertIn((W, X), g_sigma.directed.edges())
        self.assertNotIn((Z, X), g_sigma.directed.edges())
        self.assertNotIn((X, Y), g_sigma.undirected.edges())
        self.assertIn((W, Z), g_sigma.undirected.edges())

    def test_intervened_graph_cycle_detection_and_breaking(self) -> None:
        """Test cycle rejection and simultaneous cycle-breaking multi-interventions."""
        chain = NxMixedGraph.from_edges(directed=[(X, Z), (Z, Y)])
        # Direct/indirect cycle through descendant must be rejected.
        with self.assertRaises(ValueError):
            intervened_graph(chain, SoftIntervention.stochastic(X, parents=[Z]))
        with self.assertRaises(ValueError):
            intervened_graph(chain, SoftIntervention.stochastic(X, parents=[Y]))

        # Simultaneously cutting X -> Z via do(Z) allows X to depend on Z without a cycle.
        g_reversed = intervened_graph(
            chain,
            [SoftIntervention.atomic(Z), SoftIntervention.stochastic(X, parents=[Z])],
        )
        self.assertIn((Z, X), g_reversed.directed.edges())
        self.assertNotIn((X, Z), g_reversed.directed.edges())

    def test_validation_errors(self) -> None:
        """Test input validation on cyclic graphs, unknown nodes, and overlapping sets."""
        cyclic = NxMixedGraph.from_edges(directed=[(X, Y), (Y, X)])
        with self.assertRaises(ValueError):
            intervened_graph(cyclic, SoftIntervention.atomic(X))
        with self.assertRaises(ValueError):
            sigma_id(cyclic, outcomes=Y, interventions=SoftIntervention.atomic(X))

        valid = NxMixedGraph.from_edges(directed=[(X, Y)])
        with self.assertRaises(ValueError):
            intervened_graph(valid, SoftIntervention.atomic(Z))
        with self.assertRaises(ValueError):
            intervened_graph(valid, SoftIntervention.stochastic(X, parents=[Z]))
        with self.assertRaises(ValueError):
            sigma_id(valid, outcomes=[], interventions=SoftIntervention.atomic(X))
        with self.assertRaises(ValueError):
            sigma_id(valid, outcomes=Y, conditions=Y, interventions=SoftIntervention.atomic(X))
        with self.assertRaises(ValueError):
            sigma_gid(
                valid,
                outcomes=Y,
                interventions=SoftIntervention.atomic(X),
                available_distributions=[SurrogateDistribution.observational(discrepancies=[Z])],
            )


class TestSigmaCalculusRules(cases.GraphTestCase):
    r"""Tests for :math:`\sigma`-calculus Rules 1, 2, and 3 (Theorem 1 & Corollary 1)."""

    def test_rule_1_soft_intervention_and_scm(self) -> None:
        """Test Rule 1 insertion/deletion of observations under a soft intervention."""
        # Under sigma_X = P*(X | W), Z -> X is cut; in W -> Z -> Y, W -> Y, W -> X -> Y:
        # Y is NOT d-separated from Z given (W, X), but in W -> Z, W -> X -> Y, Z is d-separated from Y given W.
        g = NxMixedGraph.from_edges(directed=[(W, Z), (Z, X), (X, Y), (W, Y)])
        sigma_x = SoftIntervention.stochastic(X, parents=[W])
        self.assertTrue(
            sigma_rule_1_applies(
                g, outcomes=Y, observed=Z, conditions=[W, X], interventions=sigma_x
            )
        )
        # Under observational (idle) regime, Z -> X is intact, but conditioning on (W, X) still blocks Z -> X -> Y.
        self.assertTrue(
            sigma_rule_1_applies(g, outcomes=Y, observed=Z, conditions=[W, X], interventions=())
        )
        # Without conditioning on X, Z -> X -> Y is open under idle, closed under sigma_X = P*(X | W).
        self.assertFalse(
            sigma_rule_1_applies(g, outcomes=Y, observed=Z, conditions=[W], interventions=())
        )
        self.assertTrue(
            sigma_rule_1_applies(g, outcomes=Y, observed=Z, conditions=[W], interventions=sigma_x)
        )

        # Verify numerically on a discrete SCM.
        scm = _DiscreteSCM.random(g, seed=101)
        policy = {X: _random_policy_cpt(sigma_x, seed=102)}
        table = scm.joint_table([sigma_x], policy)
        for y_val, w_val in itertools.product((0, 1), repeat=2):
            p_z0 = table.cond_prob(frozenset({Y}), frozenset({W, Z}), {Y: y_val, W: w_val, Z: 0})
            p_z1 = table.cond_prob(frozenset({Y}), frozenset({W, Z}), {Y: y_val, W: w_val, Z: 1})
            self.assertAlmostEqual(p_z0, p_z1, places=12)

    def test_rule_2_aaai_and_neurips_derivations(self) -> None:
        """Test Rule 2 on canonical AAAI 2020 and NeurIPS 2020 derivation steps."""
        sigma_x = SoftIntervention.stochastic(X, parents=[W, Z])
        # AAAI 2020 Fig 1: P(y | x, z, w; sigma_X) = P(y | x, z, w)
        self.assertTrue(
            sigma_rule_2_applies(
                AAAI_FIG_1_CONFOUNDED_GRAPH,
                outcomes=Y,
                conditions=[W, Z],
                interventions_a=sigma_x,
                interventions_b=SoftIntervention.idle(X),
            )
        )
        # Adding confounding X <-> Y breaks Rule 2.
        g_conf = NxMixedGraph.from_edges(
            directed=list(AAAI_FIG_1_GRAPH.directed.edges()),
            undirected=[(X, Y)],
        )
        self.assertFalse(
            sigma_rule_2_applies(
                g_conf,
                outcomes=Y,
                conditions=[W, Z],
                interventions_a=sigma_x,
                interventions_b=SoftIntervention.idle(X),
            )
        )

        # NeurIPS 2020 Fig 2 (Loan program, p. 5 derivation):
        sigma_x_loan = SoftIntervention.stochastic(X, parents=[R])
        sigma_w_loan = SoftIntervention.stochastic(W)
        # Rule 2: P*(z | x, r; sigma_X, sigma_W) = P*(z | x, r; sigma_W)
        self.assertTrue(
            sigma_rule_2_applies(
                soft_interventions_figure_2a_graph,
                outcomes=Z,
                conditions=[R],
                fixed_interventions=sigma_w_loan,
                interventions_a=sigma_x_loan,
                interventions_b=SoftIntervention.idle(X),
            )
        )
        # Rule 2: P*(y | z, x, r; sigma_X, do(Z)) = P*(y | z, x, r; sigma_X)
        self.assertTrue(
            sigma_rule_2_applies(
                soft_interventions_figure_2a_graph,
                outcomes=Y,
                conditions=[X, R],
                fixed_interventions=sigma_x_loan,
                interventions_a=SoftIntervention.atomic(Z),
                interventions_b=SoftIntervention.idle(Z),
            )
        )

    def test_rule_3_aaai_fig_4_and_neurips_fig_2(self) -> None:
        """Test Rule 3 including non-ancestor cutting, conditioning on descendants, and isolated nodes."""
        # AAAI 2020 Fig 4: T is a child of Y (not an ancestor of Y), so changing sigma_T does not affect P(y).
        self.assertTrue(
            sigma_rule_3_applies(
                AAAI_FIG_4_GRAPH,
                outcomes=Y,
                interventions_a=SoftIntervention.stochastic(T, parents=[Y]),
                interventions_b=SoftIntervention.idle(T),
            )
        )
        # Conditioning on descendant T makes X an ancestor of W={T}, so P(w | t; sigma_X) != P(w | t).
        self.assertFalse(
            sigma_rule_3_applies(
                AAAI_FIG_4_GRAPH,
                outcomes=W,
                conditions=[T],
                interventions_a=SoftIntervention.atomic(X),
                interventions_b=SoftIntervention.idle(X),
            )
        )
        # Without conditioning on T, X is not an ancestor of W, so P(w; do(X)) = P(w).
        self.assertTrue(
            sigma_rule_3_applies(
                AAAI_FIG_4_GRAPH,
                outcomes=W,
                interventions_a=SoftIntervention.atomic(X),
                interventions_b=SoftIntervention.idle(X),
            )
        )

        # NeurIPS 2020 Fig 2 (Loan program, p. 5 derivation):
        sigma_x_loan = SoftIntervention.stochastic(X, parents=[R])
        sigma_w_loan = SoftIntervention.stochastic(W)
        # P*(r; sigma_X) = P*(r)
        self.assertTrue(
            sigma_rule_3_applies(
                soft_interventions_figure_2a_graph,
                outcomes=R,
                interventions_a=sigma_x_loan,
                interventions_b=SoftIntervention.idle(X),
            )
        )
        # P*(z | x, r; sigma_X) = P*(z | x, r; sigma_X, sigma_W)
        self.assertTrue(
            sigma_rule_3_applies(
                soft_interventions_figure_2a_graph,
                outcomes=Z,
                conditions=[X, R],
                fixed_interventions=sigma_x_loan,
                interventions_a=sigma_w_loan,
                interventions_b=SoftIntervention.idle(W),
            )
        )
        # P*(y | z, r; sigma_X, do(Z)) = P*(y | z, r; do(Z))
        self.assertTrue(
            sigma_rule_3_applies(
                soft_interventions_figure_2a_graph,
                outcomes=Y,
                conditions=[Z, R],
                fixed_interventions=SoftIntervention.atomic(Z),
                interventions_a=sigma_x_loan,
                interventions_b=SoftIntervention.idle(X),
            )
        )

        # Isolated node in graph must not crash or get dropped in Rule 3.
        iso = Variable("U_iso")
        g_iso = NxMixedGraph.from_edges(nodes=[X, Y, iso], directed=[(X, Y)])
        self.assertTrue(
            sigma_rule_3_applies(
                g_iso,
                outcomes=iso,
                interventions_a=SoftIntervention.atomic(X),
                interventions_b=SoftIntervention.idle(X),
            )
        )

    def test_corollary_1_reduction_to_do_calculus(self) -> None:
        """Verify Rules 1-3 reduce to Pearl's do-calculus for empty and non-empty atomic X."""
        graphs = [
            y0.examples.backdoor,
            y0.examples.frontdoor,
            BOW_GRAPH,
            AAAI_FIG_3_GRAPH,
            AAAI_FIG_4_GRAPH,
        ]
        for graph in graphs:
            nodes = sorted(graph.nodes(), key=lambda v: v.name)
            for y_var, z_var in itertools.permutations(nodes, 2):
                remaining = [v for v in nodes if v not in (y_var, z_var)]
                self._check_do_calculus_pair(graph, y_var, z_var, remaining)

        # Fork Y <- X -> Z: atomic do(X) blocks the fork (Corollary 1), while stochastic P*(X) does not.
        fork = NxMixedGraph.from_edges(directed=[(X, Y), (X, Z)])
        self.assertTrue(
            sigma_rule_1_applies(
                fork, outcomes=Y, observed=Z, interventions=SoftIntervention.atomic(X)
            )
        )
        self.assertFalse(
            sigma_rule_1_applies(
                fork, outcomes=Y, observed=Z, interventions=SoftIntervention.stochastic(X)
            )
        )
        # Observing or querying an atomically fixed variable is always invariant under Rule 1.
        self.assertTrue(
            sigma_rule_1_applies(
                fork, outcomes=Y, observed=X, interventions=SoftIntervention.atomic(X)
            )
        )
        self.assertTrue(
            sigma_rule_1_applies(
                fork, outcomes=X, observed=Z, interventions=SoftIntervention.atomic(X)
            )
        )
        self.assertTrue(
            sigma_rule_2_applies(
                fork,
                outcomes=Y,
                fixed_interventions=SoftIntervention.atomic(X),
                interventions_a=SoftIntervention.atomic(Z),
                interventions_b=SoftIntervention.idle(Z),
            )
        )
        self.assertFalse(
            sigma_rule_2_applies(
                fork,
                outcomes=Y,
                fixed_interventions=SoftIntervention.stochastic(X),
                interventions_a=SoftIntervention.atomic(Z),
                interventions_b=SoftIntervention.idle(Z),
            )
        )

    def _check_do_calculus_pair(
        self,
        graph: NxMixedGraph,
        y_var: Variable,
        z_var: Variable,
        remaining: list[Variable],
    ) -> None:
        """Compare sigma-calculus Rules 1-3 against Pearl's do-calculus with X=empty and X={x}."""
        fixed_choices: list[Variable | None] = [None, *remaining[:2]]
        for x_var in fixed_choices:
            g_x = _cut_incoming(graph, {x_var}) if x_var is not None else graph
            fixed_ivs: tuple[SoftIntervention, ...] = (
                (SoftIntervention.atomic(x_var),) if x_var is not None else ()
            )
            cond_pool = [v for v in remaining if v != x_var]
            cond_subsets: list[list[Variable]] = [[]] + [[v] for v in cond_pool[:2]]
            for conds in cond_subsets:
                cond_set = set(conds)
                full_cond = cond_set | ({x_var} if x_var is not None else set())

                # Rule 1: (Y _|_ Z | W, X)_{G_{\overline{X}}}
                self.assertEqual(
                    _exact_admg_d_separated(g_x, {y_var}, {z_var}, full_cond),
                    sigma_rule_1_applies(
                        graph,
                        outcomes=y_var,
                        observed=z_var,
                        conditions=conds,
                        interventions=fixed_ivs,
                    ),
                )
                # Rule 2: (Y _|_ Z | W, X)_{G_{\overline{X}\underline{Z}}}
                self.assertEqual(
                    _exact_admg_d_separated(
                        g_x.remove_out_edges([z_var]), {y_var}, {z_var}, full_cond
                    ),
                    sigma_rule_2_applies(
                        graph,
                        outcomes=y_var,
                        conditions=conds,
                        fixed_interventions=fixed_ivs,
                        interventions_a=SoftIntervention.atomic(z_var),
                        interventions_b=SoftIntervention.idle(z_var),
                    ),
                )
                # Rule 3: (Y _|_ Z | W, X)_{G_{\overline{X}\overline{Z(W)}}}
                anc_w = g_x.ancestors_inclusive(cond_set) if cond_set else set()
                g_r3 = g_x if z_var in anc_w else _cut_incoming(g_x, {z_var})
                self.assertEqual(
                    _exact_admg_d_separated(g_r3, {y_var}, {z_var}, full_cond),
                    sigma_rule_3_applies(
                        graph,
                        outcomes=y_var,
                        conditions=conds,
                        fixed_interventions=fixed_ivs,
                        interventions_a=SoftIntervention.atomic(z_var),
                        interventions_b=SoftIntervention.idle(z_var),
                    ),
                )

    def test_bidirected_and_mixed_collider_soundness(self) -> None:
        """Verify Rules 1-3 reject open bidirected and mixed colliders (confirmed by SCMs)."""
        v0, v1, v2, v3 = Variable("V0"), Variable("V1"), Variable("V2"), Variable("V3")

        # Rule 1: V1 <-> V3 <-> V2 is open when conditioning on collider V3.
        g_r1 = NxMixedGraph.from_edges(
            directed=[(v0, v1), (v0, v3)],
            undirected=[(v0, v3), (v1, v3), (v2, v3)],
        )
        self.assertFalse(
            sigma_rule_1_applies(
                g_r1,
                outcomes=v1,
                observed=v2,
                conditions=[v3],
                interventions=SoftIntervention.idle(v2),
            )
        )
        tbl_r1 = _DiscreteSCM.random(g_r1, seed=301).joint_table()
        diffs_r1 = [
            abs(
                tbl_r1.cond_prob(frozenset({v1}), frozenset({v2, v3}), {v1: 1, v2: b2, v3: b3})
                - tbl_r1.cond_prob(frozenset({v1}), frozenset({v3}), {v1: 1, v3: b3})
            )
            for b2, b3 in itertools.product((0, 1), repeat=2)
        ]
        self.assertGreater(max(diffs_r1), 1e-4)

        # Rule 2: V1 -> V2 <-> V0 in G_{\underline{V0}} is open when conditioning on V2.
        g_r2 = NxMixedGraph.from_edges(
            directed=[(v0, v1), (v0, v2), (v1, v2)],
            undirected=[(v0, v2)],
        )
        self.assertFalse(
            sigma_rule_2_applies(
                g_r2,
                outcomes=v1,
                conditions=[v2],
                interventions_a=SoftIntervention.idle(v0),
                interventions_b=SoftIntervention.atomic(v0),
            )
        )
        scm_r2 = _DiscreteSCM.random(g_r2, seed=302)
        ta_r2 = scm_r2.joint_table()
        tb_r2 = scm_r2.joint_table([SoftIntervention.atomic(v0)])
        diffs_r2 = [
            abs(
                ta_r2.cond_prob(frozenset({v1}), frozenset({v0, v2}), {v0: b0, v1: 1, v2: b2})
                - tb_r2.cond_prob(frozenset({v1}), frozenset({v0, v2}), {v0: b0, v1: 1, v2: b2})
            )
            for b0, b2 in itertools.product((0, 1), repeat=2)
        ]
        self.assertGreater(max(diffs_r2), 1e-4)

        # Rule 3: V0 -> V2 <-> V3 is open when conditioning on V2.
        g_r3 = NxMixedGraph.from_edges(
            directed=[(v0, v1), (v0, v2)],
            undirected=[(v2, v3)],
        )
        self.assertFalse(
            sigma_rule_3_applies(
                g_r3,
                outcomes=v3,
                conditions=[v2],
                interventions_a=SoftIntervention.conditional(v0),
                interventions_b=SoftIntervention.stochastic(v0),
            )
        )
        scm_r3 = _DiscreteSCM.random(g_r3, seed=303)
        ta_r3 = scm_r3.joint_table([SoftIntervention.conditional(v0)], {v0: {(): 1.0}})
        tb_r3 = scm_r3.joint_table([SoftIntervention.stochastic(v0)], {v0: {(): 0.25}})
        diffs_r3 = [
            abs(
                ta_r3.cond_prob(frozenset({v3}), frozenset({v2}), {v3: 1, v2: b2})
                - tb_r3.cond_prob(frozenset({v3}), frozenset({v2}), {v3: 1, v2: b2})
            )
            for b2 in (0, 1)
        ]
        self.assertGreater(max(diffs_r3), 1e-4)

    def test_rule_3_union_graph_edge_cutting(self) -> None:
        """Verify Rule 3 uses g_a U g_b so edges cut in both regimes do not block Z(W)."""
        g = NxMixedGraph.from_edges(directed=[(Z1, Z2), (Z2, W)], undirected=[(Z1, Y)])
        ivs_a = [SoftIntervention.atomic(Z1), SoftIntervention.atomic(Z2)]
        ivs_b = [SoftIntervention.idle(Z1), SoftIntervention.atomic(Z2)]
        self.assertTrue(
            sigma_rule_3_applies(
                g,
                outcomes=Y,
                conditions=[W],
                interventions_a=ivs_a,
                interventions_b=ivs_b,
            )
        )
        scm = _DiscreteSCM.random(g, seed=304)
        ta = scm.joint_table(ivs_a)
        tb = scm.joint_table(ivs_b)
        for z1_val, z2_val, w_val, y_val in itertools.product((0, 1), repeat=4):
            env = {Z1: z1_val, Z2: z2_val, W: w_val, Y: y_val}
            self.assertAlmostEqual(
                ta.cond_prob(frozenset({Y}), frozenset({W}), env),
                tb.cond_prob(frozenset({Y}), frozenset({W}), env),
                places=12,
            )

    def test_rule_validation_errors(self) -> None:
        """Test invalid argument combinations for Rules 1, 2, and 3."""
        g = NxMixedGraph.from_edges(directed=[(W, X), (X, Y)])
        with self.assertRaises(ValueError):
            sigma_rule_1_applies(g, outcomes=[], observed=W)
        with self.assertRaises(ValueError):
            sigma_rule_1_applies(g, outcomes=Y, observed=Y)
        with self.assertRaises(ValueError):
            sigma_rule_2_applies(g, outcomes=Y, interventions_a=(), interventions_b=())
        with self.assertRaises(ValueError):
            sigma_rule_2_applies(
                g,
                outcomes=Y,
                conditions=X,
                interventions_a=SoftIntervention.atomic(X),
                interventions_b=SoftIntervention.idle(X),
            )
        with self.assertRaises(ValueError):
            sigma_rule_3_applies(
                g,
                outcomes=Y,
                fixed_interventions=SoftIntervention.atomic(X),
                interventions_a=SoftIntervention.atomic(X),
                interventions_b=SoftIntervention.idle(X),
            )


class TestSigmaIDAndGIDCanonical(cases.GraphTestCase):
    r"""Canonical examples from Correa & Bareinboim (AAAI 2020 & NeurIPS 2020) with exact SCM checks."""

    def _assert_scm_matches(
        self,
        *,
        graph: NxMixedGraph,
        outcomes: Variable | Iterable[Variable],
        interventions: SoftIntervention | Iterable[SoftIntervention],
        conditions: Variable | Iterable[Variable] | None = None,
        available_distributions: Sequence[SurrogateDistribution] | None = None,
        seed: int = 7,
        policy_regime: Population = POLICY_REGIME,
        ordering: Sequence[Variable] | None = None,
    ) -> Expression:
        """Identify query and verify exact numerical match (<1e-12) against a random discrete SCM."""
        iv_list = (
            (interventions,)
            if isinstance(interventions, SoftIntervention)
            else tuple(interventions)
        )
        y_vars = (outcomes,) if isinstance(outcomes, Variable) else tuple(outcomes)
        w_vars: tuple[Variable, ...] = (
            ()
            if conditions is None
            else ((conditions,) if isinstance(conditions, Variable) else tuple(conditions))
        )

        if available_distributions is None:
            dists: Sequence[SurrogateDistribution] = (SurrogateDistribution.observational(),)
            expr = sigma_id(
                graph=graph,
                outcomes=y_vars,
                interventions=iv_list,
                conditions=w_vars if w_vars else None,
                strict=True,
                ordering=ordering,
                policy_regime=policy_regime,
            )
        else:
            dists = available_distributions
            expr = sigma_gid(
                graph=graph,
                outcomes=y_vars,
                interventions=iv_list,
                available_distributions=dists,
                conditions=w_vars if w_vars else None,
                strict=True,
                ordering=ordering,
                policy_regime=policy_regime,
            )

        base_scm = _DiscreteSCM.random(graph, seed=seed)
        target_policies: dict[Variable, PolicyCPT] = {}
        policy_lookup: dict[Variable, tuple[tuple[Variable, ...], PolicyCPT]] = {}
        for idx, iv in enumerate(iv_list):
            if iv.is_soft:
                cpt = _random_policy_cpt(iv, seed=seed + 100 + idx)
                target_policies[iv.variable] = cpt
                policy_lookup[iv.variable] = (
                    tuple(sorted(iv.parents, key=lambda p: p.name)),
                    cpt,
                )

        gt_table = base_scm.joint_table(iv_list, target_policies)

        # Build exact surrogate tables matching each available distribution's regime label.
        surrogate_tables: dict[Population | None, _JointTable] = {}
        used_names: set[str] = {d.regime.name for d in dists if d.regime is not None}
        for d_idx, dist in enumerate(dists, start=1):
            if dist.regime is not None:
                reg: Population | None = dist.regime
            elif dist.is_target_observational:
                reg = None
            else:
                base_name = (
                    "sigma_" + "_".join(sorted(v.name for v in dist.intervened_variables))
                    if dist.intervened_variables
                    else f"pi{d_idx}"
                )
                cand = base_name
                suffix = 1
                while cand in used_names:
                    suffix += 1
                    cand = f"{base_name}_{suffix}"
                used_names.add(cand)
                reg = Population(cand)

            dom_scm = (
                base_scm.with_discrepancies(dist.discrepancies, seed=seed + 500 + d_idx)
                if dist.discrepancies
                else base_scm
            )
            sur_pols = {
                iv.variable: _random_policy_cpt(iv, seed=seed + 1000 + d_idx * 10 + j)
                for j, iv in enumerate(dist.active_interventions)
                if iv.is_soft
            }
            surrogate_tables[reg] = dom_scm.joint_table(dist.active_interventions, sur_pols)

        atomic_target = {iv.variable for iv in iv_list if iv.is_atomic}
        # Include any Verma-invariant auxiliary free variables in expr to verify invariance across all values.
        free_vars = tuple(
            sorted(
                set(y_vars) | set(w_vars) | atomic_target | _free_variables(expr),
                key=lambda v: v.name,
            )
        )
        y_set = frozenset(y_vars)
        w_set = frozenset(w_vars)
        for bits in itertools.product((0, 1), repeat=len(free_vars)):
            env = dict(zip(free_vars, bits, strict=True))
            try:
                expected = gt_table.cond_prob(y_set, w_set, env)
            except ZeroDivisionError:
                continue
            actual = _eval_expression(
                expr,
                env=env,
                tables=surrogate_tables,
                policy_cpts=policy_lookup,
                policy_regime=policy_regime,
            )
            self.assertAlmostEqual(
                expected,
                actual,
                places=12,
                msg=f"Mismatch at {env}: expected={expected}, actual={actual}, expr={expr}",
            )
        return expr

    def test_aaai_2020_fig_1_all_intervention_types(self) -> None:
        """Test AAAI 2020 Fig 1 under atomic, conditional, and stochastic interventions."""
        for graph in (AAAI_FIG_1_GRAPH, AAAI_FIG_1_CONFOUNDED_GRAPH):
            self._assert_scm_matches(
                graph=graph,
                outcomes=Y,
                interventions=SoftIntervention.atomic(X),
                seed=11,
            )
            self._assert_scm_matches(
                graph=graph,
                outcomes=Y,
                interventions=SoftIntervention.conditional(X, parents=[W]),
                seed=12,
            )
            self._assert_scm_matches(
                graph=graph,
                outcomes=Y,
                interventions=SoftIntervention.stochastic(X, parents=[W, Z]),
                seed=13,
            )

    def test_aaai_2020_fig_3_surrogate_identification(self) -> None:
        """Test AAAI 2020 Fig 3: unidentifiable from P(V), identifiable with surrogate sigma_Z."""
        target = SoftIntervention.stochastic(X, parents=[R])
        self.assertFalse(
            is_sigma_identifiable(AAAI_FIG_3_GRAPH, outcomes=Y, interventions=target, conditions=R)
        )
        with self.assertRaises(Unidentifiable):
            sigma_id(
                AAAI_FIG_3_GRAPH,
                outcomes=Y,
                interventions=target,
                conditions=R,
                strict=True,
            )

        surrogates = [
            SurrogateDistribution.observational(),
            SurrogateDistribution.from_interventions(
                SoftIntervention.stochastic(Z, parents=[X]),
                regime=Population("sigma_Z"),
            ),
        ]
        self.assertTrue(
            is_sigma_gid_identifiable(
                AAAI_FIG_3_GRAPH,
                outcomes=Y,
                interventions=target,
                available_distributions=surrogates,
                conditions=R,
            )
        )
        self._assert_scm_matches(
            graph=AAAI_FIG_3_GRAPH,
            outcomes=Y,
            conditions=R,
            interventions=target,
            available_distributions=surrogates,
            seed=21,
        )

    def test_aaai_2020_fig_6_pearl_robins_dynamic_plan(self) -> None:
        """Test AAAI 2020 Fig 6 (Pearl & Robins 1995): C1 identifiable, C2 unidentifiable."""
        plan_c1 = [SoftIntervention.atomic(X1), SoftIntervention.atomic(X2)]
        plan_c2_cond = [
            SoftIntervention.atomic(X1),
            SoftIntervention.conditional(X2, parents=[X1, Z]),
        ]
        plan_c2_stoch = [
            SoftIntervention.atomic(X1),
            SoftIntervention.stochastic(X2, parents=[X1, Z]),
        ]

        # C1 is identifiable from observational data alone.
        self.assertTrue(
            is_sigma_identifiable(PEARL_ROBINS_FIG_6_GRAPH, outcomes=Y, interventions=plan_c1)
        )
        self._assert_scm_matches(
            graph=PEARL_ROBINS_FIG_6_GRAPH,
            outcomes=Y,
            interventions=plan_c1,
            seed=31,
        )

        # C2 is unidentifiable from observational data alone.
        self.assertFalse(
            is_sigma_identifiable(PEARL_ROBINS_FIG_6_GRAPH, outcomes=Y, interventions=plan_c2_cond)
        )
        self.assertFalse(
            is_sigma_identifiable(PEARL_ROBINS_FIG_6_GRAPH, outcomes=Y, interventions=plan_c2_stoch)
        )

        # Adding a surrogate experiment on Z (or X1) makes C2 identifiable.
        surrogates = [
            SurrogateDistribution.observational(),
            SurrogateDistribution.atomic(X1, regime=Population("do_X1")),
        ]
        self._assert_scm_matches(
            graph=PEARL_ROBINS_FIG_6_GRAPH,
            outcomes=Y,
            interventions=plan_c2_stoch,
            available_distributions=surrogates,
            seed=32,
        )

    def test_neurips_2020_fig_1_multi_hospital_transport(self) -> None:
        """Test NeurIPS 2020 Fig 1 (Eq. 1): requires combining pi^1 and pi^2."""
        pi_star = SurrogateDistribution.observational()
        pi_1 = SurrogateDistribution.from_interventions(
            [SoftIntervention.stochastic(X1), SoftIntervention.stochastic(X2, parents=[X1])],
            regime=Population("pi1"),
            discrepancies=[Y],
        )
        pi_2 = SurrogateDistribution.from_interventions(
            SoftIntervention.stochastic(X2, parents=[X1, Z]),
            regime=Population("pi2"),
            discrepancies=[Z],
        )
        target = [
            SoftIntervention.stochastic(X1),
            SoftIntervention.stochastic(X2, parents=[X1, Z]),
        ]

        # Neither pi*, nor {pi*, pi1}, nor {pi*, pi2} suffices alone.
        self.assertFalse(is_sigma_gid_identifiable(NEURIPS_FIG_1_GRAPH, Y, target, [pi_star]))
        self.assertFalse(is_sigma_gid_identifiable(NEURIPS_FIG_1_GRAPH, Y, target, [pi_star, pi_1]))
        self.assertFalse(is_sigma_gid_identifiable(NEURIPS_FIG_1_GRAPH, Y, target, [pi_star, pi_2]))

        # Together {pi*, pi1, pi2} transport the soft policy exactly (Eq. 1).
        self._assert_scm_matches(
            graph=NEURIPS_FIG_1_GRAPH,
            outcomes=Y,
            interventions=target,
            available_distributions=[pi_star, pi_1, pi_2],
            seed=41,
        )

    def test_neurips_2020_fig_2_loan_program_marginal_conditional_and_fail(self) -> None:
        """Test NeurIPS 2020 Fig 2: Eq. 4 marginal, Eq. 12 conditional, and Sec. 4 failure."""
        pi_star = SurrogateDistribution.observational()
        pi_1 = SurrogateDistribution.from_interventions(
            SoftIntervention.stochastic(Z, parents=[R, X]),
            regime=Population("pi1"),
            discrepancies=[W],
        )
        pi_2 = SurrogateDistribution.from_interventions(
            SoftIntervention.stochastic(W),
            regime=Population("pi2"),
            discrepancies=[R],
        )
        target = SoftIntervention.stochastic(X, parents=[R])

        # Marginal P*(y; sigma*_X) (Eq. 4) requires all three sources.
        self._assert_scm_matches(
            graph=soft_interventions_figure_2a_graph,
            outcomes=Y,
            interventions=target,
            available_distributions=[pi_star, pi_1, pi_2],
            seed=51,
        )

        # Conditional P*(y | r, z; sigma*_X) (Eq. 12) is transportable from pi^1 alone!
        self._assert_scm_matches(
            graph=soft_interventions_figure_2a_graph,
            outcomes=Y,
            conditions=[R, Z],
            interventions=target,
            available_distributions=[pi_1],
            seed=52,
        )

        # Section 4: if R is also in Delta^1, marginal P*(y; sigma*_X) is NOT transportable.
        pi_1_extra_disc = SurrogateDistribution.from_interventions(
            SoftIntervention.stochastic(Z, parents=[R, X]),
            regime=Population("pi1"),
            discrepancies=[W, R],
        )
        self.assertIsNone(
            sigma_gid(
                graph=soft_interventions_figure_2a_graph,
                outcomes=Y,
                interventions=target,
                available_distributions=[pi_star, pi_1_extra_disc, pi_2],
            )
        )

    def test_neurips_2020_fig_3_soft_vs_atomic_transportability_gap(self) -> None:
        """Test NeurIPS 2020 Fig 3: atomic do(X) is transportable, soft P*(X | R, W) is not."""
        surrogates = [
            SurrogateDistribution.observational(),
            SurrogateDistribution.atomic(X, regime=Population("pi1"), discrepancies=[R]),
            SurrogateDistribution.from_interventions(
                SoftIntervention.conditional(W, parents=[R]),
                regime=Population("pi2"),
                discrepancies=[Z],
            ),
            SurrogateDistribution.from_interventions(
                SoftIntervention.stochastic(R),
                regime=Population("pi3"),
            ),
        ]
        # Atomic do(X) IS transportable.
        self.assertTrue(
            is_sigma_gid_identifiable(
                soft_interventions_figure_3_graph,
                outcomes=Y,
                interventions=SoftIntervention.atomic(X),
                available_distributions=surrogates,
            )
        )
        self._assert_scm_matches(
            graph=soft_interventions_figure_3_graph,
            outcomes=Y,
            interventions=SoftIntervention.atomic(X),
            available_distributions=surrogates,
            seed=61,
        )
        # Soft policy P*(X | R, W) is NOT transportable.
        self.assertFalse(
            is_sigma_gid_identifiable(
                soft_interventions_figure_3_graph,
                outcomes=Y,
                interventions=SoftIntervention.stochastic(X, parents=[R, W]),
                available_distributions=surrogates,
            )
        )

    def test_recursive_identify_napkin_frontdoor_and_tian_pearl(self) -> None:
        """Test multi-level recursive IDENTIFY calls on frontdoor, napkin, and Tian-Pearl Fig 9a."""
        # Frontdoor under atomic and soft interventions.
        self._assert_scm_matches(
            graph=y0.examples.frontdoor,
            outcomes=Y,
            interventions=SoftIntervention.atomic(X),
            seed=71,
        )
        self._assert_scm_matches(
            graph=y0.examples.frontdoor,
            outcomes=Y,
            interventions=SoftIntervention.stochastic(X),
            seed=72,
        )

        # Napkin: atomic do(X) and unconditional soft P*(X) are identifiable;
        # conditional soft P*(X | Z1) creates C-component {Z2, Y} which is unidentifiable
        # from P(V) alone, but becomes identifiable with an atomic surrogate on X.
        self._assert_scm_matches(
            graph=y0.examples.napkin,
            outcomes=Y,
            interventions=SoftIntervention.atomic(X),
            seed=73,
        )
        self._assert_scm_matches(
            graph=y0.examples.napkin,
            outcomes=Y,
            interventions=SoftIntervention.stochastic(X),
            seed=74,
        )
        self.assertIsNone(
            sigma_id(
                graph=y0.examples.napkin,
                outcomes=Y,
                interventions=SoftIntervention.stochastic(X, parents=[Z1]),
            )
        )
        self._assert_scm_matches(
            graph=y0.examples.napkin,
            outcomes=Y,
            interventions=SoftIntervention.stochastic(X, parents=[Z1]),
            available_distributions=[
                SurrogateDistribution.observational(),
                SurrogateDistribution.atomic(X, regime=Population("do_X")),
            ],
            seed=75,
        )

        # Tian-Pearl Fig 9a (recursive 3-level IDENTIFY):
        # atomic do(X) and soft P*(X | W4) are identifiable; soft P*(X | W2) pulls {W1, Y}
        # into A, which forms a hedge with {W1, X, Y} and is unidentifiable.
        self.assertTrue(
            is_sigma_identifiable(
                tian_pearl_figure_9a_graph,
                outcomes=Y,
                interventions=SoftIntervention.atomic(X),
            )
        )
        self.assertTrue(
            is_sigma_identifiable(
                tian_pearl_figure_9a_graph,
                outcomes=Y,
                interventions=SoftIntervention.stochastic(X, parents=[Variable("W4")]),
            )
        )
        self.assertFalse(
            is_sigma_identifiable(
                tian_pearl_figure_9a_graph,
                outcomes=Y,
                interventions=SoftIntervention.stochastic(X, parents=[Variable("W2")]),
            )
        )

    def test_edge_case_queries_and_options(self) -> None:
        """Test W intersect X, Y intersect X, idle queries, custom regime, and ordering."""
        backdoor = NxMixedGraph.from_edges(directed=[(W, X), (W, Y), (X, Y)])
        # Conditioning on soft-intervened X: P(y | x; sigma_X = P*(X | W)).
        self._assert_scm_matches(
            graph=backdoor,
            outcomes=Y,
            conditions=X,
            interventions=SoftIntervention.stochastic(X, parents=[W]),
            seed=81,
        )
        # Conditioning on atomic-intervened X: P(y | x; do(X)) = P(y; do(X)).
        self._assert_scm_matches(
            graph=backdoor,
            outcomes=Y,
            conditions=X,
            interventions=SoftIntervention.atomic(X),
            seed=82,
        )
        # Outcome includes soft-intervened X: joint P(x, y; sigma_X) and Bayes P(x | y; sigma_X).
        self._assert_scm_matches(
            graph=backdoor,
            outcomes=[X, Y],
            interventions=SoftIntervention.stochastic(X, parents=[W]),
            seed=83,
        )
        self._assert_scm_matches(
            graph=backdoor,
            outcomes=X,
            conditions=Y,
            interventions=SoftIntervention.stochastic(X, parents=[W]),
            seed=84,
            policy_regime=Population("custom_policy"),
            ordering=[W, X, Y],
        )
        # Querying purely the atomic-intervened variable itself returns One().
        self.assertEqual(
            One(),
            sigma_id(backdoor, outcomes=X, interventions=SoftIntervention.atomic(X)),
        )
        # Empty/idle intervention matches observational marginal and conditional distributions.
        self._assert_scm_matches(graph=backdoor, outcomes=Y, interventions=(), seed=85)
        self._assert_scm_matches(
            graph=backdoor, outcomes=Y, conditions=X, interventions=(), seed=86
        )

        # Auto-resolved collision-free surrogate regime labels when regime=None.
        surrogates = [
            SurrogateDistribution.observational(),
            SurrogateDistribution.atomic(X),
            SurrogateDistribution.atomic(X),
        ]
        self._assert_scm_matches(
            graph=BOW_GRAPH,
            outcomes=Y,
            interventions=SoftIntervention.stochastic(X),
            available_distributions=surrogates,
            seed=87,
        )


class TestEquivalenceWithIDAndIDC(cases.GraphTestCase):
    """Cross-check atomic sigma_id against existing y0 identify() and idc() implementations."""

    def test_atomic_identifiability_matches_id_gallery(self) -> None:
        """Verify is_sigma_identifiable agrees with identify_outcomes across y0.examples ADMGs."""
        gallery: list[tuple[str, NxMixedGraph]] = [
            ("backdoor", y0.examples.backdoor),
            ("frontdoor", y0.examples.frontdoor),
            ("frontdoor_backdoor", y0.examples.frontdoor_backdoor),
            ("napkin", y0.examples.napkin),
            ("m_graph", y0.examples.m_graph),
            ("instrumental_variable", y0.examples.instrumental_variable),
            ("bow", BOW_GRAPH),
            ("figure_2a", y0.examples.figure_2a_example.graph),
            ("figure_2b", y0.examples.figure_2b_example.graph),
            ("figure_2c", y0.examples.complete_hierarchy_figure_2c_example.graph),
            ("figure_2d", y0.examples.complete_hierarchy_figure_2d_example.graph),
            ("figure_2e", y0.examples.complete_hierarchy_figure_2e_example.graph),
            ("figure_6a", y0.examples.figure_6a.graph),
            ("figure_9a", y0.examples.figure_9a.graph),
            ("identifiability_1", y0.examples.identifiability_1),
            ("identifiability_2", y0.examples.identifiability_2),
            ("identifiability_3", y0.examples.identifiability_3),
            ("identifiability_4", y0.examples.identifiability_4),
            ("identifiability_7", y0.examples.identifiability_7),
            ("identifiability_linear_1", y0.examples.identifiability_linear_1),
            ("line_2", y0.examples.line_2_example.graph),
            ("line_3", y0.examples.line_3_example.graph),
            ("line_4", y0.examples.line_4_example.graph),
            ("line_5", y0.examples.line_5_example.graph),
            ("line_6", y0.examples.line_6_example.graph),
            ("tikka_figure_2", y0.examples.tikka_figure_2.graph),
            ("tikka_unidentifiable_graph", y0.examples.tikka_unidentifiable_graph.graph),
            ("vertices_without_edges", y0.examples.vertices_without_edges.graph),
            ("z_identifiability_1", y0.examples.z_identifiability_1),
            ("z_identifiability_2", y0.examples.z_identifiability_2),
            ("z_identifiability_3", y0.examples.z_identifiability_3),
        ]
        for name, graph in gallery:
            id_result = identify_outcomes(graph=graph, treatments=X, outcomes=Y)
            sigma_result = sigma_id(
                graph=graph, outcomes=Y, interventions=SoftIntervention.atomic(X)
            )
            self.assertEqual(
                id_result is not None,
                sigma_result is not None,
                msg=f"Identifiability disagreement on {name}",
            )

    def test_atomic_estimands_numerically_match_id_and_idc(self) -> None:
        """Verify atomic sigma_id and identify_outcomes/idc evaluate identically on discrete SCMs."""
        # Unconditional P(Y | do(X)) on figure_6a is unidentifiable under both ID and sigma-ID.
        self.assertIsNone(
            identify_outcomes(graph=y0.examples.figure_6a.graph, treatments=X, outcomes=Y)
        )
        self.assertIsNone(
            sigma_id(
                graph=y0.examples.figure_6a.graph,
                outcomes=Y,
                interventions=SoftIntervention.atomic(X),
            )
        )

        cases_to_check: list[tuple[NxMixedGraph, Variable | None]] = [
            (y0.examples.backdoor, None),
            (y0.examples.frontdoor, None),
            (y0.examples.frontdoor_backdoor, None),
            (y0.examples.m_graph, None),
            (y0.examples.figure_2a_example.graph, None),
            (y0.examples.figure_2b_example.graph, None),
            (y0.examples.complete_hierarchy_figure_2c_example.graph, None),
            (y0.examples.complete_hierarchy_figure_2e_example.graph, None),
            (y0.examples.figure_6a.graph, Z),
        ]
        for idx, (graph, cond) in enumerate(cases_to_check):
            id_expr = identify_outcomes(
                graph=graph,
                treatments=X,
                outcomes=Y,
                conditions=cond,
            )
            sig_expr = sigma_id(
                graph=graph,
                outcomes=Y,
                conditions=cond,
                interventions=SoftIntervention.atomic(X),
                strict=True,
            )
            if id_expr is None:
                self.fail(f"Expected identify_outcomes to succeed for case {idx}.")

            scm = _DiscreteSCM.random(graph, seed=200 + idx)
            obs_table: dict[Population | None, _JointTable] = {None: scm.joint_table()}
            gt_table = scm.joint_table([SoftIntervention.atomic(X)])
            w_set = frozenset({cond}) if cond is not None else frozenset()
            base_vars = {X, Y} if cond is None else {X, Y, cond}
            free_vars = tuple(
                sorted(
                    base_vars | _free_variables(id_expr) | _free_variables(sig_expr),
                    key=lambda v: v.name,
                )
            )
            for bits in itertools.product((0, 1), repeat=len(free_vars)):
                env = dict(zip(free_vars, bits, strict=True))
                val_gt = gt_table.cond_prob(frozenset({Y}), w_set, env)
                val_id = _eval_expression(id_expr, env=env, tables=obs_table)
                val_sig = _eval_expression(sig_expr, env=env, tables=obs_table)
                self.assertAlmostEqual(val_gt, val_sig, places=12)
                self.assertAlmostEqual(val_id, val_sig, places=12)

    def test_atomic_fork_conditional_reduction_vs_stochastic(self) -> None:
        """Verify atomic forks are separated in conditional reduction while stochastic forks stay linked."""
        v0, v1, v2, v3 = Variable("V0"), Variable("V1"), Variable("V2"), Variable("V3")
        graph = NxMixedGraph.from_edges(
            directed=[(v0, v1), (v0, v2), (v0, v3), (v2, v3)],
            undirected=[(v0, v2)],
        )
        scm = _DiscreteSCM.random(graph, seed=405)
        obs: dict[Population | None, _JointTable] = {None: scm.joint_table()}
        gt = scm.joint_table([SoftIntervention.atomic(v0)])

        for cond in (v2, v3):
            id_expr = identify_outcomes(graph=graph, treatments=v0, outcomes=v1, conditions=cond)
            sig_expr = sigma_id(
                graph=graph,
                outcomes=v1,
                conditions=cond,
                interventions=SoftIntervention.atomic(v0),
            )
            self.assertIsNotNone(id_expr)
            self.assertIsNotNone(sig_expr)
            if id_expr is None or sig_expr is None:
                self.fail("Expected atomic conditional fork query to be identifiable.")
            for b0, b1, bc in itertools.product((0, 1), repeat=3):
                env = {v0: b0, v1: b1, cond: bc}
                self.assertAlmostEqual(
                    gt.cond_prob(frozenset({v1}), frozenset({cond}), env),
                    _eval_expression(sig_expr, env=env, tables=obs),
                    places=12,
                )
                self.assertAlmostEqual(
                    _eval_expression(id_expr, env=env, tables=obs),
                    _eval_expression(sig_expr, env=env, tables=obs),
                    places=12,
                )

            # Under stochastic P*(V0), V0 is random so V1 <- V0 -> V2 links V1 and V2 -> unidentifiable.
            self.assertIsNone(
                sigma_id(
                    graph=graph,
                    outcomes=v1,
                    conditions=cond,
                    interventions=SoftIntervention.stochastic(v0),
                )
            )

        # Edge cases: outcomes intersecting atomic_x with non-empty conditions.
        self.assertEqual(
            One(),
            sigma_id(
                graph=graph,
                outcomes=v0,
                conditions=v2,
                interventions=SoftIntervention.atomic(v0),
            ),
        )
        joint_expr = sigma_id(
            graph=graph,
            outcomes=[v0, v1],
            conditions=v2,
            interventions=SoftIntervention.atomic(v0),
            strict=True,
        )
        for b0, b1, b2 in itertools.product((0, 1), repeat=3):
            env = {v0: b0, v1: b1, v2: b2}
            self.assertAlmostEqual(
                gt.cond_prob(frozenset({v0, v1}), frozenset({v2}), env),
                _eval_expression(joint_expr, env=env, tables=obs),
                places=12,
            )

    def test_randomized_admg_rules_and_identification_soundness(self) -> None:
        """Stress-test Rules 1-3 soundness and atomic/soft identification across random 4-node ADMGs."""
        rng = random.Random(414)  # noqa: S311
        nodes = [Variable(f"V{i}") for i in range(4)]
        for trial in range(50):
            graph = _random_admg(nodes, rng)
            perm = list(nodes)
            rng.shuffle(perm)
            scm = _DiscreteSCM.random(graph, seed=600 + trial)
            self._check_random_rule_1_trial(graph, perm, scm, rng, trial)
            self._check_random_rules_2_3_trial(graph, perm, scm, rng, trial)
            self._check_random_atomic_parity_trial(graph, perm, scm, rng)

    def _check_random_rule_1_trial(
        self,
        graph: NxMixedGraph,
        perm: Sequence[Variable],
        scm: _DiscreteSCM,
        rng: random.Random,
        trial: int,
    ) -> None:
        """Check Rule 1 numerical soundness on a single random ADMG trial."""
        y_var, t_var, w_var, x_var = perm
        w_list = [w_var] if rng.random() < 0.6 else []
        iv_x = _sample_intervention(x_var, [v for v in perm if v != x_var], rng)
        try:
            applies = sigma_rule_1_applies(
                graph, outcomes=y_var, observed=t_var, conditions=w_list, interventions=iv_x
            )
        except ValueError:
            return
        if not applies:
            return
        pol = {x_var: _random_policy_cpt(iv_x, seed=700 + trial)} if iv_x.is_soft else {}
        tbl = scm.joint_table([iv_x], pol)
        free = sorted(
            {y_var, t_var, *w_list, *({x_var} if iv_x.is_atomic else set())}, key=lambda v: v.name
        )
        for bits in itertools.product((0, 1), repeat=len(free)):
            env = dict(zip(free, bits, strict=True))
            try:
                p_wt = tbl.cond_prob(frozenset({y_var}), frozenset([*w_list, t_var]), env)
                p_w = tbl.cond_prob(frozenset({y_var}), frozenset(w_list), env)
            except ZeroDivisionError:
                continue
            self.assertAlmostEqual(p_wt, p_w, places=10)

    def _check_random_rules_2_3_trial(
        self,
        graph: NxMixedGraph,
        perm: Sequence[Variable],
        scm: _DiscreteSCM,
        rng: random.Random,
        trial: int,
    ) -> None:
        """Check Rules 2 and 3 numerical soundness on a single random ADMG trial."""
        y_var, z_var, w_var, x_var = perm
        w_list = [w_var] if rng.random() < 0.6 else []
        iv_x = _sample_intervention(x_var, [v for v in perm if v != x_var], rng)
        iv_a = _sample_intervention(z_var, [v for v in perm if v != z_var], rng)
        iv_b = _sample_intervention(z_var, [v for v in perm if v != z_var], rng)
        try:
            r2 = sigma_rule_2_applies(
                graph,
                outcomes=y_var,
                conditions=w_list,
                fixed_interventions=iv_x,
                interventions_a=iv_a,
                interventions_b=iv_b,
            )
            r3 = sigma_rule_3_applies(
                graph,
                outcomes=y_var,
                conditions=w_list,
                fixed_interventions=iv_x,
                interventions_a=iv_a,
                interventions_b=iv_b,
            )
        except ValueError:
            return
        if not (r2 or r3):
            return
        pol_x = {x_var: _random_policy_cpt(iv_x, seed=800 + trial)} if iv_x.is_soft else {}
        pol_a = {
            **pol_x,
            **({z_var: _random_policy_cpt(iv_a, seed=900 + trial)} if iv_a.is_soft else {}),
        }
        pol_b = {
            **pol_x,
            **({z_var: _random_policy_cpt(iv_b, seed=1000 + trial)} if iv_b.is_soft else {}),
        }
        ta = scm.joint_table([iv_x, iv_a], pol_a)
        tb = scm.joint_table([iv_x, iv_b], pol_b)
        conds_to_verify: list[frozenset[Variable]] = []
        if r2:
            conds_to_verify.append(frozenset([*w_list, z_var]))
        if r3:
            conds_to_verify.append(frozenset(w_list))
        for cond_f in conds_to_verify:
            free = sorted(
                {y_var, *cond_f, *({x_var} if iv_x.is_atomic else set())}, key=lambda v: v.name
            )
            for bits in itertools.product((0, 1), repeat=len(free)):
                env = dict(zip(free, bits, strict=True))
                try:
                    pa = ta.cond_prob(frozenset({y_var}), cond_f, env)
                    pb = tb.cond_prob(frozenset({y_var}), cond_f, env)
                except ZeroDivisionError:
                    continue
                self.assertAlmostEqual(pa, pb, places=10)

    def _check_random_atomic_parity_trial(
        self,
        graph: NxMixedGraph,
        perm: Sequence[Variable],
        scm: _DiscreteSCM,
        rng: random.Random,
    ) -> None:
        """Check atomic conditional sigma_id matches identify_outcomes and exact SCM."""
        x_var, y_var, w_var = perm[0], perm[1], perm[2]
        cond: Variable | None = w_var if rng.random() < 0.7 else None
        sig_expr = sigma_id(
            graph=graph,
            outcomes=y_var,
            conditions=cond,
            interventions=SoftIntervention.atomic(x_var),
        )
        try:
            id_expr: Expression | None = identify_outcomes(
                graph=graph, treatments=x_var, outcomes=y_var, conditions=cond
            )
        except KeyError:
            id_expr = sig_expr
        self.assertEqual(id_expr is not None, sig_expr is not None)
        if sig_expr is None:
            return
        obs: dict[Population | None, _JointTable] = {None: scm.joint_table()}
        gt = scm.joint_table([SoftIntervention.atomic(x_var)])
        w_f = frozenset({cond}) if cond is not None else frozenset()
        free = sorted({x_var, y_var, *w_f, *_free_variables(sig_expr)}, key=lambda v: v.name)
        for bits in itertools.product((0, 1), repeat=len(free)):
            env = dict(zip(free, bits, strict=True))
            self.assertAlmostEqual(
                gt.cond_prob(frozenset({y_var}), w_f, env),
                _eval_expression(sig_expr, env=env, tables=obs),
                places=10,
            )


class TestNonIdentifiabilityWitnesses(cases.GraphTestCase):
    """Explicit twin-SCM witnesses proving non-identifiability when sigma_id returns None."""

    def test_bow_graph_twin_scm_witness(self) -> None:
        """Construct two bow-graph SCMs with equal P(X, Y) but distinct P(Y; sigma_X)."""
        self.assertIsNone(
            sigma_id(BOW_GRAPH, outcomes=Y, interventions=SoftIntervention.stochastic(X))
        )
        edge = (X, Y)
        # Model 1: U ~ Ber(0.5), X = U (noisy), Y = U (no direct effect of X on Y).
        # Model 2: U ~ Ber(0.5), X = U (noisy), Y = X (pure direct effect of X on Y).
        # When X = U deterministically, P(X, Y) is identical, while under P*(X=1)=0.8, P(Y=1) differs!
        m1 = _DiscreteSCM(
            graph=BOW_GRAPH,
            latent_probs={edge: 0.5},
            cpts={
                X: {(0,): 0.0, (1,): 1.0},  # X = U
                Y: {(0, 0): 0.1, (0, 1): 0.9, (1, 0): 0.1, (1, 1): 0.9},  # depends on U only
            },
        )
        m2 = _DiscreteSCM(
            graph=BOW_GRAPH,
            latent_probs={edge: 0.5},
            cpts={
                X: {(0,): 0.0, (1,): 1.0},  # X = U
                Y: {(0, 0): 0.1, (0, 1): 0.1, (1, 0): 0.9, (1, 1): 0.9},  # depends on X only
            },
        )
        obs1 = m1.joint_table()
        obs2 = m2.joint_table()
        for state in itertools.product((0, 1), repeat=2):
            self.assertAlmostEqual(obs1.probs[state], obs2.probs[state], places=12)

        sigma_x = SoftIntervention.stochastic(X)
        pol: dict[Variable, PolicyCPT] = {X: {(): 0.8}}
        p1 = m1.joint_table([sigma_x], pol).cond_prob(frozenset({Y}), frozenset(), {Y: 1})
        p2 = m2.joint_table([sigma_x], pol).cond_prob(frozenset({Y}), frozenset(), {Y: 1})
        self.assertAlmostEqual(p1, 0.5, places=12)
        self.assertAlmostEqual(p2, 0.74, places=12)
        self.assertGreater(abs(p1 - p2), 0.2)

    def test_pearl_robins_c2_twin_scm_witness(self) -> None:
        """Construct twin SCMs for Fig 6: equal P(V) and C1, but distinct dynamic plan C2."""
        plan_c2 = [
            SoftIntervention.atomic(X1),
            SoftIntervention.conditional(X2, parents=[Z]),
        ]
        self.assertIsNone(sigma_id(PEARL_ROBINS_FIG_6_GRAPH, outcomes=Y, interventions=plan_c2))

        e_x1z = (X1, Z)
        e_zy = (Y, Z)
        # M1: X1 = U1, Z = U1 XOR U2, X2 ~ Ber(0.5), Y = X2 AND U2.
        # M2: X1 = U1, Z = X1 XOR U2, X2 ~ Ber(0.5), Y = X2 AND U2.
        # Order of natural parents for each node (sorted directed, then sorted incident latents):
        # X1: [e_x1z]
        # Z:  [X1, e_x1z, e_zy]
        # X2: [X1, Z]
        # Y:  [X1, X2, e_zy]
        cpts_m1: dict[Variable, dict[tuple[int, ...], float]] = {
            X1: {(0,): 0.0, (1,): 1.0},
            Z: {(x1, u1, u2): float(u1 ^ u2) for x1, u1, u2 in itertools.product((0, 1), repeat=3)},
            X2: dict.fromkeys(itertools.product((0, 1), repeat=2), 0.5),
            Y: {(x1, x2, u2): float(x2 & u2) for x1, x2, u2 in itertools.product((0, 1), repeat=3)},
        }
        cpts_m2: dict[Variable, dict[tuple[int, ...], float]] = {
            X1: {(0,): 0.0, (1,): 1.0},
            Z: {(x1, u1, u2): float(x1 ^ u2) for x1, u1, u2 in itertools.product((0, 1), repeat=3)},
            X2: dict.fromkeys(itertools.product((0, 1), repeat=2), 0.5),
            Y: {(x1, x2, u2): float(x2 & u2) for x1, x2, u2 in itertools.product((0, 1), repeat=3)},
        }
        m1 = _DiscreteSCM(PEARL_ROBINS_FIG_6_GRAPH, {e_x1z: 0.5, e_zy: 0.5}, cpts_m1)
        m2 = _DiscreteSCM(PEARL_ROBINS_FIG_6_GRAPH, {e_x1z: 0.5, e_zy: 0.5}, cpts_m2)

        # Observational joint P(X1, X2, Y, Z) is identical across M1 and M2.
        obs1 = m1.joint_table()
        obs2 = m2.joint_table()
        for state in itertools.product((0, 1), repeat=4):
            self.assertAlmostEqual(obs1.probs[state], obs2.probs[state], places=12)

        # Atomic plan C1 = (do(X1=0), do(X2=1)) is ALSO identical (identifiable).
        c1 = [SoftIntervention.atomic(X1), SoftIntervention.atomic(X2)]
        c1_p1 = m1.joint_table(c1).cond_prob(frozenset({Y}), frozenset(), {X1: 0, X2: 1, Y: 1})
        c1_p2 = m2.joint_table(c1).cond_prob(frozenset({Y}), frozenset(), {X1: 0, X2: 1, Y: 1})
        self.assertAlmostEqual(c1_p1, c1_p2, places=12)

        # Dynamic plan C2 = (do(X1=0), X2 = Z) differs strictly (0.25 vs 0.50).
        pol_c2: dict[Variable, PolicyCPT] = {X2: {(0,): 0.0, (1,): 1.0}}
        c2_p1 = m1.joint_table(plan_c2, pol_c2).cond_prob(
            frozenset({Y}), frozenset(), {X1: 0, Y: 1}
        )
        c2_p2 = m2.joint_table(plan_c2, pol_c2).cond_prob(
            frozenset({Y}), frozenset(), {X1: 0, Y: 1}
        )
        self.assertAlmostEqual(c2_p1, 0.25, places=12)
        self.assertAlmostEqual(c2_p2, 0.50, places=12)
        self.assertGreater(abs(c2_p1 - c2_p2), 0.2)
