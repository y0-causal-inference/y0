r"""Soft intervention identification on ADMGs (:math:`\sigma`-ID and :math:`\sigma`-gID).

Implements the :math:`\sigma`-calculus inference rules and the sound and complete
identification algorithms for soft (atomic, conditional, and stochastic) interventions
on acyclic directed mixed graphs (ADMGs):

- :math:`\sigma`-ID and :math:`\sigma`-calculus from [correa2020sigma]_
- :math:`\sigma`-gID / :math:`\sigma`-TR (with surrogate experiments and optional domain
  discrepancies) from [correa2020sigmatr]_

.. [correa2020sigma] Correa, J. D., & Bareinboim, E. (2020).
    `A Calculus for Stochastic Interventions: Causal Effect Identification and Surrogate
    Experiments <https://causalai.net/r55.pdf>`_. Proceedings of the 34th AAAI
    Conference on Artificial Intelligence (AAAI 2020).

.. [correa2020sigmatr] Correa, J. D., & Bareinboim, E. (2020).
    `General Transportability of Soft Interventions: Completeness Results
    <https://proceedings.neurips.cc/paper/2020/file/7b497aa1b2a83ec63d1777a88676b0c2-Paper.pdf>`_.
    Advances in Neural Information Processing Systems 33 (NeurIPS 2020).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal, overload

import networkx as nx

from .utils import Unidentifiable
from ..tian_id import identify_district_variables
from ...dsl import (
    Distribution,
    Expression,
    Fraction,
    One,
    P,
    Population,
    PopulationProbability,
    Probability,
    Product,
    Sum,
    Variable,
    VariableHint,
    _upgrade_variables_set,
)
from ...graph import NxMixedGraph, _ensure_set

__all__ = [
    "POLICY_REGIME",
    "InterventionType",
    "SoftIntervention",
    "SurrogateDistribution",
    "intervened_graph",
    "is_sigma_gid_identifiable",
    "is_sigma_identifiable",
    "sigma_gid",
    "sigma_id",
    "sigma_rule_1_applies",
    "sigma_rule_2_applies",
    "sigma_rule_3_applies",
]

#: Default population tag for known soft/conditional target policy factors
#: :math:`P^*(x \mid pa^*_x)` in returned estimands.
POLICY_REGIME: Population = Population("sigma*")


class InterventionType(StrEnum):
    r"""Types of interventions supported by :math:`\sigma`-calculus (Table 1 of [correa2020sigma]_)."""

    IDLE = "idle"
    ATOMIC = "atomic"
    CONDITIONAL = "conditional"
    STOCHASTIC = "stochastic"


@dataclass(frozen=True)
class SoftIntervention:
    r"""Specification of an intervention strategy :math:`\sigma_X` on a single variable.

    Supports all four intervention types from [correa2020sigma]_ and [correa2020sigmatr]_:

    - ``IDLE``: :math:`\sigma_X = \emptyset` (leaves mechanism :math:`f_X` unaltered)
    - ``ATOMIC``: :math:`\sigma_X = do(X = x)` (constant intervention, :math:`Pa^*_X = \emptyset`)
    - ``CONDITIONAL``: :math:`\sigma_X = g(Pa^*_X)` (deterministic policy on :math:`Pa^*_X`)
    - ``STOCHASTIC``: :math:`\sigma_X = P^*(X \mid Pa^*_X)` (stochastic policy on :math:`Pa^*_X`)
    """

    #: The endogenous variable targeted by the intervention.
    variable: Variable
    #: The intervention type.
    kind: InterventionType = InterventionType.STOCHASTIC
    #: Observable policy parents :math:`Pa^*_X \subseteq V \setminus \{X\}` under the intervention.
    parents: frozenset[Variable] = frozenset()

    def __post_init__(self) -> None:
        """Validate variable, intervention kind, and policy parents.

        :raises ValueError: If ``variable`` appears in ``parents``, or if an idle or
            atomic intervention specifies non-empty ``parents``.
        """
        if self.variable in self.parents:
            raise ValueError(
                f"Intervention on {self.variable} cannot include itself in policy parents."
            )
        if self.kind in (InterventionType.IDLE, InterventionType.ATOMIC) and self.parents:
            raise ValueError(
                f"{self.kind.value.capitalize()} intervention on {self.variable} cannot have "
                f"policy parents; got {sorted(self.parents, key=lambda v: v.name)}."
            )

    @classmethod
    def idle(cls, variable: str | Variable) -> SoftIntervention:
        """Create an idle (no-op) intervention on ``variable``.

        :param variable: Target variable.
        :returns: An idle :class:`SoftIntervention`.
        """
        return cls(variable=Variable.norm(variable), kind=InterventionType.IDLE)

    @classmethod
    def atomic(cls, variable: str | Variable) -> SoftIntervention:
        """Create an atomic ``do(variable = x)`` intervention.

        :param variable: Target variable.
        :returns: An atomic :class:`SoftIntervention`.
        """
        return cls(variable=Variable.norm(variable), kind=InterventionType.ATOMIC)

    @classmethod
    def conditional(
        cls,
        variable: str | Variable,
        parents: VariableHint = (),
    ) -> SoftIntervention:
        """Create a deterministic conditional policy ``do(variable = g(parents))``.

        :param variable: Target variable.
        :param parents: Observable variables :math:`Pa^*_X` that the policy depends on.
        :returns: A conditional :class:`SoftIntervention`.
        """
        return cls(
            variable=Variable.norm(variable),
            kind=InterventionType.CONDITIONAL,
            parents=_upgrade_variables_set(parents),
        )

    @classmethod
    def stochastic(
        cls,
        variable: str | Variable,
        parents: VariableHint = (),
    ) -> SoftIntervention:
        """Create a stochastic policy ``P*(variable | parents)``.

        :param variable: Target variable.
        :param parents: Observable variables :math:`Pa^*_X` that the policy depends on.
        :returns: A stochastic :class:`SoftIntervention`.
        """
        return cls(
            variable=Variable.norm(variable),
            kind=InterventionType.STOCHASTIC,
            parents=_upgrade_variables_set(parents),
        )

    @property
    def is_idle(self) -> bool:
        """Return whether this intervention is idle."""
        return self.kind is InterventionType.IDLE

    @property
    def is_atomic(self) -> bool:
        """Return whether this intervention is an atomic ``do`` intervention."""
        return self.kind is InterventionType.ATOMIC

    @property
    def is_soft(self) -> bool:
        """Return whether this intervention is conditional or stochastic."""
        return self.kind in (InterventionType.CONDITIONAL, InterventionType.STOCHASTIC)


@dataclass(frozen=True)
class SurrogateDistribution:
    r"""An available observational or experimental distribution :math:`P^k(V; \sigma_Z)`.

    Used as an element of :math:`\mathbb{Z}` in :func:`sigma_gid` (Algorithm 1 of
    [correa2020sigmatr]_). Setting ``discrepancies`` to a non-empty subset
    :math:`\Delta^k \subseteq V` additionally encodes domain-specific mechanism
    discrepancies for cross-domain soft transportability (:math:`\sigma`-TR).
    """

    #: Intervention strategies active in this dataset (empty or all-idle = observational).
    interventions: tuple[SoftIntervention, ...] = ()
    #: Optional population/regime label for :class:`~y0.dsl.PopulationProbability` terms.
    regime: Population | None = None
    #: Variables :math:`\Delta^k \subseteq V` with mechanism discrepancies relative to the target domain.
    discrepancies: frozenset[Variable] = frozenset()

    def __post_init__(self) -> None:
        """Validate that no two interventions target the same variable.

        :raises ValueError: If duplicate intervention targets are provided.
        """
        _normalize_interventions(self.interventions)

    @classmethod
    def observational(
        cls,
        *,
        regime: Population | None = None,
        discrepancies: Iterable[str | Variable] = (),
    ) -> SurrogateDistribution:
        r"""Construct an observational (idle-regime) distribution :math:`P(V)`.

        :param regime: Optional population label; ``None`` renders plain :class:`~y0.dsl.Probability`.
        :param discrepancies: Optional domain discrepancy variables :math:`\Delta^k`.
        :returns: An observational :class:`SurrogateDistribution`.
        """
        return cls(
            interventions=(),
            regime=regime,
            discrepancies=_upgrade_variables_set(discrepancies),
        )

    @classmethod
    def atomic(
        cls,
        variables: VariableHint,
        *,
        regime: Population | None = None,
        discrepancies: Iterable[str | Variable] = (),
    ) -> SurrogateDistribution:
        r"""Construct an atomic surrogate experiment :math:`P(V; do(Z))`.

        :param variables: Variables intervened atomically in the surrogate experiment.
        :param regime: Optional population/regime label for estimand terms.
        :param discrepancies: Optional domain discrepancy variables :math:`\Delta^k`.
        :returns: An atomic surrogate :class:`SurrogateDistribution`.
        """
        targets = sorted(_upgrade_variables_set(variables), key=lambda v: v.name)
        return cls(
            interventions=tuple(SoftIntervention.atomic(v) for v in targets),
            regime=regime,
            discrepancies=_upgrade_variables_set(discrepancies),
        )

    @classmethod
    def from_interventions(
        cls,
        interventions: SoftIntervention | Iterable[SoftIntervention],
        *,
        regime: Population | None = None,
        discrepancies: Iterable[str | Variable] = (),
    ) -> SurrogateDistribution:
        r"""Construct a surrogate distribution from one or more soft/atomic interventions.

        :param interventions: Intervention strategy or iterable of strategies.
        :param regime: Optional population/regime label for estimand terms.
        :param discrepancies: Optional domain discrepancy variables :math:`\Delta^k`.
        :returns: A :class:`SurrogateDistribution`.
        """
        normalized = _ensure_interventions_tuple(interventions)
        return cls(
            interventions=normalized,
            regime=regime,
            discrepancies=_upgrade_variables_set(discrepancies),
        )

    @property
    def active_interventions(self) -> tuple[SoftIntervention, ...]:
        """Return only non-idle interventions in this surrogate regime."""
        return tuple(iv for iv in self.interventions if not iv.is_idle)

    @property
    def intervened_variables(self) -> frozenset[Variable]:
        """Return the set :math:`Z` of actively intervened variables in this distribution."""
        return frozenset(iv.variable for iv in self.interventions if not iv.is_idle)

    @property
    def is_target_observational(self) -> bool:
        """Return whether this represents the unlabeled target observational distribution."""
        return self.regime is None and not self.active_interventions and not self.discrepancies


def _ensure_interventions_tuple(
    interventions: SoftIntervention | Iterable[SoftIntervention],
) -> tuple[SoftIntervention, ...]:
    if isinstance(interventions, SoftIntervention):
        return (interventions,)
    return tuple(interventions)


def _normalize_interventions(
    interventions: SoftIntervention | Iterable[SoftIntervention],
) -> dict[Variable, SoftIntervention]:
    mapping: dict[Variable, SoftIntervention] = {}
    for iv in _ensure_interventions_tuple(interventions):
        if iv.variable in mapping:
            raise ValueError(f"Duplicate intervention specification for variable {iv.variable}.")
        mapping[iv.variable] = iv
    return mapping


def _validate_admg(graph: NxMixedGraph, label: str = "graph") -> None:
    if not nx.is_directed_acyclic_graph(graph.directed):
        raise ValueError(f"Input {label} must be an ADMG (directed edges must be acyclic).")


def _validate_variables_in_graph(
    variables: Variable | Iterable[Variable],
    graph: NxMixedGraph,
    name: str,
) -> set[Variable]:
    var_set = _ensure_set(variables)
    missing = var_set - set(graph.nodes())
    if missing:
        missing_str = ", ".join(sorted(v.name for v in missing))
        raise ValueError(f"Variables in {name} are not in the graph: {missing_str}")
    return var_set


def _remove_incoming_edges(
    graph: NxMixedGraph,
    vertices: Iterable[Variable],
) -> NxMixedGraph:
    """Remove incoming directed and incident bidirected edges while preserving all nodes."""
    cut = _ensure_set(vertices)
    return NxMixedGraph.from_edges(
        nodes=graph.nodes(),
        directed=[(u, v) for u, v in graph.directed.edges() if v not in cut],
        undirected=[(u, v) for u, v in graph.undirected.edges() if u not in cut and v not in cut],
    )


def _topological_sort_deterministic(
    graph: NxMixedGraph,
    preferred: Sequence[Variable] | None = None,
) -> list[Variable]:
    nodes = set(graph.nodes())
    if preferred is not None:
        filtered = [v for v in preferred if v in nodes]
        if len(filtered) == len(nodes) and len(set(filtered)) == len(nodes):
            pos = {v: idx for idx, v in enumerate(filtered)}
            if all(pos[u] < pos[v] for u, v in graph.directed.edges()):
                return filtered
    return list(nx.lexicographical_topological_sort(graph.directed, key=lambda v: v.name))


def intervened_graph(
    graph: NxMixedGraph,
    interventions: SoftIntervention | Iterable[SoftIntervention],
) -> NxMixedGraph:
    r"""Construct the post-interventional ADMG :math:`\mathcal{G}_{\sigma_X}`.

    For every active (non-idle) intervention :math:`\sigma_X`, all original incoming
    directed edges and incident bidirected edges of :math:`X` are removed, and directed
    edges :math:`P \to X` are added for every policy parent :math:`P \in Pa^*_X`.

    :param graph: Original acyclic directed mixed graph :math:`\mathcal{G}`.
    :param interventions: Intervention strategy or iterable of strategies
        :math:`\sigma_X`.
    :returns: The post-interventional mixed graph :math:`\mathcal{G}_{\sigma_X}`.
    :raises ValueError: If ``graph`` is not acyclic, any target/parent variable is not
        in ``graph``, duplicate interventions target the same variable, or the
        resulting post-interventional graph contains a directed cycle.

    >>> from y0.dsl import W, X, Y, Z
    >>> from y0.graph import NxMixedGraph
    >>> from y0.algorithm.identify.sigma_id import SoftIntervention, intervened_graph
    >>> g = NxMixedGraph.from_edges(directed=[(W, Z), (Z, X), (X, Y), (W, Y)], undirected=[(X, Y)])
    >>> g_sig = intervened_graph(g, SoftIntervention.conditional(X, parents=[W]))
    >>> (W, X) in g_sig.directed.edges() and (Z, X) not in g_sig.directed.edges()
    True
    >>> (X, Y) in g_sig.undirected.edges()
    False
    """
    _validate_admg(graph)
    iv_map = _normalize_interventions(interventions)
    graph_nodes = set(graph.nodes())

    active: dict[Variable, SoftIntervention] = {}
    for var, iv in iv_map.items():
        if var not in graph_nodes:
            raise ValueError(f"Intervention target {var} is not in the graph.")
        missing_parents = iv.parents - graph_nodes
        if missing_parents:
            missing_str = ", ".join(sorted(v.name for v in missing_parents))
            raise ValueError(f"Policy parents of {var} are not in the graph: {missing_str}")
        if not iv.is_idle:
            active[var] = iv

    active_vars = set(active)
    directed_edges = [(u, v) for u, v in graph.directed.edges() if v not in active_vars]
    for var, iv in active.items():
        for parent in iv.parents:
            directed_edges.append((parent, var))
    undirected_edges = [
        (u, v) for u, v in graph.undirected.edges() if u not in active_vars and v not in active_vars
    ]

    g_sigma = NxMixedGraph.from_edges(
        nodes=graph.nodes(),
        directed=directed_edges,
        undirected=undirected_edges,
    )
    if not nx.is_directed_acyclic_graph(g_sigma.directed):
        raise ValueError("Interventions induce a directed cycle in the post-interventional graph.")
    return g_sigma


def _merge_interventions(
    fixed_map: Mapping[Variable, SoftIntervention],
    target_map: Mapping[Variable, SoftIntervention],
) -> tuple[SoftIntervention, ...]:
    overlap = set(fixed_map) & set(target_map)
    if overlap:
        overlap_str = ", ".join(sorted(v.name for v in overlap))
        raise ValueError(
            f"Fixed and changing intervention sets must be disjoint; overlap: {overlap_str}"
        )
    return (*fixed_map.values(), *target_map.values())


def _atomic_variables(iv_map: Mapping[Variable, SoftIntervention]) -> set[Variable]:
    return {v for v, iv in iv_map.items() if iv.is_atomic}


def _to_canonical_dag(graph: NxMixedGraph) -> nx.DiGraph:
    """Expand bidirected edges into explicit latent confounders for exact ADMG d-separation."""
    dag = nx.DiGraph()
    dag.add_nodes_from(graph.nodes())
    dag.add_edges_from(graph.directed.edges())
    for idx, (u, v) in enumerate(graph.undirected.edges()):
        latent = ("__latent__", idx)
        dag.add_edge(latent, u)
        dag.add_edge(latent, v)
    return dag


def _is_d_separated_sets(
    graph: NxMixedGraph,
    left: set[Variable],
    right: set[Variable],
    conditions: set[Variable],
) -> bool:
    """Check exact ADMG d-separation (m-separation) via the canonical latent-variable DAG."""
    if not left or not right:
        return True
    return bool(nx.is_d_separator(_to_canonical_dag(graph), left, right, conditions))


def _validate_rule_2_3_disjointness(
    y_set: set[Variable],
    w_set: set[Variable],
    z_set: set[Variable],
    x_set: set[Variable],
) -> None:
    if y_set & w_set:
        raise ValueError("outcomes and conditions must be disjoint.")
    if y_set & z_set:
        raise ValueError("outcomes and changing intervention targets Z must be disjoint.")
    if w_set & z_set:
        raise ValueError("conditions W and changing intervention targets Z must be disjoint.")
    if x_set & y_set:
        raise ValueError("fixed interventions X and outcomes Y must be disjoint.")
    if x_set & z_set:
        raise ValueError("fixed interventions X and changing targets Z must be disjoint.")


def _validate_rule_2_3_inputs(
    graph: NxMixedGraph,
    outcomes: Variable | Iterable[Variable],
    interventions_a: SoftIntervention | Iterable[SoftIntervention],
    interventions_b: SoftIntervention | Iterable[SoftIntervention],
    conditions: Variable | Iterable[Variable] | None,
    fixed_interventions: SoftIntervention | Iterable[SoftIntervention],
) -> tuple[
    set[Variable],
    set[Variable],
    set[Variable],
    set[Variable],
    NxMixedGraph,
    NxMixedGraph,
]:
    _validate_admg(graph)
    y_set = _validate_variables_in_graph(outcomes, graph, "outcomes")
    if not y_set:
        raise ValueError("outcomes must be non-empty.")
    w_set = (
        _validate_variables_in_graph(conditions, graph, "conditions")
        if conditions is not None
        else set()
    )
    fixed_map = _normalize_interventions(fixed_interventions)
    map_a = _normalize_interventions(interventions_a)
    map_b = _normalize_interventions(interventions_b)

    z_set = set(map_a) | set(map_b)
    if not z_set:
        raise ValueError("At least one target intervention variable Z must be specified.")
    x_set = {v for v, iv in fixed_map.items() if not iv.is_idle}
    _validate_rule_2_3_disjointness(y_set, w_set, z_set, x_set)

    atomic_x = _atomic_variables(fixed_map)
    g_a = intervened_graph(graph, _merge_interventions(fixed_map, map_a))
    g_b = intervened_graph(graph, _merge_interventions(fixed_map, map_b))
    return y_set, w_set, z_set, atomic_x, g_a, g_b


def sigma_rule_1_applies(
    graph: NxMixedGraph,
    *,
    outcomes: Variable | Iterable[Variable],
    observed: Variable | Iterable[Variable],
    conditions: Variable | Iterable[Variable] | None = None,
    interventions: SoftIntervention | Iterable[SoftIntervention] = (),
) -> bool:
    r"""Check Rule 1 of :math:`\sigma`-calculus (insertion/deletion of observations).

    Rule 1 (Theorem 1 of [correa2020sigma]_) states that

    .. math::

        P(\mathbf{y} \mid \mathbf{w}, \mathbf{t}; \sigma_{\mathbf{X}})
        = P(\mathbf{y} \mid \mathbf{w}; \sigma_{\mathbf{X}})

    if :math:`(\mathbf{Y} \perp\!\!\!\perp \mathbf{T} \mid \mathbf{W})_{\mathcal{G}_{\sigma_{\mathbf{X}}}}`,
    where any variables fixed by atomic interventions in :math:`\sigma_{\mathbf{X}}`
    act as constants (implicitly conditioned on, reducing to Pearl's do-calculus
    Rule 1 per Corollary 1).

    :param graph: Original ADMG :math:`\mathcal{G}`.
    :param outcomes: Outcome variables :math:`\mathbf{Y}`.
    :param observed: Observations :math:`\mathbf{T}` to insert or delete.
    :param conditions: Remaining conditioning variables :math:`\mathbf{W}` (may
        intersect :math:`\mathbf{X}`).
    :param interventions: Active intervention strategy :math:`\sigma_{\mathbf{X}}`.
    :returns: ``True`` if Rule 1 holds, ``False`` otherwise.
    :raises ValueError: If variable sets are invalid or not pairwise disjoint.
    """
    _validate_admg(graph)
    y_set = _validate_variables_in_graph(outcomes, graph, "outcomes")
    t_set = _validate_variables_in_graph(observed, graph, "observed")
    w_set = (
        _validate_variables_in_graph(conditions, graph, "conditions")
        if conditions is not None
        else set()
    )
    if not y_set or not t_set:
        raise ValueError("outcomes and observed must be non-empty.")
    if (y_set & t_set) or (y_set & w_set) or (t_set & w_set):
        raise ValueError("outcomes, observed, and conditions must be pairwise disjoint.")

    iv_map = _normalize_interventions(interventions)
    g_sigma = intervened_graph(graph, iv_map.values())
    atomic_x = _atomic_variables(iv_map)
    y_rand = y_set - atomic_x
    t_rand = t_set - atomic_x
    if not y_rand or not t_rand:
        return True
    return _is_d_separated_sets(g_sigma, y_rand, t_rand, w_set | atomic_x)


def sigma_rule_2_applies(
    graph: NxMixedGraph,
    *,
    outcomes: Variable | Iterable[Variable],
    interventions_a: SoftIntervention | Iterable[SoftIntervention],
    interventions_b: SoftIntervention | Iterable[SoftIntervention],
    conditions: Variable | Iterable[Variable] | None = None,
    fixed_interventions: SoftIntervention | Iterable[SoftIntervention] = (),
) -> bool:
    r"""Check Rule 2 of :math:`\sigma`-calculus (change of regimes under observation).

    Rule 2 (Theorem 1 of [correa2020sigma]_) states that

    .. math::

        P(\mathbf{y} \mid \mathbf{z}, \mathbf{w}; \sigma_{\mathbf{X}}, \sigma_{\mathbf{Z}})
        = P(\mathbf{y} \mid \mathbf{z}, \mathbf{w}; \sigma_{\mathbf{X}}, \sigma'_{\mathbf{Z}})

    if :math:`(\mathbf{Y} \perp\!\!\!\perp \mathbf{Z} \mid \mathbf{W})` holds in both
    :math:`\mathcal{G}_{\sigma_{\mathbf{X}}\sigma_{\mathbf{Z}}\underline{\mathbf{Z}}}`
    and
    :math:`\mathcal{G}_{\sigma_{\mathbf{X}}\sigma'_{\mathbf{Z}}\underline{\mathbf{Z}}}`
    (with any atomically fixed variables in :math:`\sigma_{\mathbf{X}}` implicitly
    conditioned on per Corollary 1).

    :param graph: Original ADMG :math:`\mathcal{G}`.
    :param outcomes: Outcome variables :math:`\mathbf{Y}`.
    :param interventions_a: First regime :math:`\sigma_{\mathbf{Z}}` on :math:`\mathbf{Z}`.
    :param interventions_b: Second regime :math:`\sigma'_{\mathbf{Z}}` on :math:`\mathbf{Z}`
        (variables omitted from one side are treated as idle in that regime).
    :param conditions: Additional observed conditioning variables :math:`\mathbf{W}`
        (disjoint from :math:`\mathbf{Y} \cup \mathbf{Z}`, may intersect :math:`\mathbf{X}`).
    :param fixed_interventions: Fixed background intervention strategy :math:`\sigma_{\mathbf{X}}`.
    :returns: ``True`` if Rule 2 holds, ``False`` otherwise.
    :raises ValueError: If variable sets or interventions are invalid.
    """
    y_set, w_set, z_set, atomic_x, g_a, g_b = _validate_rule_2_3_inputs(
        graph=graph,
        outcomes=outcomes,
        interventions_a=interventions_a,
        interventions_b=interventions_b,
        conditions=conditions,
        fixed_interventions=fixed_interventions,
    )
    cond = w_set | atomic_x
    return _is_d_separated_sets(
        g_a.remove_out_edges(z_set), y_set, z_set, cond
    ) and _is_d_separated_sets(g_b.remove_out_edges(z_set), y_set, z_set, cond)


def sigma_rule_3_applies(
    graph: NxMixedGraph,
    *,
    outcomes: Variable | Iterable[Variable],
    interventions_a: SoftIntervention | Iterable[SoftIntervention],
    interventions_b: SoftIntervention | Iterable[SoftIntervention],
    conditions: Variable | Iterable[Variable] | None = None,
    fixed_interventions: SoftIntervention | Iterable[SoftIntervention] = (),
) -> bool:
    r"""Check Rule 3 of :math:`\sigma`-calculus (change of regimes without observation).

    Rule 3 (Theorem 1 of [correa2020sigma]_) states that

    .. math::

        P(\mathbf{y} \mid \mathbf{w}; \sigma_{\mathbf{X}}, \sigma_{\mathbf{Z}})
        = P(\mathbf{y} \mid \mathbf{w}; \sigma_{\mathbf{X}}, \sigma'_{\mathbf{Z}})

    if :math:`(\mathbf{Y} \perp\!\!\!\perp \mathbf{Z} \mid \mathbf{W})` holds in both
    :math:`\mathcal{G}_{\sigma_{\mathbf{X}}\sigma_{\mathbf{Z}}\overline{\mathbf{Z}(\mathbf{W})}}`
    and
    :math:`\mathcal{G}_{\sigma_{\mathbf{X}}\sigma'_{\mathbf{Z}}\overline{\mathbf{Z}(\mathbf{W})}}`
    (with any atomically fixed variables in :math:`\sigma_{\mathbf{X}}` implicitly
    conditioned on per Corollary 1), where :math:`\mathbf{Z}(\mathbf{W}) \subseteq \mathbf{Z}`
    are the elements of :math:`\mathbf{Z}` that are not ancestors of :math:`\mathbf{W}` in
    the union of the two regime graphs :math:`\mathcal{G}_{\sigma_{\mathbf{X}}\sigma_{\mathbf{Z}}}
    \cup \mathcal{G}_{\sigma_{\mathbf{X}}\sigma'_{\mathbf{Z}}}`.

    :param graph: Original ADMG :math:`\mathcal{G}`.
    :param outcomes: Outcome variables :math:`\mathbf{Y}`.
    :param interventions_a: First regime :math:`\sigma_{\mathbf{Z}}` on :math:`\mathbf{Z}`.
    :param interventions_b: Second regime :math:`\sigma'_{\mathbf{Z}}` on :math:`\mathbf{Z}`.
    :param conditions: Observed conditioning variables :math:`\mathbf{W}` (disjoint from
        :math:`\mathbf{Y} \cup \mathbf{Z}`, may intersect :math:`\mathbf{X}`).
    :param fixed_interventions: Fixed background intervention strategy :math:`\sigma_{\mathbf{X}}`.
    :returns: ``True`` if Rule 3 holds, ``False`` otherwise.
    :raises ValueError: If variable sets or interventions are invalid.
    """
    y_set, w_set, z_set, atomic_x, g_a, g_b = _validate_rule_2_3_inputs(
        graph=graph,
        outcomes=outcomes,
        interventions_a=interventions_a,
        interventions_b=interventions_b,
        conditions=conditions,
        fixed_interventions=fixed_interventions,
    )
    if w_set:
        # Union of directed edges from g_a and g_b (edges cut in both regimes stay cut).
        union_directed = nx.DiGraph()
        union_directed.add_nodes_from(g_a.nodes())
        union_directed.add_edges_from(g_a.directed.edges())
        union_directed.add_edges_from(g_b.directed.edges())
        ancestors_of_w = set(w_set)
        for w_node in w_set:
            ancestors_of_w |= nx.ancestors(union_directed, w_node)
        z_non_ancestors = z_set - ancestors_of_w
    else:
        z_non_ancestors = set(z_set)

    cond = w_set | atomic_x
    g_a_cut = _remove_incoming_edges(g_a, z_non_ancestors)
    g_b_cut = _remove_incoming_edges(g_b, z_non_ancestors)
    return _is_d_separated_sets(g_a_cut, y_set, z_set, cond) and _is_d_separated_sets(
        g_b_cut, y_set, z_set, cond
    )


def _compute_conditional_reduction(
    g_sigma: NxMixedGraph,
    outcomes: set[Variable],
    conditions: set[Variable],
    atomic_x: set[Variable],
) -> tuple[set[Variable], set[Variable]]:
    """Compute (A, W_Y) per Theorem 2 of [correa2020sigmatr]_, excluding atomic constants."""
    y_rand = outcomes - atomic_x
    if not y_rand:
        return set(), set()

    w_rand = conditions - atomic_x
    g_rand = g_sigma.subgraph(set(g_sigma.nodes()) - atomic_x)
    if not w_rand:
        return g_rand.ancestors_inclusive(y_rand), set()

    d_set = g_rand.ancestors_inclusive(y_rand | w_rand)
    g_d_under_w = g_rand.subgraph(d_set).remove_out_edges(w_rand)
    undirected_view = g_d_under_w.disorient()

    connected_to_y: set[Variable] = set()
    for outcome in y_rand:
        connected_to_y |= set(nx.node_connected_component(undirected_view, outcome))

    w_y = w_rand & connected_to_y
    a_set = g_rand.remove_out_edges(w_rand).ancestors_inclusive(y_rand | w_y)
    return a_set, w_y


def _resolve_surrogate_regimes(
    distributions: Sequence[SurrogateDistribution],
) -> list[Population | None]:
    """Assign deterministic, collision-free population labels to surrogate distributions."""
    used_names: set[str] = {d.regime.name for d in distributions if d.regime is not None}
    resolved: list[Population | None] = []
    for idx, dist in enumerate(distributions, start=1):
        if dist.regime is not None:
            resolved.append(dist.regime)
        elif dist.is_target_observational:
            resolved.append(None)
        else:
            if dist.intervened_variables:
                base = "sigma_" + "_".join(sorted(v.name for v in dist.intervened_variables))
            else:
                base = f"pi{idx}"
            candidate = base
            suffix = 1
            while candidate in used_names:
                suffix += 1
                candidate = f"{base}_{suffix}"
            used_names.add(candidate)
            resolved.append(Population(candidate))
    return resolved


def _make_probability(
    children: Iterable[Variable],
    parents: Iterable[Variable],
    regime: Population | None,
) -> Probability:
    child_set = frozenset(children)
    parent_set = frozenset(parents)
    dist = Distribution(children=child_set, parents=parent_set)
    if regime is None:
        return P(dist)
    return PopulationProbability(population=regime, distribution=dist)


def _identify_component_from_surrogate(
    component: frozenset[Variable],
    g_z: NxMixedGraph,
    regime: Population | None,
    ordering: Sequence[Variable] | None,
) -> Expression | None:
    """Attempt to identify Q[component] from P(V; sigma_Z) using IDENTIFY."""
    sample_node = next(iter(component))
    b_i = g_z.get_district(sample_node)
    if not component.issubset(b_i):  # pragma: no cover - invariant guaranteed by Lemma 2
        return None

    # Singleton district in G_{sigma_Z}: no bidirected edges, so Q[{v}] = P(v | Pa(v)).
    if len(b_i) == 1:
        v = next(iter(b_i))
        parents = set(g_z.directed.predecessors(v))
        return _make_probability({v}, parents, regime)

    # Restrict to the ancestral closure H = An(B_i)_{G_{sigma_Z}} so Q[H] = P(H; sigma_Z).
    h_set = g_z.ancestors_inclusive(b_i)
    h_graph = g_z.subgraph(h_set)
    h_order = _topological_sort_deterministic(h_graph, preferred=ordering)

    if set(b_i) == h_set:
        q_bi: Expression = _make_probability(h_set, (), regime)
    else:
        factors = [
            _make_probability({v}, h_order[:idx], regime)
            for idx, v in enumerate(h_order)
            if v in b_i
        ]
        q_bi = Product.safe(factors)

    return identify_district_variables(
        input_variables=set(component),
        input_district=set(b_i),
        district_probability=q_bi,
        graph=h_graph,
        ordering=h_order,
    )


def _replace_intervened_factor(
    intervention: SoftIntervention,
    policy_regime: Population,
) -> Expression:
    """Return soft policy factor Q[{X}; sigma_X] per Table 1 of [correa2020sigma]_."""
    return _make_probability({intervention.variable}, intervention.parents, policy_regime)


def _ordered_subset(variables: set[Variable], ordering: Sequence[Variable]) -> list[Variable]:
    return [v for v in ordering if v in variables]


def _prepare_surrogates(
    graph: NxMixedGraph,
    available_distributions: Sequence[SurrogateDistribution],
) -> list[tuple[SurrogateDistribution, NxMixedGraph, Population | None]]:
    resolved_regimes = _resolve_surrogate_regimes(available_distributions)
    entries: list[tuple[SurrogateDistribution, NxMixedGraph, Population | None]] = []
    for dist, regime in zip(available_distributions, resolved_regimes, strict=True):
        _validate_variables_in_graph(dist.discrepancies, graph, "discrepancies")
        entries.append((dist, intervened_graph(graph, dist.interventions), regime))
    return entries


def _identify_single_component(
    component: frozenset[Variable],
    surrogate_entries: Sequence[tuple[SurrogateDistribution, NxMixedGraph, Population | None]],
    ordering: Sequence[Variable] | None,
) -> Expression | None:
    for dist, g_z, regime in surrogate_entries:
        if (component & dist.intervened_variables) or (component & dist.discrepancies):
            continue
        candidate = _identify_component_from_surrogate(
            component=component,
            g_z=g_z,
            regime=regime,
            ordering=ordering,
        )
        if candidate is not None:
            return candidate
    return None


def _identify_components(
    components: Sequence[frozenset[Variable]],
    active_target: Mapping[Variable, SoftIntervention],
    surrogate_entries: Sequence[tuple[SurrogateDistribution, NxMixedGraph, Population | None]],
    policy_regime: Population,
    ordering: Sequence[Variable] | None,
    *,
    y_set: set[Variable],
    strict: bool,
) -> list[Expression] | None:
    x_set = set(active_target)
    component_factors: list[Expression] = []
    for comp in components:
        intervened_in_comp = comp & x_set
        if intervened_in_comp:
            # Every active atomic/conditional/stochastic X is a singleton district in G_{sigma_X}.
            for var in sorted(intervened_in_comp, key=lambda v: v.name):
                component_factors.append(
                    _replace_intervened_factor(active_target[var], policy_regime)
                )
            continue

        identified_factor = _identify_single_component(comp, surrogate_entries, ordering)
        if identified_factor is None:
            if strict:
                raise Unidentifiable(
                    f"Cannot identify C-component {sorted(comp, key=lambda v: v.name)} "
                    f"for query outcomes={sorted(y_set, key=lambda v: v.name)}."
                )
            return None
        component_factors.append(identified_factor)
    return component_factors


# docstr-coverage:excused `overload`
@overload
def sigma_gid(
    graph: NxMixedGraph,
    outcomes: Variable | Iterable[Variable],
    interventions: SoftIntervention | Iterable[SoftIntervention],
    available_distributions: Sequence[SurrogateDistribution],
    conditions: Variable | Iterable[Variable] | None = ...,
    *,
    strict: Literal[True],
    ordering: Sequence[Variable] | None = ...,
    policy_regime: Population = ...,
) -> Expression: ...


# docstr-coverage:excused `overload`
@overload
def sigma_gid(
    graph: NxMixedGraph,
    outcomes: Variable | Iterable[Variable],
    interventions: SoftIntervention | Iterable[SoftIntervention],
    available_distributions: Sequence[SurrogateDistribution],
    conditions: Variable | Iterable[Variable] | None = ...,
    *,
    strict: Literal[False] = ...,
    ordering: Sequence[Variable] | None = ...,
    policy_regime: Population = ...,
) -> Expression | None: ...


def sigma_gid(
    graph: NxMixedGraph,
    outcomes: Variable | Iterable[Variable],
    interventions: SoftIntervention | Iterable[SoftIntervention],
    available_distributions: Sequence[SurrogateDistribution],
    conditions: Variable | Iterable[Variable] | None = None,
    *,
    strict: bool = False,
    ordering: Sequence[Variable] | None = None,
    policy_regime: Population = POLICY_REGIME,
) -> Expression | None:
    r"""Identify a soft interventional query from arbitrary surrogate experiments (:math:`\sigma`-gID / :math:`\sigma`-TR).

    Implements Algorithm 1 of [correa2020sigmatr]_, which is sound and complete in
    :math:`O(n^4 z)` time for identifying :math:`P(\mathbf{y} \mid \mathbf{w}; \sigma_{\mathbf{X}})`
    from a collection :math:`\mathbb{Z}` of observational and (atomic or soft)
    experimental distributions, optionally across domains with discrepancies
    :math:`\Delta^k`.

    :param graph: Original ADMG :math:`\mathcal{G}` for the target domain.
    :param outcomes: Outcome variable(s) :math:`\mathbf{Y}`.
    :param interventions: Target intervention strategy :math:`\sigma_{\mathbf{X}}`
        (idle, atomic, conditional, or stochastic).
    :param available_distributions: Sequence of available observational and/or surrogate
        experimental distributions :math:`\mathbb{Z}`.
    :param conditions: Optional conditioning variable(s) :math:`\mathbf{W}` (disjoint
        from :math:`\mathbf{Y}`; may intersect :math:`\mathbf{X}`).
    :param strict: If ``True``, raise :class:`Unidentifiable` instead of returning ``None``.
    :param ordering: Optional preferred topological ordering of variables.
    :param policy_regime: Population label used for known soft/conditional policy
        factors :math:`P^*(x \mid pa^*_x)` (defaults to :data:`POLICY_REGIME`).
    :returns: A symbolic estimand :class:`~y0.dsl.Expression`, or ``None`` if
        unidentifiable and ``strict=False``.
    :raises ValueError: If inputs are invalid or any intervention creates a cycle.
    :raises Unidentifiable: If the query is not identifiable and ``strict=True``.

    >>> from y0.dsl import R, W, X, Y, Z
    >>> from y0.graph import NxMixedGraph
    >>> from y0.algorithm.identify.sigma_id import (
    ...     SoftIntervention,
    ...     SurrogateDistribution,
    ...     sigma_gid,
    ... )
    >>> g = NxMixedGraph.from_edges(
    ...     directed=[(R, W), (W, X), (X, Z), (Z, Y)],
    ...     undirected=[(R, W), (R, Y), (X, Y), (W, Z)],
    ... )
    >>> expr = sigma_gid(
    ...     graph=g,
    ...     outcomes=Y,
    ...     conditions=R,
    ...     interventions=SoftIntervention.stochastic(X, parents=[R]),
    ...     available_distributions=[
    ...         SurrogateDistribution.observational(),
    ...         SurrogateDistribution.from_interventions(
    ...             SoftIntervention.stochastic(Z, parents=[X])
    ...         ),
    ...     ],
    ... )
    >>> expr is not None
    True
    """
    _validate_admg(graph)
    y_set = _validate_variables_in_graph(outcomes, graph, "outcomes")
    if not y_set:
        raise ValueError("outcomes must be non-empty.")
    w_set = (
        _validate_variables_in_graph(conditions, graph, "conditions")
        if conditions is not None
        else set()
    )
    if y_set & w_set:
        raise ValueError("outcomes and conditions must be disjoint.")

    target_map = _normalize_interventions(interventions)
    g_sigma = intervened_graph(graph, target_map.values())
    active_target = {v: iv for v, iv in target_map.items() if not iv.is_idle}
    atomic_x = _atomic_variables(active_target)

    # Pre-validate all surrogate distributions and construct their intervened ADMGs.
    surrogate_entries = _prepare_surrogates(graph, available_distributions)

    # Line 1: Compute minimal ancestral set A and W_Y via Theorem 2 of [correa2020sigmatr]_.
    a_set, w_y = _compute_conditional_reduction(g_sigma, y_set, w_set, atomic_x)
    if not a_set:
        return One()
    g_sigma_a = g_sigma.subgraph(a_set)
    components = sorted(
        g_sigma_a.districts(),
        key=lambda comp: tuple(sorted(v.name for v in comp)),
    )

    # Lines 2-10: Identify each non-intervened C-component and replace intervened ones.
    component_factors = _identify_components(
        components=components,
        active_target=active_target,
        surrogate_entries=surrogate_entries,
        policy_regime=policy_regime,
        ordering=ordering,
        y_set=y_set,
        strict=strict,
    )
    if component_factors is None:
        return None

    # Lines 11-12: Combine Q[A; sigma_X] and marginalize/normalize.
    g_sigma_order = _topological_sort_deterministic(g_sigma_a, preferred=ordering)
    q_a = Product.safe(component_factors)

    y_rand = y_set - atomic_x
    num_sum_vars = a_set - y_rand - w_y
    numerator = Sum.safe(q_a, _ordered_subset(num_sum_vars, g_sigma_order))
    if not w_y:
        return numerator

    den_sum_vars = a_set - w_y
    denominator = Sum.safe(q_a, _ordered_subset(den_sum_vars, g_sigma_order))
    if numerator == denominator:
        return One()
    return Fraction(numerator, denominator)


# docstr-coverage:excused `overload`
@overload
def sigma_id(
    graph: NxMixedGraph,
    outcomes: Variable | Iterable[Variable],
    interventions: SoftIntervention | Iterable[SoftIntervention],
    conditions: Variable | Iterable[Variable] | None = ...,
    *,
    strict: Literal[True],
    ordering: Sequence[Variable] | None = ...,
    policy_regime: Population = ...,
) -> Expression: ...


# docstr-coverage:excused `overload`
@overload
def sigma_id(
    graph: NxMixedGraph,
    outcomes: Variable | Iterable[Variable],
    interventions: SoftIntervention | Iterable[SoftIntervention],
    conditions: Variable | Iterable[Variable] | None = ...,
    *,
    strict: Literal[False] = ...,
    ordering: Sequence[Variable] | None = ...,
    policy_regime: Population = ...,
) -> Expression | None: ...


def sigma_id(
    graph: NxMixedGraph,
    outcomes: Variable | Iterable[Variable],
    interventions: SoftIntervention | Iterable[SoftIntervention],
    conditions: Variable | Iterable[Variable] | None = None,
    *,
    strict: bool = False,
    ordering: Sequence[Variable] | None = None,
    policy_regime: Population = POLICY_REGIME,
) -> Expression | None:
    r"""Identify a soft interventional query from observational data (:math:`\sigma`-ID).

    Specializes :func:`sigma_gid` to observational input :math:`\mathbb{Z} = \{\sigma_\emptyset\}`,
    implementing the sound and complete soft identification algorithm from
    [correa2020sigma]_ and [correa2020sigmatr]_.

    :param graph: Original ADMG :math:`\mathcal{G}`.
    :param outcomes: Outcome variable(s) :math:`\mathbf{Y}`.
    :param interventions: Target intervention strategy :math:`\sigma_{\mathbf{X}}`.
    :param conditions: Optional conditioning variable(s) :math:`\mathbf{W}` (disjoint
        from :math:`\mathbf{Y}`; may intersect :math:`\mathbf{X}`).
    :param strict: If ``True``, raise :class:`Unidentifiable` instead of returning ``None``.
    :param ordering: Optional preferred topological ordering of variables.
    :param policy_regime: Population label used for known soft/conditional policy
        factors :math:`P^*(x \mid pa^*_x)` (defaults to :data:`POLICY_REGIME`).
    :returns: A symbolic estimand :class:`~y0.dsl.Expression`, or ``None`` if
        unidentifiable and ``strict=False``.
    :raises ValueError: If inputs are invalid or interventions create a cycle.
    :raises Unidentifiable: If the query is not identifiable and ``strict=True``.

    >>> from y0.dsl import W, X, Y, Z
    >>> from y0.graph import NxMixedGraph
    >>> from y0.algorithm.identify.sigma_id import SoftIntervention, sigma_id
    >>> g = NxMixedGraph.from_edges(directed=[(W, Z), (Z, X), (X, Y), (W, Y)], undirected=[(W, Z)])
    >>> estimand = sigma_id(g, outcomes=Y, interventions=SoftIntervention.stochastic(X, [W, Z]))
    >>> estimand is not None
    True
    """
    if strict:
        return sigma_gid(
            graph=graph,
            outcomes=outcomes,
            interventions=interventions,
            available_distributions=(SurrogateDistribution.observational(),),
            conditions=conditions,
            strict=True,
            ordering=ordering,
            policy_regime=policy_regime,
        )
    return sigma_gid(
        graph=graph,
        outcomes=outcomes,
        interventions=interventions,
        available_distributions=(SurrogateDistribution.observational(),),
        conditions=conditions,
        strict=False,
        ordering=ordering,
        policy_regime=policy_regime,
    )


def is_sigma_identifiable(
    graph: NxMixedGraph,
    outcomes: Variable | Iterable[Variable],
    interventions: SoftIntervention | Iterable[SoftIntervention],
    conditions: Variable | Iterable[Variable] | None = None,
) -> bool:
    r"""Return whether :math:`P(\mathbf{y} \mid \mathbf{w}; \sigma_{\mathbf{X}})` is identifiable from observational data.

    :param graph: Original ADMG :math:`\mathcal{G}`.
    :param outcomes: Outcome variable(s) :math:`\mathbf{Y}`.
    :param interventions: Target intervention strategy :math:`\sigma_{\mathbf{X}}`.
    :param conditions: Optional conditioning variable(s) :math:`\mathbf{W}`.
    :returns: ``True`` if identifiable from :math:`P(\mathbf{V})`, ``False`` otherwise.
    """
    return (
        sigma_id(
            graph=graph,
            outcomes=outcomes,
            interventions=interventions,
            conditions=conditions,
            strict=False,
        )
        is not None
    )


def is_sigma_gid_identifiable(
    graph: NxMixedGraph,
    outcomes: Variable | Iterable[Variable],
    interventions: SoftIntervention | Iterable[SoftIntervention],
    available_distributions: Sequence[SurrogateDistribution],
    conditions: Variable | Iterable[Variable] | None = None,
) -> bool:
    r"""Return whether :math:`P(\mathbf{y} \mid \mathbf{w}; \sigma_{\mathbf{X}})` is identifiable from surrogate distributions.

    :param graph: Original ADMG :math:`\mathcal{G}`.
    :param outcomes: Outcome variable(s) :math:`\mathbf{Y}`.
    :param interventions: Target intervention strategy :math:`\sigma_{\mathbf{X}}`.
    :param available_distributions: Sequence of available observational and/or surrogate
        experimental distributions :math:`\mathbb{Z}`.
    :param conditions: Optional conditioning variable(s) :math:`\mathbf{W}`.
    :returns: ``True`` if identifiable from ``available_distributions``, ``False`` otherwise.
    """
    return (
        sigma_gid(
            graph=graph,
            outcomes=outcomes,
            interventions=interventions,
            available_distributions=available_distributions,
            conditions=conditions,
            strict=False,
        )
        is not None
    )
