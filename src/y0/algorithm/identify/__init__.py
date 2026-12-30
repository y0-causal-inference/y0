r"""Identification algorithms.

################
 Identification
################

====================== ========================================================
Algorithm              Implementation
====================== ========================================================
ID [shpitser2006]_     :mod:`y0.algorithm.identify.id_std`
Tian ID [tian03a]_     :mod:`y0.algorithm.tian_id`
IDC [shpitser2008]_    :mod:`y0.algorithm.identify.idc`
ID* [shpitser2012]_    :mod:`y0.algorithm.identify.id_star`
IDC* [shpitser2012]_   :mod:`y0.algorithm.identify.idc_star`
Cyclic ID [forre2019]_ :mod:`y0.algorithm.identify.cyclic_id`
:math:`\sigma`-ID      :mod:`y0.algorithm.identify.sigma_id`
[correa2020sigma]_
:math:`\sigma`-gID     :mod:`y0.algorithm.identify.sigma_id`
[correa2020sigmatr]_
gID [correa2019]_      `Issue #72
                       <https://github.com/y0-causal-inference/y0/issues/72>`_
gID* [correa2021]_     `Issue #121
                       <https://github.com/y0-causal-inference/y0/issues/121>`_
Data ID [nabi2020]_    `Issue #73
                       <https://github.com/y0-causal-inference/y0/issues/73>`_
====================== ========================================================

This table partially draws from [tikka2021]_, which made a nice review of
non-counterfactual identification methods.

###########
 Transport
###########

=============================== ============================================
Algorithm                       Implementation
=============================== ============================================
Surrogate Outcomes [tikka2018]_ :mod:`y0.algorithm.transport`
Transportability [correa2020]_  :mod:`y0.algorithm.transport`
Counterfactual Transportability :mod:`y0.algorithm.counterfactual_transport`
[correa2022]_
=============================== ============================================

.. [shpitser2006] `Identification of joint interventional distributions in recursive
    semi-Markovian causal models <https://dl.acm.org/doi/10.5555/1597348.1597382>`_

.. [shpitser2008] `Complete Identification Methods for the Causal Hierarchy
    <https://www.jmlr.org/papers/v9/shpitser08a.html>`_

.. [shpitser2012] https://dl.acm.org/doi/10.5555/1597348.1597382

.. [tikka2018] https://arxiv.org/abs/1806.07172

.. [correa2020] `General Transportability: Synthesis of Experiments from Heterogeneous
    Domains <https://causalai.net/r53.pdf>`_

.. [correa2022] `Counterfactual Transportability: A Formal Approach
    <https://causalai.net/r82.pdf>`_

.. [forre2019] `Causal Calculus in the Presence of Cycles, Latent Confounders and
    Selection Bias <https://arxiv.org/abs/1901.00433v2>`_

.. [nabi2020] `Full Law Identification In Graphical Models Of Missing Data: Completeness
    Results <https://arxiv.org/abs/2004.04872>`_

.. [correa2019] `General Identifiability with Arbitrary Surrogate Experiments
    <https://causalai.net/r46.pdf>`_

.. [correa2021] `Nested Counterfactual Identification from Arbitrary Surrogate
    Experiments <https://causalai.net/r79.pdf>`_

.. [correa2020sigma] Correa, J. D., & Bareinboim, E. (2020).
    `A Calculus for Stochastic Interventions: Causal Effect Identification and Surrogate
    Experiments <https://causalai.net/r55.pdf>`_. Proceedings of the 34th AAAI
    Conference on Artificial Intelligence (AAAI 2020).

.. [correa2020sigmatr] Correa, J. D., & Bareinboim, E. (2020).
    `General Transportability of Soft Interventions: Completeness Results
    <https://proceedings.neurips.cc/paper/2020/file/7b497aa1b2a83ec63d1777a88676b0c2-Paper.pdf>`_.
    Advances in Neural Information Processing Systems 33 (NeurIPS 2020).

.. [tikka2021] `Causal Effect Identification from Multiple Incomplete Data Sources: A
    General Search-based Approach <https://arxiv.org/pdf/1902.01073.pdf>`_
"""

from .api import identify_outcomes
from .cyclic_id import cyclic_id
from .id_c import idc
from .id_star import id_star
from .id_std import identify
from .idc_star import idc_star
from .sigma_id import (
    POLICY_REGIME,
    InterventionType,
    SoftIntervention,
    SurrogateDistribution,
    intervened_graph,
    is_sigma_gid_identifiable,
    is_sigma_identifiable,
    sigma_gid,
    sigma_id,
    sigma_rule_1_applies,
    sigma_rule_2_applies,
    sigma_rule_3_applies,
)
from .utils import Identification, Query, Unidentifiable

__all__ = [
    "POLICY_REGIME",
    "Identification",
    "InterventionType",
    "Query",
    "SoftIntervention",
    "SurrogateDistribution",
    "Unidentifiable",
    "cyclic_id",
    "id_star",
    "idc",
    "idc_star",
    "identify",
    "identify_outcomes",
    "intervened_graph",
    "is_sigma_gid_identifiable",
    "is_sigma_identifiable",
    "sigma_gid",
    "sigma_id",
    "sigma_rule_1_applies",
    "sigma_rule_2_applies",
    "sigma_rule_3_applies",
]
