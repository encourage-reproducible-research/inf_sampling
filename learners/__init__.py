# -----------------------------------------------------------------------------
# MIT License
#
# Copyright (c) 2024 Ontolearn Team
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
# -----------------------------------------------------------------------------

"""
Concept Learning Algorithms Module
===================================

This module provides various concept learning algorithms for ontology engineering and OWL class expression learning.

Available Neural Learners:
    - NCES, NCES2: Neural concept-expression search variants. These rely on
      neural encoders or learned scorers to propose and rank candidate
      class expressions.

    - ROCES: A hybrid/refinement-based approach that combines ranking,
      coverage estimation, and refinement operators to discover candidate
      expressions efficiently. Extension of NCES2.
"""


from .nces import NCES
from .nces2 import NCES2
from .roces import ROCES

__all__ = [
    'NCES',
    'NCES2',
    'ROCES'
]
