"""Pendelluft quantification module.

This module contains the implementation of six pendelluft quantification methods. Five methods are based on previously
published pendelluft quantification methods and were identified in a literature review by Jonkman et al. (DOI:
[10.1088/1361-6579/ae7d81](https://doi.org/10.1088/1361-6579/ae7d81)).

The methods were implemented in Python to compare their performance and to provide a standardized interface for
pendelluft quantification, as described by Francovich et al. (DOI:
[10.1186/s13054-026-06510-y](https://doi.org/10.1186/s13054-026-06510-y)). Each method is implemented as a separate
class, named after the first author of the corresponding publication that introduced it. An additional sixth method was
developed as a complementary approach to the method described by Adler et al. While the Adler method quantifies
pendelluft in the source regions and calls this the fraction of reverse impedance change (FRIC), the complementary
method quantifies it in the destination regions and is therefore referred to as the destination-FRIC (dFRIC).

For each method, pendelluft values are calculated on a breath-by-breath basis. The module returns results in the same
structured format (`PendelluftResult`) for each method.
"""

from eitprocessing.parameters.pendelluft._shared import PendelluftResult
from eitprocessing.parameters.pendelluft.adler import PendelluftAdler, PendelluftDFRIC
from eitprocessing.parameters.pendelluft.coppadoro import PendelluftCoppadoro
from eitprocessing.parameters.pendelluft.cornejo import PendelluftCornejo
from eitprocessing.parameters.pendelluft.menga import PendelluftMenga
from eitprocessing.parameters.pendelluft.sang import PendelluftSang

__all__ = [
    "PendelluftAdler",
    "PendelluftCoppadoro",
    "PendelluftCornejo",
    "PendelluftDFRIC",
    "PendelluftMenga",
    "PendelluftResult",
    "PendelluftSang",
]
