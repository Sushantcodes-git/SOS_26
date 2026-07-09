"""
Cost model for the CSTR:
1. CAPEX
2. OPEX
3. Total Cost
"""

from simulator import CSTR


class CostModel:

    def __init__(self):

        # Capital cost coefficient
        self.capex_coeff = 1200

        # Operating cost coefficient
        self.opex_coeff = 500

    def capex(self, V):

        """
        Equipment cost correlation
        """

        return self.capex_coeff * (V ** 0.6)

    def opex(self, F):

        """
        Operating cost
        """

        return self.opex_coeff * F

    def total_cost(self, V, F):

        """
        Returns normalized cost
        """

        reactor = CSTR(V=V, F=F)

        t, CA, T = reactor.simulate()

        conversion = (reactor.CA0 - CA[-1]) / reactor.CA0

        if conversion <= 1e-6:
            return 1e12

        capex = self.capex(V)

        opex = self.opex(F)

        total = (capex + opex) / conversion

        return total

    def breakdown(self, V, F):

        reactor = CSTR(V=V, F=F)

        t, CA, T = reactor.simulate()

        conversion = (reactor.CA0 - CA[-1]) / reactor.CA0

        capex = self.capex(V)

        opex = self.opex(F)

        total = (capex + opex) / conversion

        return {

            "CAPEX": capex,

            "OPEX": opex,

            "Conversion": conversion,

            "Total Cost": total

        }