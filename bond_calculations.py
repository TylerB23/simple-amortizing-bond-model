"""Core financial calculations for the simple amortizing bond model."""

from __future__ import annotations
import calendar
import math
from datetime import date
from typing import Sequence
import numpy as np

DEFAULT_DENOMINATION = 5_000


def _truncate(value: float, decimals: int = 6) -> float:
    """Truncate a floating-point value to the given number of decimal places."""
    factor = 10**decimals
    # Round out sub-1e-12 IEEE 754 noise before truncating so e.g. 99.99999999999999 -> 100.0
    truncated = math.trunc(round(value, 12) * factor) / factor
    return 0.0 if truncated == 0.0 else truncated # makes -0.0 into 0.0


def compute_prefunded_fees(
    rev_after_dscr: Sequence[float] | np.ndarray,
    fees: Sequence[float] | np.ndarray,
) -> np.ndarray:
    """Compute prefunded fees for periods where post-DSCR revenue cannot cover ongoing fees.

    Args:
        rev_after_dscr: Revenue available per period after applying the DSCR.
        fees: Ongoing fees due in each period.

    Returns:
        1D NumPy array of non-positive amounts representing fees covered by prefunding.
    """
    rev_arr = np.asarray(rev_after_dscr, dtype=float)
    fees_arr = np.asarray(fees, dtype=float)
    prefunded = np.maximum(-fees_arr, np.minimum(0.0, rev_arr - fees_arr))
    return np.where(prefunded == 0.0, 0.0, prefunded)


def compute_first_bond_year(closing: date, maturity: date) -> date:
    """Determine the first bond year end date following closing, matching maturity's month/day."""
    after_closing = (maturity.month, maturity.day) > (closing.month, closing.day)
    init_year = closing.year if after_closing else closing.year + 1
    day = (
        28
        if maturity.month == 2 and maturity.day == 29 and not calendar.isleap(init_year)
        else maturity.day
    )
    return date(init_year, maturity.month, day)


def _round_down_denomination(amount: float, denomination: int = DEFAULT_DENOMINATION) -> float:
    """Round a dollar amount down to the nearest bond denomination, floored at zero."""
    if amount <= 0:
        return 0.0
    return float(np.floor(amount / denomination) * denomination)


def dates_and_periods(
    closing: date,
    first_bond_year: date,
    maturity: date,
) -> tuple[float, int]:
    """Calculate the initial stub period fraction and total number of annual periods.

    Uses 30/360 (US) day-count convention for the stub period between `closing`
    and `first_bond_year`.

    Args:
        closing: The date the bond closes.
        first_bond_year: The end date of the first bond year (first principal payment).
        maturity: The date of the final payment on the bond.

    Returns:
        A tuple `(stub_period, num_periods)` where `stub_period` is the fraction of
        a year in the first period and `num_periods` is the total number of annual
        periods including the stub period.
    """
    d1 = min(closing.day, 30)
    d2 = 30 if d1 == 30 and first_bond_year.day == 31 else first_bond_year.day

    stub_period = (
        360 * (first_bond_year.year - closing.year)
        + 30 * (first_bond_year.month - closing.month)
        + (d2 - d1)
    ) / 360

    num_periods = maturity.year - first_bond_year.year + 1
    return stub_period, num_periods


def solve_model_arbitrary_revenue(
    num_periods: int,
    stub_period: float,
    rev_vector: Sequence[float] | np.ndarray,
    cpn: float,
    capi: bool = True,
    denomination: int = DEFAULT_DENOMINATION,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve a bond sizing model backwards from an arbitrary revenue curve.

    Args:
        num_periods: Total number of periods in the bond model.
        stub_period: Fraction of a year for the first period.
        rev_vector: Revenue amounts available per period (after DSCR and fees).
        cpn: Annual coupon rate as a decimal (e.g., 0.05 for 5%).
        capi: If True, restrict total capitalized interest to the IRS 3-year limit.
        denomination: Minimum bond denomination for principal rounding.

    Returns:
        A tuple `(principal, interest, cap_int)` of 1D NumPy arrays containing
        principal paid, interest payments, and budgeted capitalized interest
        (negative values represent interest funded by capitalized interest).
    """
    if num_periods <= 0:
        raise ValueError("num_periods must be positive.")

    principal = np.zeros(num_periods, dtype=float)
    interest = np.zeros(num_periods, dtype=float)
    cap_int = np.zeros(num_periods, dtype=float)

    # Final period: no subsequent interest to carry
    principal[-1] = _round_down_denomination(rev_vector[-1] / (1 + cpn), denomination)
    interest[-1] = principal[-1] * cpn
    cap_int[-1] = max(-interest[-1], min(0.0, rev_vector[-1] - interest[-1]))

    if num_periods == 1:
        principal[0] = _round_down_denomination(
            rev_vector[0] / (1 + cpn * stub_period), denomination
        )
        interest[0] = principal[0] * cpn * stub_period
        cap_int[0] = max(-interest[0], min(0.0, rev_vector[0] - interest[0]))
    else:
        # Solve backwards for full periods (excluding stub period at index 0)
        for i in range(num_periods - 2, 0, -1):
            principal[i] = _round_down_denomination(
                (rev_vector[i] - interest[i + 1]) / (1 + cpn), denomination
            )
            interest[i] = interest[i + 1] + principal[i] * cpn
            cap_int[i] = max(-interest[i], min(0.0, rev_vector[i] - interest[i]))

        # First period adjusted for stub_period
        principal[0] = _round_down_denomination(
            (rev_vector[0] - interest[1] * stub_period) / (1 + cpn * stub_period),
            denomination,
        )
        interest[0] = (interest[1] + principal[0] * cpn) * stub_period
        cap_int[0] = max(-interest[0], min(0.0, rev_vector[0] - interest[0]))

    if capi:
        total_capi = -np.cumsum(cap_int)
        irs_limit = 3 * cpn * np.sum(principal)
        for i in range(num_periods):
            if total_capi[i] > irs_limit:
                prev_total = total_capi[i - 1] if i > 0 else 0.0
                capped = -max(irs_limit - prev_total, 0.0)
                cap_int[i] = 0.0 if capped == 0.0 else capped # makes -0.0 into 0.0

    cap_int = np.where(cap_int == 0.0, 0.0, cap_int)
    return principal, interest, cap_int


# TODO: allow user to select compounding frequency
def pricing(cpn: float, yld: float, num_periods: float) -> float:
    """Calculate bond price per $100 face value, assuming semiannual compounding.

    Args:
        cpn: Annual coupon rate as a decimal.
        yld: Annual yield to worst as a decimal.
        num_periods: Number of annual periods in the model.

    Returns:
        Bond price per $100 of face value, truncated to 6 decimal places.
    """
    if cpn == yld:
        return 100.0
    if yld == 0:
        return _truncate(100.0 + 100.0 * cpn * num_periods, 6)

    discount = 1.0 / (1.0 + yld / 2.0)
    n_semiannual = 2.0 * num_periods
    discount_n = discount**n_semiannual
    price = (
        100.0 * discount_n
        + (100.0 * cpn / 2.0) * (discount / (1.0 - discount)) * (1.0 - discount_n)
    )
    return _truncate(float(price), 6)


def sources_and_uses(
    principal: Sequence[float] | np.ndarray,
    interest: Sequence[float] | np.ndarray,
    capi: Sequence[float] | np.ndarray,
    price: float,
    coi: float,
    dsrf: bool,
    prefunded_fees: Sequence[float] | np.ndarray | None = None,
) -> tuple[dict[str, float], dict[str, float]]:
    """Compute the sources and uses of funds for a bond issuance.

    Args:
        principal: Principal amounts paid each period.
        interest: Interest payments for each period.
        capi: Capitalized interest amounts for each period (non-positive).
        price: Dollar price of the bonds per $100 face value.
        coi: Cost of issuance expressed as a decimal fraction of par.
        dsrf: Whether a debt service reserve fund is included.
        prefunded_fees: Optional prefunded fee amounts per period (non-positive).

    Returns:
        A tuple `(sources, uses)` of dictionaries mapping line-item names to dollar amounts.
    """
    par = float(np.sum(principal))
    premium_discount = par * (price / 100.0 - 1.0)
    premium_discount = 0.0 if premium_discount == 0.0 else premium_discount

    coi_amt = par * coi
    debt_service = np.asarray(principal) + np.asarray(interest)
    reserve_amt = (
        float(min(0.1 * par, 1.25 * np.average(debt_service), np.max(debt_service)))
        if dsrf
        else 0.0
    )

    total_capi = float(-np.sum(capi))
    total_capi = 0.0 if total_capi == 0.0 else total_capi # makes -0.0 into 0.0

    total_prefunded_fees = float(-np.sum(prefunded_fees)) if prefunded_fees is not None else 0.0
    total_prefunded_fees = 0.0 if total_prefunded_fees == 0.0 else total_prefunded_fees

    proceeds = par + premium_discount - coi_amt - reserve_amt - total_capi - total_prefunded_fees

    sources = {
        "Par": par,
        "Premium (Discount)": premium_discount,
    }
    uses = {
        "Net Proceeds": proceeds,
        "Cost of Issuance": coi_amt,
        "Debt Service Reserve Fund": reserve_amt,
        "Capitalized Interest": total_capi,
        "Prefunded Fees": total_prefunded_fees,
    }

    return sources, uses
