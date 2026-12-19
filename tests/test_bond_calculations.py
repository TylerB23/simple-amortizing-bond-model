"""Unit tests for bond_calculations.py."""

from datetime import date

import numpy as np
import pytest

from bond_calculations import (
    compute_first_bond_year,
    compute_prefunded_fees,
    dates_and_periods,
    pricing,
    solve_model_arbitrary_revenue,
    sources_and_uses,
)


class TestComputeFirstBondYear:
    def test_maturity_month_after_closing_uses_same_year(self):
        closing = date(2026, 3, 15)
        maturity = date(2056, 9, 1)
        assert compute_first_bond_year(closing, maturity) == date(2026, 9, 1)

    def test_maturity_month_before_closing_uses_next_year(self):
        closing = date(2026, 10, 15)
        maturity = date(2056, 5, 1)
        assert compute_first_bond_year(closing, maturity) == date(2027, 5, 1)

    def test_same_month_day_after_closing_uses_same_year(self):
        closing = date(2026, 6, 1)
        maturity = date(2056, 6, 15)
        assert compute_first_bond_year(closing, maturity) == date(2026, 6, 15)

    def test_same_month_and_day_uses_next_year(self):
        closing = date(2026, 6, 15)
        maturity = date(2056, 6, 15)
        assert compute_first_bond_year(closing, maturity) == date(2027, 6, 15)

    def test_feb_29_maturity_non_leap_target_year_falls_back_to_feb_28(self):
        closing = date(2026, 7, 1)
        maturity = date(2056, 2, 29)
        assert compute_first_bond_year(closing, maturity) == date(2027, 2, 28)

    def test_feb_29_maturity_leap_target_year_keeps_feb_29(self):
        closing = date(2027, 7, 1)
        maturity = date(2056, 2, 29)
        assert compute_first_bond_year(closing, maturity) == date(2028, 2, 29)


class TestDatesAndPeriods:
    def test_full_year_stub(self):
        closing = date(2026, 7, 1)
        first_bond_year = date(2027, 7, 1)
        maturity = date(2056, 7, 1)

        stub, num_periods = dates_and_periods(closing, first_bond_year, maturity)
        assert stub == pytest.approx(1.0)
        assert num_periods == 30

    def test_half_year_stub(self):
        closing = date(2026, 1, 1)
        first_bond_year = date(2026, 7, 1)
        maturity = date(2036, 7, 1)

        stub, num_periods = dates_and_periods(closing, first_bond_year, maturity)
        assert stub == pytest.approx(0.5)
        assert num_periods == 11

    def test_30_360_us_day_31_to_day_31(self):
        closing = date(2026, 1, 31)
        first_bond_year = date(2026, 7, 31)
        maturity = date(2030, 7, 31)

        stub, num_periods = dates_and_periods(closing, first_bond_year, maturity)
        assert stub == pytest.approx(0.5)
        assert num_periods == 5

    def test_30_360_us_day_30_to_day_31(self):
        closing = date(2026, 4, 30)
        first_bond_year = date(2026, 7, 31)
        maturity = date(2030, 7, 31)

        stub, num_periods = dates_and_periods(closing, first_bond_year, maturity)
        assert stub == pytest.approx(0.25)
        assert num_periods == 5


class TestSolveModelArbitraryRevenue:
    @pytest.mark.parametrize("bad_periods", [0, -1, -5])
    def test_non_positive_periods_raises(self, bad_periods):
        with pytest.raises(ValueError, match="num_periods must be positive"):
            solve_model_arbitrary_revenue(bad_periods, 1.0, [1_000_000.0], 0.05)

    def test_single_period_with_stub(self):
        principal, interest, cap_int = solve_model_arbitrary_revenue(
            num_periods=1,
            stub_period=0.5,
            rev_vector=[100_000.0],
            cpn=0.05,
        )
        # 100_000 / (1 + 0.05 * 0.5) = 97_560.97 -> rounds down to 95_000
        assert principal.tolist() == [95_000.0]
        assert interest.tolist() == pytest.approx([95_000.0 * 0.05 * 0.5])
        assert cap_int.tolist() == [0.0]

    def test_multi_period_denomination_and_debt_service_constraint(self):
        num_periods = 10
        rev = np.full(num_periods, 1_000_000.0)
        principal, interest, cap_int = solve_model_arbitrary_revenue(
            num_periods=num_periods,
            stub_period=0.5,
            rev_vector=rev,
            cpn=0.05,
        )
        assert np.all(principal % 5_000 == 0)
        assert np.all(principal >= 0)
        assert np.all(cap_int == 0.0)
        # Debt service in every period should not exceed available revenue
        assert np.all(principal + interest <= rev + 1e-9)
        # Full-year interest decreases as principal amortizes
        assert np.all(np.diff(interest[1:]) <= 0)

    def test_zero_revenue_gives_zero_principal(self):
        principal, interest, cap_int = solve_model_arbitrary_revenue(
            num_periods=5,
            stub_period=1.0,
            rev_vector=np.zeros(5),
            cpn=0.05,
        )
        assert np.all(principal == 0.0)
        assert np.all(interest == 0.0)
        assert np.all(cap_int == 0.0)

    def test_capi_irs_limit_caps_capitalized_interest(self):
        # First 4 years have zero revenue; later years support principal
        rev = [0.0, 0.0, 0.0, 0.0, 1_000_000.0, 1_000_000.0]
        p_capped, _, capi_capped = solve_model_arbitrary_revenue(
            num_periods=6, stub_period=1.0, rev_vector=rev, cpn=0.05, capi=True
        )
        _, _, capi_uncapped = solve_model_arbitrary_revenue(
            num_periods=6, stub_period=1.0, rev_vector=rev, cpn=0.05, capi=False
        )
        irs_limit = 3 * 0.05 * np.sum(p_capped)
        assert -np.sum(capi_capped) <= irs_limit + 1e-9
        assert -np.sum(capi_uncapped) > irs_limit

    def test_custom_denomination(self):
        principal, _, _ = solve_model_arbitrary_revenue(
            num_periods=1,
            stub_period=1.0,
            rev_vector=[12_345.0],
            cpn=0.0,
            denomination=1_000,
        )
        assert principal.tolist() == [12_000.0]

    def test_cap_int_bounded_by_interest_when_revenue_is_negative(self):
        # Even if negative revenue is passed directly, cap_int should not exceed -interest
        principal, interest, cap_int = solve_model_arbitrary_revenue(
            num_periods=3,
            stub_period=1.0,
            rev_vector=[-1_500.0, -1_500.0, 1_000_000.0],
            cpn=0.05,
            capi=False,
        )
        assert np.all(cap_int >= -interest)
        assert np.all(cap_int[:2] == -interest[:2])


class TestComputePrefundedFees:
    def test_sufficient_revenue_requires_no_prefunding(self):
        pf = compute_prefunded_fees([10_000.0, 5_000.0], [1_500.0, 1_500.0])
        assert pf.tolist() == [0.0, 0.0]
        assert not np.signbit(pf[0])

    def test_partial_and_zero_revenue_prefund_shortfall(self):
        pf = compute_prefunded_fees([500.0, 0.0, -100.0], [1_500.0, 1_500.0, 1_500.0])
        assert pf.tolist() == [-1_000.0, -1_500.0, -1_500.0]


class TestPricing:
    def test_par_bond_when_coupon_equals_yield(self):
        assert pricing(0.05, 0.05, 10) == 100.0
        assert pricing(0.02, 0.02, 4) == 100.0
        assert pricing(0.05, 0.05, 31) == 100.0

    def test_zero_yield_returns_undiscounted_cash_flows(self):
        # 100 face + 10 years * 5% coupon * 100 = 150
        assert pricing(0.05, 0.0, 10) == pytest.approx(150.0)

    def test_premium_when_coupon_above_yield(self):
        assert pricing(0.06, 0.04, 10) > 100.0

    def test_discount_when_coupon_below_yield(self):
        assert pricing(0.04, 0.06, 10) < 100.0

    def test_known_semiannual_price_truncated_to_6_decimals(self):
        # 5% coupon, 6% yield, 10 years (20 semiannual periods at 3% per period, $2.50 coupon)
        raw = 2.5 * (1 - 1.03**-20) / 0.03 + 100 * 1.03**-20
        expected = int(raw * 1_000_000) / 1_000_000
        assert pricing(0.05, 0.06, 10) == expected


class TestSourcesAndUses:
    def test_sources_equal_uses(self):
        principal = np.array([100_000.0, 105_000.0, 110_000.0])
        interest = np.array([15_750.0, 10_750.0, 5_500.0])
        capi = np.array([-5_000.0, 0.0, 0.0])

        sources, uses = sources_and_uses(
            principal=principal,
            interest=interest,
            capi=capi,
            price=102.5,
            coi=0.02,
            dsrf=True,
        )
        assert sum(sources.values()) == pytest.approx(sum(uses.values()))
        assert uses["Capitalized Interest"] == pytest.approx(5_000.0)
        assert uses["Cost of Issuance"] == pytest.approx(0.02 * 315_000.0)

    def test_dsrf_disabled_sets_reserve_to_zero(self):
        principal = np.array([100_000.0, 100_000.0])
        interest = np.array([10_000.0, 5_000.0])
        capi = np.zeros(2)

        _, uses = sources_and_uses(
            principal=principal,
            interest=interest,
            capi=capi,
            price=100.0,
            coi=0.01,
            dsrf=False,
        )
        assert uses["Debt Service Reserve Fund"] == 0.0

    def test_dsrf_three_prong_minimum(self):
        principal = np.array([500_000.0, 500_000.0])
        interest = np.array([50_000.0, 25_000.0])
        capi = np.zeros(2)
        par = 1_000_000.0
        ds = principal + interest
        expected_dsrf = min(0.1 * par, 1.25 * np.average(ds), np.max(ds))

        _, uses = sources_and_uses(
            principal=principal,
            interest=interest,
            capi=capi,
            price=100.0,
            coi=0.0,
            dsrf=True,
        )
        assert uses["Debt Service Reserve Fund"] == pytest.approx(expected_dsrf)

    def test_prefunded_fees_included_and_no_negative_zero(self):
        import math

        principal = np.array([100_000.0, 100_000.0])
        interest = np.array([5_000.0, 5_000.0])
        capi = np.zeros(2)
        prefunded_fees = np.array([-1_500.0, 0.0])

        sources, uses = sources_and_uses(
            principal=principal,
            interest=interest,
            capi=capi,
            price=100.0,
            coi=0.0,
            dsrf=False,
            prefunded_fees=prefunded_fees,
        )
        assert uses["Prefunded Fees"] == 1_500.0
        assert uses["Capitalized Interest"] == 0.0
        assert not math.copysign(1.0, uses["Capitalized Interest"]) < 0
        assert sum(sources.values()) == pytest.approx(sum(uses.values()))
