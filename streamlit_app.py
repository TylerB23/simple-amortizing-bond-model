"""Streamlit GUI for the Simple Bond Modeling App."""

# TODO: Add bond year ending and revenue available to DS chart
# TODO: Add a totals row at bottom of DS chart
# TODO: swap from matplotlib to pyplot so the chart can be interactive
# TODO: Add a simple utility to generate a revenue curve with constant growth
# TODO: develop full list of warnings, organize them together in the code
# TODO: add box for user to change principal denomination

from __future__ import annotations
from datetime import date
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from dateutil.relativedelta import relativedelta
from matplotlib import ticker

from bond_calculations import (
    compute_first_bond_year,
    compute_prefunded_fees,
    dates_and_periods,
    pricing,
    solve_model_arbitrary_revenue,
    sources_and_uses,
)

DEFAULT_ANNUAL_FEE = 1_500.0
DEFAULT_ANNUAL_REVENUE = 1_000_000.0
BAR_WIDTH_DAYS = 270


def render_header() -> None:
    """Render the app title and introductory description."""
    st.markdown("# Simple Bond Modeling App, v2.5")
    st.markdown(
        """This is a simple app for putting together fully amortizing muni
    bond models. The _Inputs_ section below includes all the parameters for the
    model, and the _Outputs_ section summarizes the results. This app is designed to
    size bonds around a revenue curve, rather than around a desired project
    fund. I built this because I wanted a faster alternative for quickly mocking
    up bond models than building them in Excel. This interactive app lets the
    user see how the results change as the parameters change quickly and easily.
    Play around with the parameters below - including revenue available to pay the
    bonds - to see how the sources and uses change."""
    )
    st.markdown(
        """This is version 2.5, which made many small bug fixes and improvements.
        That includes persistent state so updating closing/maturity dates doesn't
        reset the revenue, more explicit error catching and warning messages for
        the user, and correct handling of leap years, among other things.
        This version also breaks out prefunded fees from capitalized interest.
    """
    )
    st.markdown("## Inputs")
    st.divider()


def _render_annual_editor(
    bond_years: list[date],
    value_col: str,
    default_value: float,
    store_key: str,
    editor_prefix: str,
) -> pd.DataFrame:
    """Render an annual data_editor backed by st.session_state keyed by date."""
    if store_key not in st.session_state:
        st.session_state[store_key] = {}

    store: dict[date, float] = st.session_state[store_key]
    initial_df = pd.DataFrame(
        {
            "Bond Year Ending": bond_years,
            value_col: [store.get(d, default_value) for d in bond_years],
        }
    )

    # Scope the widget key to the current date range so row-index diffs from a
    # previous date range aren't re-applied when bond_years shifts or resizes.
    editor_key = f"{editor_prefix}_{bond_years[0]}_{bond_years[-1]}_{len(bond_years)}"
    edited_df = st.data_editor(
        initial_df,
        key=editor_key,
        height="stretch",
        column_config={
            "Bond Year Ending": st.column_config.DateColumn(
                disabled=True, format="MM/DD/YYYY"
            ),
            value_col: st.column_config.NumberColumn(
                required=True, format="dollar", step=0.01
            ),
        },
    )

    store.update(zip(edited_df["Bond Year Ending"], edited_df[value_col]))
    return edited_df


def render_inputs() -> dict:
    """Render all input widgets and return the collected model parameters."""
    inputcol1, inputcol2 = st.columns(2, gap="medium")

    with inputcol1:
        closing = st.date_input("Closing Date", format="MM/DD/YYYY")
        init_byr = date.today().replace(day=1) + relativedelta(months=+6)
        init_mty = init_byr + relativedelta(years=+30)
        maturity = st.date_input("Final Maturity", value=init_mty, format="MM/DD/YYYY")

        if maturity <= closing:
            st.error("Final Maturity must be after the Closing Date.")
            st.stop()

        first_bond_year = compute_first_bond_year(closing, maturity)
        stub_period, num_periods = dates_and_periods(closing, first_bond_year, maturity)
        bond_years = [first_bond_year + relativedelta(years=+i) for i in range(num_periods)]

        dscr = st.number_input("Debt Service Coverage Ratio", min_value=1.0, value=1.25, step=0.01)

        with st.popover("Input Ongoing Expenses?"):
            fees = _render_annual_editor(
                bond_years=bond_years,
                value_col="Fees",
                default_value=DEFAULT_ANNUAL_FEE,
                store_key="fee_by_date",
                editor_prefix="fee_editor",
            )

    with inputcol2:
        cpn = st.slider(
            "Coupon Rate (Percent)",
            min_value=0.0,
            max_value=20.0,
            value=5.0,
            step=0.125,
            format="%.3f%%",
        )
        yld = st.slider(
            "Yield (Percent)",
            min_value=0.0,
            max_value=20.0,
            value=5.0,
            step=0.125,
            format="%.3f%%",
        )
        coi = st.slider(
            "Total Cost of Issuance (Percent)",
            min_value=0.0,
            max_value=20.0,
            value=2.5,
            step=0.125,
            format="%.3f%%",
        )
        dsrf = st.checkbox("Include Reserve Fund?", value=True)
        capi_toggle = st.checkbox("Respect IRS Cap-I Limit?", value=True)

    st.markdown("#### Initial Revenues")
    rev_table = _render_annual_editor(
        bond_years=bond_years,
        value_col="Revenue Available",
        default_value=DEFAULT_ANNUAL_REVENUE,
        store_key="rev_by_date",
        editor_prefix="rev_editor",
    )

    st.divider()

    return {
        "stub_period": stub_period,
        "num_periods": num_periods,
        "dscr": dscr,
        "fees": fees,
        "cpn": cpn,
        "yld": yld,
        "coi": coi,
        "dsrf": dsrf,
        "capi_toggle": capi_toggle,
        "rev_table": rev_table,
    }


def render_debt_service_chart(
    dates: pd.Series,
    debt_service: dict[str, np.ndarray],
    max_revenue: float,
) -> None:
    """Plot stacked annual debt service components."""
    fig, ax = plt.subplots()
    bottom = np.zeros(len(dates))

    for label, amount in debt_service.items():
        ax.bar(dates, amount, BAR_WIDTH_DAYS, label=label, bottom=bottom)
        bottom += amount

    ax.set_ylim(0, max(max_revenue, 1.0) * 1.1)
    fig.autofmt_xdate()
    ax.yaxis.set_major_formatter(ticker.StrMethodFormatter("${x:,.0f}"))
    ax.set_xlabel("Bond Year")
    ax.set_ylabel("Total Debt Service ($)")
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 0.8),
        ncol=2,
        fancybox=True,
        shadow=True,
    )

    st.pyplot(fig)
    plt.close(fig)


def render_tables_and_downloads(
    sources: dict[str, float],
    uses: dict[str, float],
    debt_service: dict[str, np.ndarray],
) -> None:
    """Render Sources & Uses and Debt Service tables along with CSV download buttons."""
    st.markdown("### Sources & Uses and Debt Service")

    sources_df = pd.DataFrame.from_dict(sources, orient="index", columns=["Amount"])
    uses_df = pd.DataFrame.from_dict(uses, orient="index", columns=["Amount"])
    sources_df.loc["Total"] = sources_df["Amount"].sum()
    uses_df.loc["Total"] = uses_df["Amount"].sum()

    st.table(sources_df.style.format("${:,.0f}"))
    st.table(uses_df.style.format("${:,.0f}"))

    ds_df = pd.DataFrame.from_dict(debt_service)
    ds_df["Net Debt Service"] = ds_df.sum(axis=1)
    st.table(ds_df.style.format("${:,.0f}"))

    s_and_u_csv = (
        sources_df.to_csv() + "\n" + uses_df.to_csv(header=False)
    ).encode("utf-8")
    ds_csv = ds_df.to_csv().encode("utf-8")

    st.download_button(
        label="Download Sources and Uses Table",
        data=s_and_u_csv,
        file_name="sources_and_uses.csv",
        mime="text/csv",
        icon=":material/download:",
    )
    st.download_button(
        label="Download Debt Service Table",
        data=ds_csv,
        file_name="debt_service.csv",
        mime="text/csv",
        icon=":material/download:",
    )


def main() -> None:
    """Run the Streamlit bond modeling application."""
    render_header()
    params = render_inputs()

    st.markdown("## Outputs")

    fees_arr = params["fees"]["Fees"].to_numpy()
    rev_arr = params["rev_table"]["Revenue Available"].to_numpy()
    rev_after_dscr = rev_arr / params["dscr"]
    prefunded_fees = compute_prefunded_fees(rev_after_dscr, fees_arr)
    revenues_for_model = np.maximum(0.0, rev_after_dscr - fees_arr)

    principal, interest, capi = solve_model_arbitrary_revenue(
        params["num_periods"],
        params["stub_period"],
        revenues_for_model,
        params["cpn"] / 100.0,
        capi=params["capi_toggle"],
    )

    debt_service = {
        "Principal": principal,
        "Interest": interest,
        "Capitalized Interest": capi,
        "Ongoing Expenses": fees_arr,
        "Prefunded Fees": prefunded_fees,
    }

    net_ds = principal + interest + capi + fees_arr + prefunded_fees
    shortfall = np.maximum(0.0, net_ds - rev_after_dscr)
    unfunded_mask = shortfall > 1e-6
    if np.any(unfunded_mask):
        num_unfunded = int(np.sum(unfunded_mask))
        total_shortfall = float(np.sum(shortfall[unfunded_mask]))
        st.warning(
            f"Unfunded debt service or fees detected in {num_unfunded} period(s) "
            f"(total shortfall: ${total_shortfall:,.0f}). "
            "This typically occurs when the IRS 3-year Capitalized Interest limit is reached."
        )

    bond_price = pricing(
        params["cpn"] / 100.0,
        params["yld"] / 100.0,
        params["num_periods"],
    )

    sources, uses = sources_and_uses(
        principal,
        interest,
        capi,
        bond_price,
        params["coi"] / 100.0,
        params["dsrf"],
        prefunded_fees=prefunded_fees,
    )

    if uses["Net Proceeds"] < 0:
        st.warning(
            f"Net Proceeds are negative (${uses['Net Proceeds']:,.0f}). "
            "Check your Coupon Rate, Yield, and Cost of Issuance assumptions."
        )

    render_debt_service_chart(
        params["rev_table"]["Bond Year Ending"],
        debt_service,
        float(np.max(rev_arr)),
    )

    render_tables_and_downloads(sources, uses, debt_service)


if __name__ == "__main__":
    main()
