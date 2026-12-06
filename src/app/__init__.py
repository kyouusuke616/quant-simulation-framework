"""Subcommand command-line interface of ``main.py`` (E9.1).

``main.py simulate|price|risk|calibrate|diagnose|replay`` is dispatched here;
without a subcommand ``main.py`` keeps its original flat interface. This
package only orchestrates reviewed library functions (``simulation.report``
builders, ``calibration`` data sources and ``simulation.report_plots``
figures); it adds no quantitative method.
"""

SUBCOMMANDS = ("simulate", "price", "risk", "calibrate", "diagnose", "replay")

__all__ = ["SUBCOMMANDS"]
