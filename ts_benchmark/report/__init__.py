# -*- coding: utf-8 -*-

from __future__ import absolute_import

from ts_benchmark.report import report_csv


def report(report_config: dict, report_method: str = "csv") -> None:
    if report_method != "csv":
        raise ValueError(f"Unknown report method {report_method}")
    report_csv.report(report_config)
