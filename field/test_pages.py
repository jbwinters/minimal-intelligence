"""Catch stale web bundles and the README chart without a browser."""

import unittest

from field import export, summary
from meaning import lab_export


class GeneratedPages(unittest.TestCase):
    def test_checked_in_outputs_match_sources(self):
        for path, render in (
            (summary.OUTPUT, summary.render),
            (summary.CHART, summary.recovery_chart),
            (export.OUTPUT, export.render),
            (lab_export.OUTPUT, lab_export.render),
        ):
            with self.subTest(path=path.name):
                self.assertTrue(path.read_text() == render(), "Run sh run-study.sh pages")
