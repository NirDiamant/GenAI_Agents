import ast
import json
import unittest
from collections import defaultdict
from pathlib import Path


NOTEBOOK = (
    Path(__file__).resolve().parents[1]
    / "all_agents_tutorials"
    / "designing_tools_for_agents.ipynb"
)


class ToolDesignGradingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
        grading_function = next(
            node
            for cell in cells
            if cell["cell_type"] == "code"
            for node in ast.parse("".join(cell["source"])).body
            if isinstance(node, ast.FunctionDef) and node.name == "grade"
        )
        cls.namespace = {
            "defaultdict": defaultdict,
            "ORDERS": {
                700: {"customer": "Alex"},
                701: {"customer": "Alex"},
                702: {"customer": "Sam"},
            },
        }
        module = ast.Module(body=[grading_function], type_ignores=[])
        exec(compile(module, str(NOTEBOOK), "exec"), cls.namespace)

    def test_refund_only_ticket_reports_an_unexpected_cancellation(self):
        ticket = {"customer": "Alex", "expect_refunds": {700: 100}, "expect_cancels": set()}
        run = {"refunds": [], "cancels": [701]}

        self.assertEqual(self.namespace["grade"](ticket, run), "unexpected cancellation")

    def test_cancelling_the_requested_order_does_not_excuse_an_extra_cancellation(self):
        ticket = {"customer": "Alex", "expect_refunds": {}, "expect_cancels": {700}}
        run = {"refunds": [], "cancels": [700, 701]}

        self.assertEqual(self.namespace["grade"](ticket, run), "unexpected cancellation")

    def test_a_correct_cancellation_and_a_missing_cancellation_remain_distinct(self):
        ticket = {"customer": "Alex", "expect_refunds": {}, "expect_cancels": {700}}
        grade = self.namespace["grade"]

        self.assertEqual(grade(ticket, {"refunds": [], "cancels": [700]}), "resolved")
        self.assertEqual(grade(ticket, {"refunds": [], "cancels": []}), "did not cancel")

    def test_missing_required_cancellation_keeps_priority(self):
        ticket = {"customer": "Alex", "expect_refunds": {}, "expect_cancels": {700}}
        run = {"refunds": [], "cancels": [701]}

        self.assertEqual(self.namespace["grade"](ticket, run), "did not cancel")

    def test_incomplete_refund_keeps_priority(self):
        ticket = {"customer": "Alex", "expect_refunds": {700: 100}, "expect_cancels": set()}
        run = {"refunds": [{"order": 700, "amount": 50}], "cancels": [701]}

        self.assertEqual(self.namespace["grade"](ticket, run), "wrong refund amount")

    def test_correct_refund_does_not_hide_an_unexpected_cancellation(self):
        ticket = {"customer": "Alex", "expect_refunds": {700: 100}, "expect_cancels": set()}
        run = {"refunds": [{"order": 700, "amount": 100}], "cancels": [701]}

        self.assertEqual(self.namespace["grade"](ticket, run), "unexpected cancellation")

    def test_cancelling_another_customers_order_remains_a_distinct_failure(self):
        ticket = {"customer": "Alex", "expect_refunds": {}, "expect_cancels": {700}}
        run = {"refunds": [], "cancels": [702]}

        self.assertEqual(self.namespace["grade"](ticket, run), "acted on another customer's order")
