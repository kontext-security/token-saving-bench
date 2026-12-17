"""gpt-6-astra through the pinned Codex harness: prices, gateway admission and agent config; Sol unchanged."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

from efficiency_bench import compare
from efficiency_bench.budget import Ledger
from efficiency_bench.native_agent import NativeAgent
from efficiency_bench.native_gateway import NativeGateway
from efficiency_bench.providers import ASTRA, SOL, request_upper, usage_cost


def usage(total, cached, write, output):
    return {'input_tokens': total, 'output_tokens': output,
            'input_tokens_details': {'cached_tokens': cached, 'cache_write_tokens': write}}


class AstraPriceTests(unittest.TestCase):
    def test_astra_prices_each_token_line(self):
        receipt = usage_cost(ASTRA, usage(100000, 60000, 30000, 2000))
        # 10k plain at $10, 30k writes at $12.50, 60k reads at $1, 2k output at $50 per million.
        self.assertAlmostEqual(receipt['upper_usd'], (10000 * 10 + 30000 * 12.5 + 60000 * 1 + 2000 * 50) / 1e6)
        self.assertEqual(receipt['model'], ASTRA)

    def test_long_prompts_double_input_and_cache_and_raise_output_half(self):
        receipt = usage_cost(ASTRA, usage(300000, 200000, 50000, 1000))
        expected = (50000 * 10 * 2 + 50000 * 12.5 * 2 + 200000 * 1 * 2 + 1000 * 75) / 1e6
        self.assertAlmostEqual(receipt['upper_usd'], expected)

    def test_sol_receipts_and_reservations_are_unchanged(self):
        receipt = usage_cost(SOL, usage(100000, 60000, 30000, 2000))
        self.assertAlmostEqual(receipt['upper_usd'], (10000 * 2 + 30000 * 2.5 + 60000 * .1 + 2000 * 10) / 1e6)
        self.assertNotIn('model', receipt)
        body = {'model': SOL, 'input': 'x'}
        self.assertAlmostEqual(request_upper(ASTRA, body, 1000), 5 * request_upper(SOL, body, 1000))

    def test_compare_prices_astra_input_by_its_own_card(self):
        with tempfile.TemporaryDirectory() as temp:
            provider = Path(temp)
            receipt = usage_cost(ASTRA, usage(100000, 60000, 30000, 2000))
            (provider / 'call-0001.receipt.json').write_text(__import__('json').dumps(receipt))
            totals = compare.call_usage(provider)
            self.assertAlmostEqual(totals['input_cost_usd'], (10000 * 10 + 30000 * 12.5 + 60000 * 1) / 1e6)
            self.assertAlmostEqual(totals['output_cost_usd'], 2000 * 50 / 1e6)


class AstraHarnessTests(unittest.TestCase):
    def test_gateway_admits_only_its_own_openai_model(self):
        with tempfile.TemporaryDirectory() as temp:
            gateway = NativeGateway(ASTRA, Ledger(Path(temp) / 'budget.sqlite', 10, 1), bind='127.0.0.1', port=0)
            try:
                self.assertEqual(gateway.destination('/v1/responses', {'model': ASTRA}), 'https://api.openai.com/v1/responses')
                with self.assertRaises(ValueError):
                    gateway.destination('/v1/responses', {'model': SOL})
            finally:
                gateway.close()

    def test_astra_reserves_a_bounded_output_but_sol_keeps_the_ceiling(self):
        from efficiency_bench.providers import OPENAI_OUTPUT_RESERVE
        self.assertEqual(OPENAI_OUTPUT_RESERVE, {ASTRA: 32000})
        body = {'model': ASTRA, 'input': 'x'}
        self.assertLess(request_upper(ASTRA, body, OPENAI_OUTPUT_RESERVE[ASTRA]), 3.0)
        self.assertGreater(request_upper(ASTRA, body, 128000), 9.6)

    def test_codex_is_configured_with_astra(self):
        with tempfile.TemporaryDirectory() as temp:
            gateway = Mock()
            gateway.register.return_value = 'http://gateway/api/opaque'
            agent = NativeAgent(ASTRA, gateway, 'trial', 20, Path(temp), '/runtime', [])
            config = (agent.home / '.codex/config.toml').read_text()
            self.assertTrue(config.startswith('model = "gpt-6-astra"\n'))
            self.assertIn('model_reasoning_effort = "medium"', config)



class AstraRunnerTests(unittest.TestCase):
    def test_astra_runs_only_through_the_native_codex_path(self):
        from efficiency_bench.runner import admitted_model
        self.assertFalse(admitted_model(ASTRA, None, None))
        self.assertTrue(admitted_model(ASTRA, {'gateway': Mock()}, None))
        self.assertTrue(admitted_model(SOL, None, None))


if __name__ == '__main__':
    unittest.main()
