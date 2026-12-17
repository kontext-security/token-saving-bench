"""Reservations bound what a call can cost, so one call never halts an arm for audit."""

import unittest

from efficiency_bench.providers import FLASH, JUDGE, request_upper


class GeminiReservationTests(unittest.TestCase):
    def test_a_flash_judge_reservation_covers_thinking_beyond_the_output_cap(self):
        # 19 Oct receipt: 4,476 input and 15,832 output tokens (15,732 thinking) under max_output 8,192.
        body = {'contents': [{'role': 'user', 'parts': [{'text': 'x' * 4476}]}]}
        charged = (4476 * .75 + 15832 * 3.75) / 1e6
        self.assertGreater(request_upper(FLASH, body, 8192), charged)
        self.assertGreater(request_upper(JUDGE, body, 8192), (4476 * 4 + 15832 * 18) / 1e6)


if __name__ == '__main__':
    unittest.main()
