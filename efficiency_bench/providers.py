"""Native provider calls with durable receipts and conservative pre-dispatch costs.

SDK retries are disabled. An ambiguous failure retains the entire reservation.
No provider credential is put in a task container or artifact.
"""

import json
import os
import time

from .artifacts import save


SOL = 'gpt-6.1-sol'
ASTRA = 'gpt-6-astra'  # The larger OpenAI model, run through the same Codex harness as Sol.
OPENAI_MODELS = (SOL, ASTRA)
# developers.openai.com/api/docs/pricing (Sol: 2026-10-09; Astra: 2026-10-19), USD per million tokens:
# input, cache write, cache read, output. Prompts over 272,000 input tokens cost 2x the input and
# cache rates and 1.5x the output rate, for the whole request.
OPENAI_PRICES = {SOL: (2.0, 2.5, 0.1, 10.0), ASTRA: (10.0, 12.5, 1.0, 50.0)}
# AA-LCR's LLM judge (harbor adapters/aa-lcr), never an agent model. developers.openai.com/api/docs/models/gpt-5-mini
# (2026-11-09): $0.25 input, $0.025 cached input, $2.00 output; no separate cache-write price, so writes cost input.
GPT5_MINI = 'gpt-5-mini'
OPENAI_PRICES[GPT5_MINI] = (0.25, 0.25, 0.025, 2.0)
OPENAI_LONG_PROMPT = 272000
# Codex sends no max_output_tokens, so a request may run to the 128,000-token ceiling. Reserving that
# at Astra's long-context output rate ($9.60 a call) with four live trials blocks dispatch long before
# the arm cap is spent; Astra calls reserve this many output tokens instead (largest seen: 1,216).
# Receipts still settle the real charge.
OPENAI_OUTPUT_RESERVE = {ASTRA: 32000}
FLASH = 'gemini-3.8-flash'
JUDGE = 'gemini-3.1-pro-preview'
# Claude Code arms: Opus 5.5 is the agent; Claude Code's background helper calls use Haiku 5.5.
OPUS = 'claude-opus-5-5'
HAIKU = 'claude-haiku-5-5'
SONNET = 'claude-sonnet-5-5'  # Admitted only for stock subagents that ask for the sonnet alias.
CLAUDE_MODELS = (OPUS, HAIKU, SONNET)
# platform.claude.com/docs/en/about-claude/pricing (2026-10-13), USD per million tokens:
# base input, 5-minute cache write, 1-hour cache write, cache read, output. Opus 5.5 has
# no long-context premium; Haiku 5.5 prompts over 100,000 tokens use the second row.
CLAUDE_PRICES = {OPUS: ((4.0, 5.0, 8.0, 0.20, 20.0),) * 2, SONNET: ((2.0, 2.5, 4.0, 0.10, 10.0),) * 2,
                 HAIKU: ((0.10, 0.125, 0.20, 0.01, 0.50), (0.50, 0.625, 1.0, 0.05, 2.50))}
HAIKU_LONG_PROMPT = 100000


class ProviderFailure(RuntimeError):
    """Safe controller error; original SDK exception text may contain secrets."""


# Vertex statuses that reject a request before any generation (rate limit, server error).
TRANSIENT_STATUSES = (429, 500, 502, 503, 504)
GOOGLE_RETRIES = (10, 30)  # Seconds before the second and third attempt.


def transient_google(model, exc):
    status = getattr(exc, 'code', None) or getattr(exc, 'status_code', None)
    return model in (FLASH, JUDGE) and (type(exc).__name__ == 'ServerError' or status in TRANSIENT_STATUSES)


# Gemini bills thinking as output but max_output_tokens does not bound it: a Flash judge call on 19 Oct
# thought 15,732 tokens under an 8,192 cap, overran its reservation and halted its arm for audit.
GEMINI_THINKING_RESERVE = 32768


def request_upper(model, request, max_output, prior_output_tokens=0):
    # BPE text tokens cannot outnumber UTF-8 bytes. JSON syntax and an additional
    # 16K token envelope deliberately over-reserve invisible protocol overhead.
    # Opaque reasoning items/signatures may represent more text than their
    # serialized bytes. Also reserve every previously generated output token.
    input_upper = len(json.dumps(request, ensure_ascii=False).encode('utf-8')) + 16384 + prior_output_tokens
    if model in OPENAI_PRICES:
        # Every input byte at the long-context cache-write rate, output at the long-context rate.
        _, write, _, output = OPENAI_PRICES[model]
        return (input_upper * write * 2 + max_output * output * 1.5) / 1e6
    if model == FLASH:
        return (input_upper * .75 + (max_output + GEMINI_THINKING_RESERVE) * 3.75) / 1e6
    if model == JUDGE:
        return (input_upper * 4 + (max_output + GEMINI_THINKING_RESERVE) * 18) / 1e6
    if model in CLAUDE_PRICES:
        # Every input byte at the highest (1-hour cache write) rate, long-context row.
        rates = CLAUDE_PRICES[model][1]
        return (input_upper * rates[2] + max_output * rates[4]) / 1e6
    raise ValueError('No verified prices for ' + model)


def claude_cost(model, usage):
    """An Anthropic Messages usage block priced exactly; input_tokens excludes cache reads and writes."""
    plain = usage.get('input_tokens') or 0
    read = usage.get('cache_read_input_tokens') or 0
    write = usage.get('cache_creation_input_tokens') or 0
    output = usage.get('output_tokens') or 0
    split = usage.get('cache_creation') or {}
    write_1h = split.get('ephemeral_1h_input_tokens') or 0
    write_5m = split.get('ephemeral_5m_input_tokens', write - write_1h) or 0
    if write_5m + write_1h != write:
        raise ValueError('Cache write breakdown does not add up')
    total = plain + read + write
    rates = CLAUDE_PRICES[model][model == HAIKU and total > HAIKU_LONG_PROMPT]
    input_cost = (plain * rates[0] + write_5m * rates[1] + write_1h * rates[2] + read * rates[3]) / 1e6
    cost = input_cost + output * rates[4] / 1e6
    if usage.get('inference_geo') not in (None, 'global', 'not_available') or usage.get('speed') not in (None, 'standard'):
        raise ValueError('Only standard global pricing is admitted')
    return {'model': model, 'input_tokens': total, 'cached_input_tokens': read, 'cache_write_tokens': write,
            'cache_write_5m_tokens': write_5m, 'cache_write_1h_tokens': write_1h, 'uncached_input_tokens': plain,
            'output_tokens': output, 'reasoning_tokens': None, 'input_cost_usd': input_cost,
            'lower_usd': cost, 'upper_usd': cost, 'cache_write_breakdown_available': True,
            'service_tier': usage.get('service_tier')}


def usage_cost(model, usage):
    if model in CLAUDE_PRICES:
        return claude_cost(model, usage)
    if model in OPENAI_PRICES:
        plain_rate, write_rate, read_rate, out_rate = OPENAI_PRICES[model]
        total, output = usage['input_tokens'], usage['output_tokens']
        details = usage.get('input_tokens_details') or {}
        cached = details.get('cached_tokens', 0)
        write = details.get('cache_write_tokens', details.get('cache_creation_tokens'))
        factor = 2 if total > OPENAI_LONG_PROMPT else 1
        output_rate = out_rate * (1.5 if factor == 2 else 1)
        # Where cache writes are not broken out, all non-read input is charged
        # at the cache-write rate for our cap. Preserve that uncertainty.
        low = (total-cached)*plain_rate*factor + cached*read_rate*factor + output*output_rate
        high = (total-cached)*write_rate*factor + cached*read_rate*factor + output*output_rate
        if write is not None:
            low = high = ((total-cached-write)*plain_rate*factor + write*write_rate*factor
                          + cached*read_rate*factor + output*output_rate)
        receipt = {"input_tokens": total, "cached_input_tokens": cached,
                "cache_write_tokens": write, "output_tokens": output,
                "reasoning_tokens": (usage.get('output_tokens_details') or {}).get('reasoning_tokens'),
                "lower_usd": low/1e6, "upper_usd": high/1e6,
                "cache_write_breakdown_available": write is not None}
        if model != SOL:
            receipt['model'] = model  # Sol receipts keep their original shape.
        return receipt
    total = usage['promptTokenCount']
    output = usage.get('candidatesTokenCount', 0) + usage.get('thoughtsTokenCount', 0)
    cached = usage.get('cachedContentTokenCount', 0)
    if model == FLASH:
        rates = (.75, .075, 3.75)
    elif model == JUDGE:
        rates = (4, .4, 18) if total > 200000 else (2, .2, 12)
    else:
        raise ValueError('Unsupported model')
    cost = ((total-cached)*rates[0]+cached*rates[1]+output*rates[2])/1e6
    return {"input_tokens": total, "cached_input_tokens": cached, "output_tokens": output,
            "reasoning_tokens": usage.get('thoughtsTokenCount', 0),
            "lower_usd": cost, "upper_usd": cost}


class Provider:
    def __init__(self, model, ledger, owner, owner_limit, log_dir, category='agent'):
        self.model, self.ledger, self.owner = model, ledger, owner
        self.owner_limit, self.log_dir, self.category = owner_limit, log_dir, category
        self.sequence = 0
        self.prior_output_tokens = 0
        if model == SOL:
            from openai import OpenAI
            key_file = os.environ.get('EFFICIENCY_OPENAI_KEY_FILE')
            key = open(key_file).read().strip() if key_file else os.environ['OPENAI_API_KEY']
            self.client = OpenAI(api_key=key, max_retries=0, timeout=300)
        else:
            from google import genai
            from google.genai import types
            self.client = genai.Client(vertexai=True, project=os.environ['GOOGLE_CLOUD_PROJECT'], location='global',
                http_options=types.HttpOptions(timeout=300000, retry_options=types.HttpRetryOptions(attempts=1)))

    def call(self, history, system, tools=None, max_output=8192, _attempt=0):
        self.sequence += 1
        path = self.log_dir / ('call-%04d' % self.sequence)
        if self.model == SOL:
            request = {"model": self.model, "input": history, "instructions": system,
                       "store": False, "include": ['reasoning.encrypted_content'],
                       "reasoning": {"effort": 'medium'}, "max_output_tokens": max_output,
                       "service_tier": 'default'}
            if tools:
                request['tools'] = tools
                request['parallel_tool_calls'] = False
        else:
            request = {"model": self.model, "contents": history,
                       "config": {"system_instruction": system, "max_output_tokens": max_output,
                                  "thinking_config": {"thinking_level": 'MEDIUM' if self.model == FLASH else 'LOW'}}}
            if tools:
                request['config']['tools'] = [{"function_declarations": tools}]
                request['config']['automatic_function_calling'] = {"disable": True}
            else:
                request['config']['response_mime_type'] = 'application/json'
        reservation = self.ledger.reserve(self.owner, self.category,
            request_upper(self.model, request, max_output,getattr(self,'prior_output_tokens',0)), self.owner_limit)
        save(path.with_suffix('.request.json'), {"request": request, "reservation": reservation, "started_at": time.time()})
        start = time.monotonic()
        try:
            if self.model == SOL:
                response = self.client.responses.create(**request)
                native = response.model_dump(mode='json', exclude_none=True)
                usage = native.get('usage')
            else:
                response = self.client.models.generate_content(**request)
                native = response.model_dump(mode='json', by_alias=True, exclude_none=True)
                usage = native.get('usageMetadata')
            save(path.with_suffix('.response.json'), {"response": native, "wall_seconds": time.monotonic()-start,
                                                   "request_id":getattr(response,'_request_id',None)})
            if not usage:
                raise RuntimeError('Missing provider usage; reservation retained and run stopped')
            receipt = usage_cost(self.model, usage)
            save(path.with_suffix('.receipt.json'), receipt)
            self.ledger.settle(reservation, receipt['upper_usd'], receipt)
            self.prior_output_tokens = getattr(self,'prior_output_tokens',0) + receipt['output_tokens']
            return native
        except BaseException as exc:
            # Avoid exceptions which might contain an Authorization header.
            status=getattr(exc,'status_code',None) or getattr(exc,'code',None)
            identifier=getattr(exc,'request_id',None)
            if transient_google(self.model, exc) and _attempt < len(GOOGLE_RETRIES):
                # A transient Vertex rejection: book the whole reservation (the charge is
                # unknown, never released) and try again, instead of stopping the arm.
                self.ledger.settle(reservation, self.ledger_reserved(reservation),
                                   {"model": self.model, "native_usage_available": False,
                                    "accounting": 'transient provider error; booked at full reservation; retried',
                                    "error_type": type(exc).__name__, "actual_charge_unknown": True})
                save(path.with_suffix('.error.json'), {"type": type(exc).__name__, "reservation": reservation,
                     "status_code": status if type(status) is int else None,
                     "charge_status": 'unknown; booked at full reservation; request retried'})
                time.sleep(GOOGLE_RETRIES[_attempt])
                return self.call(history, system, tools, max_output, _attempt + 1)
            self.ledger.uncertain(reservation)
            save(path.with_suffix('.error.json'), {"type": type(exc).__name__, "reservation": reservation,
                                                  "status_code":status if type(status) is int else None,
                                                  "request_id":identifier if type(identifier) is str else None,
                                                  "charge_status": 'unknown; full reservation retained'})
            raise ProviderFailure('Provider request failed; inspect '+str(path.with_suffix('.error.json'))) from None

    def ledger_reserved(self, reservation):
        with self.ledger.transaction() as db:
            return db.execute('SELECT reserved FROM calls WHERE id=?', (reservation,)).fetchone()[0] / 1e6
