"""Guided decoding under speculative decoding: conformance + base/spec equivalence.

Run once against a server without a drafter and once with one, each with
--out, then compare:

    python3 guided_spec_http.py --out base.json
    python3 guided_spec_http.py --out spec.json --compare base.json

Every guided output must satisfy its grammar (hard failure otherwise). Outputs
are also compared with the other run; unguided control prompts measure how much
speculative decoding differs from plain decoding by numerics alone, so a guided
difference can be told apart from that noise. Stdlib only.
"""
import argparse, concurrent.futures, json, re, sys, urllib.request

parser = argparse.ArgumentParser()
parser.add_argument('--url', default='http://127.0.0.1:18080')
parser.add_argument('--out', required=True)
parser.add_argument('--compare')
parser.add_argument('--repeat', type=int, default=3, help='sequential passes per case')
args = parser.parse_args()


def post(path, body):
    req = urllib.request.Request(args.url + path, json.dumps(body).encode(), {'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=120) as response:
        return json.load(response)


def chat(prompt, **extra):
    body = dict(model='guided-test', max_tokens=160, temperature=0,
                messages=[{'role': 'user', 'content': prompt}])
    body.update(extra)
    choice = post('/v1/chat/completions', body)['choices'][0]
    return choice['message']['content'], choice['finish_reason']


def complete(prompt, **extra):
    body = dict(model='guided-test', max_tokens=160, temperature=0, prompt=prompt)
    body.update(extra)
    choice = post('/v1/completions', body)['choices'][0]
    return choice['text'], choice['finish_reason']


person = {'type': 'object', 'properties': {'name': {'type': 'string'}, 'age': {'type': 'integer'},
          'tags': {'type': 'array', 'items': {'type': 'string'}}},
          'required': ['name', 'age', 'tags'], 'additionalProperties': False}
sentiment = {'type': 'object', 'properties': {'sentiment': {'enum': ['positive', 'negative', 'neutral']},
             'confidence': {'type': 'number'}}, 'required': ['sentiment', 'confidence'], 'additionalProperties': False}
items = {'type': 'array', 'items': {'type': 'string'}, 'minItems': 5, 'maxItems': 5}


def json_valid(keys=None, kind=dict):
    def check(text):
        value = json.loads(text)
        assert isinstance(value, kind), value
        if keys:
            assert set(value) == set(keys), value
        return True
    return check


def full(pattern):
    return lambda text: re.fullmatch(pattern, text) is not None


def schema_req(schema):
    return {'response_format': {'type': 'json_schema', 'json_schema': {'name': 'r', 'strict': True, 'schema': schema}}}


# (name, endpoint, prompt, extra request fields, validator). `adversarial` cases
# force output the model would never choose, so drafts are refused constantly.
CASES = [
    ('person_json', chat, 'Describe a fictional person with a name, age and tags.', schema_req(person),
     json_valid(['name', 'age', 'tags'])),
    ('sentiment_json', chat, 'Classify the sentiment of: "I love this product, it works great."', schema_req(sentiment),
     json_valid(['sentiment', 'confidence'])),
    ('five_items', chat, 'List five fruits.', schema_req(items), json_valid(kind=list)),
    # This open-ended object can exceed 160 tokens. Require a complete object
    # here and exercise length truncation separately in guided_http.py.
    ('json_object', chat, 'Return a JSON object describing a cat.',
     {'response_format': {'type': 'json_object'}, 'max_tokens': 512}, json_valid()),
    ('phone_regex', complete, 'Give a phone number. ', {'structured_outputs': {'regex': r'\d{3}-\d{4}-\d{4}'}},
     full(r'\d{3}-\d{4}-\d{4}')),
    ('adversarial_digits', complete, 'Write a long poem about the sea. ', {'structured_outputs': {'regex': '[0-9]{40}'}},
     full('[0-9]{40}')),
    ('adversarial_choice', complete, 'Tell me a story about a dragon. ',
     {'structured_outputs': {'choice': ['alpha beta gamma delta', 'omega']}},
     lambda t: t in ('alpha beta gamma delta', 'omega')),
    ('lark_expr', complete, 'Compute something. ',
     {'structured_outputs': {'grammar': 'start: NUM OP NUM\nNUM: /[0-9]{1,3}/\nOP: "+" | "-" | "*"'}},
     full(r'[0-9]{1,3}[-+*][0-9]{1,3}')),
]
CONTROLS = [
    ('control_story', complete, 'Once upon a time, in a quiet village by the sea,', {}, lambda t: True),
    ('control_list', complete, 'Three primary colors are', {}, lambda t: True),
    ('control_code', complete, 'def fibonacci(n):\n', {}, lambda t: True),
    ('control_fact', chat, 'Explain what a prime number is in two sentences.',
     {'chat_template_kwargs': {'enable_thinking': False}}, lambda t: True),
]

results = {}
failures = []
unstable = []  # greedy cases whose output changed between repeats (reported, not fatal)


def spec_counters():
    """(draft tokens, accepted tokens) from /metrics; None without a drafter."""
    with urllib.request.urlopen(args.url + '/metrics', timeout=30) as response:
        text = response.read().decode()
    values = {}
    for key in ('num_draft_tokens_total', 'num_accepted_tokens_total'):
        found = re.search(r'^vllm:spec_decode_' + key + r'\{[^}]*\} (\S+)$', text, re.M)
        if not found:
            return None
        values[key] = float(found.group(1))
    return values['num_draft_tokens_total'], values['num_accepted_tokens_total']


def report_acceptance(label, before):
    after = spec_counters()
    if before is None or after is None:
        return
    drafted, accepted = after[0] - before[0], after[1] - before[1]
    rate = accepted / drafted if drafted else 0.0
    print(f'  [{label}] drafted={drafted:.0f} accepted={accepted:.0f} acceptance={rate:.1%}', flush=True)


counters = spec_counters()
for name, fn, prompt, extra, validate in CASES + CONTROLS:
    if name == CONTROLS[0][0]:
        report_acceptance('all guided cases', counters)
        counters = spec_counters()
    outputs = []
    for _ in range(args.repeat):
        text, finish = fn(prompt, **extra)
        outputs.append(text)
        if not name.startswith('control_'):
            try:
                assert finish == 'stop', f'finish_reason={finish}'
                assert validate(text), 'validator rejected'
            except Exception as error:  # noqa: BLE001 - report every violation
                failures.append(f'{name}: {error!r}: {text!r}')
    # Greedy output must be stable across repeats within one server.
    results[name] = outputs[0]
    stable = len(set(outputs)) == 1
    print(f'{name:20s} stable={stable} {outputs[0][:70]!r}', flush=True)
    if not stable:
        unstable.append(name)
report_acceptance('unguided controls', counters)


# Mixed concurrent batch: guided greedy, guided sampled and unguided requests
# together, so verify rounds contain constrained and free rows.
def mixed(i):
    name, fn, prompt, extra, validate = CASES[i % len(CASES)]
    sampled = dict(extra, temperature=0.8, top_p=0.9, seed=i) if i % 3 == 1 else extra
    if i % 4 == 3:
        text, _ = complete('Write one sentence about rain. ', max_tokens=40)
        return None
    text, finish = fn(prompt, **sampled)
    assert finish == 'stop', (name, finish)
    assert validate(text), (name, text)

with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
    for i, future in enumerate([pool.submit(mixed, i) for i in range(24)]):
        try:
            future.result()
        except Exception as error:  # noqa: BLE001
            failures.append(f'mixed[{i}]: {error!r}')
print('mixed concurrent batch done', flush=True)

json.dump(results, open(args.out, 'w'), ensure_ascii=False, indent=1)
print(f'cases unstable across repeats on this server: {unstable}')

if args.compare:
    other = json.load(open(args.compare))
    guided_diff = [n for n, *_ in CASES if results[n] != other.get(n)]
    control_diff = [n for n, *_ in CONTROLS if results[n] != other.get(n)]
    print(f'guided cases differing from {args.compare}: {guided_diff}')
    print(f'unguided controls differing (numeric noise baseline): {control_diff}')
    for n in guided_diff:
        print(f'  {n}\n    base: {other.get(n)!r}\n    this: {results[n]!r}')

if failures:
    print('FAILURES:')
    for f in failures:
        print(' ', f)
    sys.exit(1)
print('CONFORMANCE OK')
