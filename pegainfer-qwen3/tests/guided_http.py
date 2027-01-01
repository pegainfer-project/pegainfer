"""Real HTTP structured-output gates and paired serving timings (stdlib only)."""
import argparse, concurrent.futures, json, re, statistics, time, urllib.request, urllib.error

parser = argparse.ArgumentParser()
parser.add_argument('--url', default='http://127.0.0.1:18080')
parser.add_argument('--bench', action='store_true')
args = parser.parse_args()

def call(extra=None, chat=False, stream=False):
    data = dict(model='guided-test', max_tokens=128, temperature=0)
    if chat:
        data['messages'] = [{'role':'user','content':'Return the requested structured output.'}]
    else:
        data['prompt'] = 'Return the requested structured output. '
    data.update(extra or {})
    if stream: data['stream'] = True
    req = urllib.request.Request(args.url + ('/v1/chat/completions' if chat else '/v1/completions'), json.dumps(data).encode(), {'Content-Type':'application/json'})
    start = time.perf_counter()
    with urllib.request.urlopen(req, timeout=60) as response:
        if not stream: return json.load(response)
        text, stamps, final, done = '', [], None, False
        for line in response:
            if not line.startswith(b'data: '): continue
            payload = line[6:].strip()
            if payload == b'[DONE]': done = True; break
            chunk = json.loads(payload)
            for choice in chunk.get('choices', []):
                content = choice.get('text', choice.get('delta',{}).get('content', '')) or ''
                if content: text += content; stamps.append(time.perf_counter())
                final = choice.get('finish_reason') or final
        assert done and final, (done, final, text)
        elapsed = time.perf_counter() - start
        return {'text':text,'finish_reason':final,'elapsed_s':elapsed,'ttft_s':stamps[0]-start if stamps else elapsed,'tpot_s':(stamps[-1]-stamps[0])/(len(stamps)-1) if len(stamps)>1 else 0,'chunks':len(stamps)}

schema = {'type':'object','properties':{'ok':{'const':True}},'required':['ok'],'additionalProperties':False}
schema_req = {'response_format':{'type':'json_schema','json_schema':{'name':'result','strict':True,'schema':schema}}}

if not args.bench:
    def expect_invalid(fields, chat=False):
        try:
            call(fields, chat=chat)
        except urllib.error.HTTPError as error:
            assert error.code == 400, (fields, error.code)
        else:
            raise AssertionError(fields)

    for key in ('guided_choice', 'guided_json', 'guided_regex', 'guided_grammar', 'grammar'):
        expect_invalid({key: 'ignored'})
    expect_invalid(dict(schema_req, chat_template_kwargs={'enable_thinking': True}), chat=True)
    expect_invalid({'structured_outputs': {'json': dict(schema, **{'x-guidance': {'lenient': True}})}})
    tag = {'type': 'structural_tag', 'format': {'type': 'const_string', 'value': 'yes'}}
    assert call({'response_format': tag})['choices'][0]['text'] == 'yes'
    assert call({'structured_outputs': {'structural_tag': json.dumps(tag)}}, chat=True)['choices'][0]['message']['content'] == 'yes'
    result = call(schema_req, chat=True)
    assert json.loads(result['choices'][0]['message']['content']) == {'ok':True}, result
    streamed_chat = call(schema_req, chat=True, stream=True)
    print('chat stream',streamed_chat,flush=True)
    assert json.loads(streamed_chat['text']) == {'ok':True}, streamed_chat
    short_chat = call(dict(schema_req,max_tokens=1,chat_template_kwargs={'enable_thinking':False}),chat=True,stream=True)
    assert short_chat['finish_reason']=='length',short_chat
    json_object = call({'prompt':'Return a JSON object with one field ok equal to true. ', 'response_format':{'type':'json_object'}})
    assert isinstance(json.loads(json_object['choices'][0]['text']), dict)
    cases = [({'structured_outputs':{'choice':['yes','no']}}, lambda s:s in ['yes','no']),
             ({'structured_outputs':{'regex':'[A-Z]{3}[0-9]{2}'}}, lambda s:re.fullmatch('[A-Z]{3}[0-9]{2}',s)),
             ({'structured_outputs':{'choice':['你好','世界']}}, lambda s:s in ['你好','世界']),
             ({'structured_outputs':{'json':schema}}, lambda s:json.loads(s)=={'ok':True}),
             ({'structured_outputs':{'grammar':'start: "hello"'}}, lambda s:s=='hello')]
    for params, validate in cases:
        output = call(params, stream=True)
        assert validate(output['text']), output
        assert output['finish_reason']=='stop', output
        print('stream',output,flush=True)
    def mixed(i):
        if i%3==0:
            output=call({'max_tokens':3}); assert output['choices']; return
        params, validate = cases[i%len(cases)]
        output=call(dict(params,temperature=0.8,top_k=20,top_p=0.9,min_p=0.02,seed=i),stream=True)
        assert validate(output['text']), output
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool: list(pool.map(mixed,range(16)))
    output=call({'structured_outputs':{'regex':'[a-z]{100}'},'max_tokens':1},stream=True)
    assert output['finish_reason']=='length',output
    for field in [{'stop':['x']},{'ignore_eos':True},{'stop_token_ids':[10]}]:
        try: call(dict({'structured_outputs':{'choice':['yes','no']}},**field))
        except urllib.error.HTTPError as error: assert error.code==400
        else: raise AssertionError(field)
    for chat in [False, True]:
        for overrides in [{'disable_any_whitespace':True}, {'disable_additional_properties':True}, {'whitespace_pattern':' '}]:
            try: call({'structured_outputs':dict(choice=['yes','no'],**overrides)},chat=chat)
            except urllib.error.HTTPError as error: assert error.code==400
            else: raise AssertionError(overrides)
    try: call({'structured_outputs':{'regex':'['}})
    except urllib.error.HTTPError as error:
        assert error.code == 400, error.code
        message = json.loads(error.read())['error']['message']
        # A malformed constraint is a bad request value, not a missing engine
        # feature: the compiler diagnostic must reach the caller unprefixed.
        assert 'does not support' not in message and 'invalid regex' in message, message
    else: raise AssertionError('malformed regex accepted')
    assert call({'max_tokens':3},chat=True)['choices']
    # Disconnect a long streaming generation after its first response bytes.
    data=dict(model='guided-test',prompt='Output letters. ',max_tokens=1000,stream=True,structured_outputs={'regex':'[a-z]+'})
    req=urllib.request.Request(args.url+'/v1/completions',json.dumps(data).encode(),{'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=60) as response: response.readline()
    assert call({'structured_outputs':{'choice':['yes']}})['choices'][0]['text']=='yes'
    print('HTTP gates passed: schema/chat, choice, regex, unicode, Lark, SSE, 16 mixed requests, truncation, rejected stop policies, disconnect/recovery',flush=True)
else:
    # Same prompt, batch, output length, temperature and server for both arms.
    # A broad regex adds a grammar while allowing natural language; the exact
    # completions can differ, so this measures serving overhead, not accuracy.
    raw=[]
    prompt='Write a paragraph about a quiet mountain village. '
    for batch in [1,4,8]:
        for guided in [False,True]:
            call(dict(prompt=prompt,max_tokens=32,**({'structured_outputs':{'regex':'[\\s\\S]+'}} if guided else {})),stream=True)
        for trial in range(6):
            for guided in ([False,True] if trial%2==0 else [True,False]):
                params=dict(prompt=prompt,max_tokens=32)
                if guided: params['structured_outputs']={'regex':'[\\s\\S]+'}
                started=time.perf_counter()
                with concurrent.futures.ThreadPoolExecutor(max_workers=batch) as pool:
                    results=list(pool.map(lambda _:call(params,stream=True),range(batch)))
                elapsed=time.perf_counter()-started
                assert all(r['finish_reason']=='length' for r in results),results
                raw.append(dict(batch=batch,guided=guided,trial=trial,elapsed_s=elapsed,ttft_ms=statistics.mean(r['ttft_s'] for r in results)*1000,tpot_ms=statistics.mean(r['tpot_s'] for r in results)*1000,tokens_s=batch*32/elapsed,text=[r['text'] for r in results]))
        for guided in [False,True]:
            rows=[r for r in raw if r['batch']==batch and r['guided']==guided]
            print(json.dumps(dict(batch=batch,guided=guided,**{k:statistics.median(r[k] for r in rows) for k in ['ttft_ms','tpot_ms','tokens_s']})),flush=True)
    with open('/tmp/pegainfer-guided-http-bench.json','w') as file: json.dump(raw,file,ensure_ascii=False,indent=2)
