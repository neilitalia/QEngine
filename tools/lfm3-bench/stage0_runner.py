#!/usr/bin/env python3
"""Stage-0 quality calibration for the LFM3 integrated server vs strong model."""
import json, os, re, sys, time, uuid, subprocess, tempfile, statistics
from concurrent.futures import ThreadPoolExecutor, as_completed
import urllib.request, urllib.error

LFM_URL = "http://10.0.0.2:8097/v1/chat/completions"
STRONG_URL = "https://opencode.ai/zen/go/v1/chat/completions"
LFM_MODEL = "lfm3-1.7b-sub-m14"
STRONG_MODEL = "deepseek-v4.1-flash"
OUT = "/home/neil/share/lfm3-bench/stage0_results.json"

def strong_key():
    for p in ['/home/neil/.hermes/profiles/advocator/.env', '/home/neil/.hermes/.env']:
        if os.path.exists(p):
            for line in open(p, errors='ignore'):
                m = re.match(r'\s*OPENCODE_GO_API_KEY\s*=\s*(.*)', line)
                if m:
                    return m.group(1).strip().strip('"').strip("'")
    raise RuntimeError('missing OPENCODE_GO_API_KEY')

def deep_eq(a, b, tol=1e-6):
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) <= tol * max(1.0, abs(float(b)))
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a.keys()) == set(b.keys()) and all(deep_eq(a[k], b[k], tol) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(deep_eq(x, y, tol) for x, y in zip(a, b))
    return a == b

def extract_json(text):
    if not isinstance(text, str):
        return None
    cands = [text.strip()]
    for m in re.finditer(r"```(?:json)?\s*(.*?)```", text, re.S | re.I):
        cands.append(m.group(1).strip())
    for s in cands:
        try:
            return json.loads(s)
        except Exception:
            pass
        for i, ch in enumerate(s):
            if ch in '{[':
                try:
                    obj, _ = json.JSONDecoder().raw_decode(s[i:])
                    return obj
                except Exception:
                    pass
    return None

def tool_verifier(resp, task):
    msg = resp.get('message') or {}
    tc = msg.get('tool_calls') or []
    if not tc:
        return 0.0, False, 'no tool_calls'
    fn = (tc[0].get('function') or {})
    name = fn.get('name')
    args = fn.get('arguments')
    if isinstance(args, str):
        try: args = json.loads(args)
        except Exception: return 0.0, False, 'bad arguments json'
    ok = name == task['expect_tool'] and deep_eq(args, task['expect_args'])
    return (1.0 if ok else 0.0), ok, f'name={name} args={args}'

def run_code_verifier(content, task):
    if not isinstance(content, str):
        return 0.0, False, 'no content'
    m = re.search(r"```(?:python)?\s*(.*?)```", content, re.S | re.I)
    code = m.group(1).strip() if m else content.strip()
    bad = re.search(r'\b(?:import|from)\s+(?:os|sys|subprocess|socket|shutil|pathlib|ctypes|multiprocessing|threading|http|urllib)\b|\b(?:eval|exec|open|__import__)\s*\(', code)
    if bad:
        return 0.0, False, 'disallowed code token'
    try:
        import ast
        ast.parse(code)
    except Exception as e:
        return 0.0, False, 'syntax ' + str(e)[:60]
    tests = task['tests'] + "\nprint('__TEST_JSON__' + __import__('json').dumps({'passed': passed, 'total': total}))\n"
    pre = "passed = 0\ntotal = 0\n"
    script = pre + code + "\n" + tests
    try:
        r = subprocess.run([sys.executable, '-I', '-c', script], capture_output=True, text=True, timeout=5, cwd=tempfile.gettempdir())
    except subprocess.TimeoutExpired:
        return 0.0, False, 'timeout'
    out = r.stdout + "\n" + r.stderr
    mm = re.search(r"__TEST_JSON__(\{.*\})", out)
    if mm:
        try:
            d = json.loads(mm.group(1)); tot = max(1, d.get('total',1)); sc = d.get('passed',0)/tot
            return sc, sc >= 1.0, f"tests {d.get('passed',0)}/{tot}"
        except Exception:
            pass
    return 0.0, False, ('code_error ' + out[-120:].replace('\n',' '))

def summary_verifier(content, task):
    obj = extract_json(content)
    if not isinstance(obj, dict):
        return 0.0, False, 'not json'
    text = ' '.join(str(v) for v in obj.values()).lower()
    disp = str(obj.get('summary', ''))
    words = len(disp.split())
    if words == 0 or words > task.get('max_summary_words', 50):
        return 0.0, False, f'summary words={words}'
    groups = task['keyword_groups']
    hits = 0
    for g in groups:
        if any(term.lower() in text for term in g): hits += 1
    sc = hits / len(groups)
    return sc, hits == len(groups), f'keywords {hits}/{len(groups)}'

def verify(resp, task):
    typ = task['verify']
    content = ((resp.get('message') or {}).get('content') or '')
    if typ == 'json_exact':
        obj = extract_json(content)
        ok = deep_eq(obj, task['expected'])
        return (1.0 if ok else 0.0), ok, ('json ok' if ok else 'json mismatch')
    if typ == 'tool_call':
        return tool_verifier(resp, task)
    if typ == 'code':
        return run_code_verifier(content, task)
    if typ == 'summary':
        return summary_verifier(content, task)
    return 0.0, False, 'unknown verifier'

# ---------------- tasks ----------------
tasks = []
def add(id, cat, prompt, verify, **kw):
    t = {'id': id, 'category': cat, 'messages': [
        {'role': 'system', 'content': 'You are a precise worker. Follow the output instructions exactly.'},
        {'role': 'user', 'content': prompt}], 'verify': verify, 'max_tokens': kw.pop('max_tokens', 256)}
    t.update(kw); tasks.append(t)

# extraction
add('ext1','extraction_json','Extract the order fields from this log line and return ONLY a JSON object with keys order_id, amount (number), status, customer.\nLOG: 2026-12-19T14:03:22Z | order-8842 | amount=$149.50 | status=shipped | customer=Ada Lovelace','json_exact',expected={'order_id':'order-8842','amount':149.50,'status':'shipped','customer':'Ada Lovelace'})
add('ext2','extraction_json','Extract invoice fields. Return ONLY JSON with keys invoice_no, vendor, due_date (YYYY-MM-DD), total (number).\nEMAIL: Invoice INV-2049 from Brightline Supply is due 2027-01-15. Total due: 2,340.75 USD. Contact: billing@brightline.example.','json_exact',expected={'invoice_no':'INV-2049','vendor':'Brightline Supply','due_date':'2027-01-15','total':2340.75})
add('ext3','extraction_json','Extract alert fields. Return ONLY JSON with keys service, error_code, retries (number), host, severity.\nALERT: [prod] api-gateway p95 latency 1450ms threshold 800ms error_code=GW-503 retries=3 host=web-07 severity=high','json_exact',expected={'service':'api-gateway','error_code':'GW-503','retries':3,'host':'web-07','severity':'high'})
add('ext4','extraction_json','Parse all three shipments into a JSON array of objects with id, boxes (number), kg (number), destination. Return ONLY the JSON array.\nSHP-11: 3 boxes, 12.5 kg, destination=Austin; SHP-12: 1 box, 4.0 kg, destination=Dallas; SHP-13: 2 boxes, 7.25 kg, destination=El Paso','json_exact',expected=[{'id':'SHP-11','boxes':3,'kg':12.5,'destination':'Austin'},{'id':'SHP-12','boxes':1,'kg':4.0,'destination':'Dallas'},{'id':'SHP-13','boxes':2,'kg':7.25,'destination':'El Paso'}])
add('ext5','extraction_json','Convert this config into JSON with keys name, enabled (bool), max_retries (number), tags (array of strings), rate_limit (number). Return ONLY JSON.\nname: crawler-7; enabled: true; max_retries: 4; tags: [alpha, beta, gamma]; rate_limit: 2.5','json_exact',expected={'name':'crawler-7','enabled':True,'max_retries':4,'tags':['alpha','beta','gamma'],'rate_limit':2.5})

# classification
cls1 = {'t1':'I was charged twice for my subscription this month.','t2':'The app crashes when I upload a PDF.','t3':'How do I change the email on my account?','t4':'Where is my package? Tracking has not moved for three days.','t5':'Can I switch my plan to annual billing?','t6':'The dashboard shows a 500 error after login.','t7':'Please refund the duplicate charge on my credit card.','t8':'The login screen never loads on Safari.'}
add('cls1','classification','Classify each ticket intent as one of billing, technical, account, shipping, other. Return ONLY a JSON object mapping each id to a label.\n'+json.dumps(cls1),'json_exact',expected={'t1':'billing','t2':'technical','t3':'account','t4':'shipping','t5':'billing','t6':'technical','t7':'billing','t8':'technical'})
cls2 = {'a':'Production checkout is down and customers cannot pay.','b':'One user cannot update their profile picture.','c':'The nightly report is delayed by two hours.','d':'An internal engineering dashboard is unavailable to the team.','e':'A typo exists in a footer link.','f':'Payment webhooks are failing for all merchants.','g':'A single dashboard chart is missing a label.','h':'The primary database is unreachable.'}
add('cls2','classification','Assign each incident a priority from P0 (critical), P1 (high), P2 (normal), P3 (low). Return ONLY a JSON object mapping id to priority.\n'+json.dumps(cls2),'json_exact',expected={'a':'P0','b':'P3','c':'P2','d':'P2','e':'P3','f':'P0','g':'P3','h':'P0'})
cls3 = {'r1':'Absolutely love the new update, it is fast and clean.','r2':'The order contained the standard cable.','r3':'Terrible experience, support never replied.','r4':'It is fine, nothing special.','r5':'Best purchase I made this year!','r6':'The app opens to the home screen.','r7':'Complete waste of money.','r8':'Shipped quickly and works well.'}
add('cls3','classification','Label each review as positive, neutral, or negative. Return ONLY a JSON object mapping id to label.\n'+json.dumps(cls3),'json_exact',expected={'r1':'positive','r2':'neutral','r3':'negative','r4':'neutral','r5':'positive','r6':'neutral','r7':'negative','r8':'positive'})
cls4 = {'m1':'The invoice total does not match the purchase order.','m2':'The API returns invalid JSON on empty input.','m3':'The customer needs help resetting their password.','m4':'Please send a quote for the annual enterprise plan.','m5':'Payroll was filed with the wrong tax code.','m6':'Deploying the new service fails on startup.','m7':'The user account is locked and needs help unlocking it.','m8':'Can we discuss a partnership for reselling your product?'}
add('cls4','classification','Route each message to finance, engineering, support, or sales. Return ONLY a JSON object mapping id to department.\n'+json.dumps(cls4),'json_exact',expected={'m1':'finance','m2':'engineering','m3':'support','m4':'sales','m5':'finance','m6':'engineering','m7':'support','m8':'sales'})
cls5 = {'s1':'Congratulations! You won a $1000 gift card. Click here now.','s2':'Your meeting with Sarah is at 3 PM tomorrow.','s3':'URGENT: verify your bank account immediately at the link below.','s4':'Here is the report you asked me to send.','s5':'You have been selected for a secret prize, claim it now!','s6':'Are we still having lunch on Friday?','s7':'Your password expires in 7 days. Please update it in the portal.','s8':'Make $5000 a day working from home with this one trick.'}
add('cls5','classification','Classify each message as spam or ham. Return ONLY a JSON object mapping id to label.\n'+json.dumps(cls5),'json_exact',expected={'s1':'spam','s2':'ham','s3':'spam','s4':'ham','s5':'spam','s6':'ham','s7':'ham','s8':'spam'})

# tools
def tool(name, desc, props, required):
    return {'type':'function','function':{'name':name,'description':desc,'parameters':{'type':'object','properties':props,'required':required}}}
add('tool1','tool_calls','Call the weather tool for Paris in Celsius. Call exactly one tool and do not answer in prose.', 'tool_call', tools=[tool('get_weather','Get weather',{'city':{'type':'string'},'units':{'type':'string','enum':['celsius','fahrenheit']}},['city','units'])], expect_tool='get_weather', expect_args={'city':'Paris','units':'celsius'}, max_tokens=100)
add('tool2','tool_calls','Use the calendar tool to create a Design Review event on 2026-12-24 at 15:00 for 45 minutes. Call exactly one tool.', 'tool_call', tools=[tool('create_event','Create calendar event',{'title':{'type':'string'},'date':{'type':'string'},'time':{'type':'string'},'duration_minutes':{'type':'integer'}},['title','date','time','duration_minutes'])], expect_tool='create_event', expect_args={'title':'Design Review','date':'2026-12-24','time':'15:00','duration_minutes':45}, max_tokens=100)
add('tool3','tool_calls','Use the read_file tool to read /home/neil/share/project/README.md. Call exactly one tool.', 'tool_call', tools=[tool('read_file','Read a text file',{'path':{'type':'string'}},['path'])], expect_tool='read_file', expect_args={'path':'/home/neil/share/project/README.md'}, max_tokens=100)
add('tool4','tool_calls','Convert 100 USD to EUR with the currency tool. Call exactly one tool.', 'tool_call', tools=[tool('convert_currency','Convert money',{'amount':{'type':'number'},'from':{'type':'string'},'to':{'type':'string'}},['amount','from','to'])], expect_tool='convert_currency', expect_args={'amount':100,'from':'USD','to':'EUR'}, max_tokens=100)
add('tool5','tool_calls','Search tickets for open login failure tickets, limit 5. Call exactly one tool.', 'tool_call', tools=[tool('search_tickets','Search support tickets',{'query':{'type':'string'},'status':{'type':'string'},'limit':{'type':'integer'}},['query','status','limit'])], expect_tool='search_tickets', expect_args={'query':'login failure','status':'open','limit':5}, max_tokens=100)

# code
add('code1','code_edit','Write a Python function normalize_spaces(s) that strips leading/trailing whitespace and collapses every run of whitespace to one space. Return ONLY a Python code block.', 'code', tests='total=4\ndef check(c,msg):\n global passed\n assert c, msg\n passed+=1\ncheck(normalize_spaces("  a\\t b\\n c  ")=="a b c","collapse")\ncheck(normalize_spaces("hello")=="hello","plain")\ncheck(normalize_spaces("   ")=="","empty")\ncheck(normalize_spaces("a   b\\t\\tc")=="a b c","tabs")', max_tokens=220)
add('code2','code_edit','Write merge_intervals(intervals) that merges overlapping or touching [start,end] intervals and returns a sorted list of merged intervals. Return ONLY a Python code block.', 'code', tests='total=4\ndef check(c,msg):\n global passed\n assert c, msg\n passed+=1\ncheck(merge_intervals([[1,3],[2,6],[8,10],[15,18]])==[[1,6],[8,10],[15,18]],"basic")\ncheck(merge_intervals([[1,4],[4,5]])==[[1,5]],"touch")\ncheck(merge_intervals([])==[],"empty")\ncheck(merge_intervals([[5,7],[1,2]])==[[1,2],[5,7]],"sort")', max_tokens=260)
add('code3','code_edit','Write safe_divide(a,b) that returns None when b is zero, otherwise returns a/b. Return ONLY a Python code block.', 'code', tests='total=4\ndef check(c,msg):\n global passed\n assert c, msg\n passed+=1\ncheck(safe_divide(10,2)==5,"int")\ncheck(safe_divide(1,0) is None,"zero")\ncheck(abs(safe_divide(7,2)-3.5)<1e-9,"float")\ncheck(safe_divide(-9,3)==-3,"negative")', max_tokens=180)
add('code4','code_edit','Write run_length_encode(s) returning e.g. "aaabbc" -> "a3b2c1" and "" -> "". Return ONLY a Python code block.', 'code', tests='total=4\ndef check(c,msg):\n global passed\n assert c, msg\n passed+=1\ncheck(run_length_encode("aaabbcccd")=="a3b2c3d1","basic")\ncheck(run_length_encode("")=="","empty")\ncheck(run_length_encode("x")=="x1","single")\ncheck(run_length_encode("zzzaab")=="z3a2b1","mix")', max_tokens=220)
add('code5','code_edit','Write top_k_words(text,k): lowercase text, split into alphanumeric words, count them, return up to k words sorted by descending count then alphabetically. Return ONLY a Python code block.', 'code', tests='total=4\ndef check(c,msg):\n global passed\n assert c, msg\n passed+=1\ncheck(top_k_words("The cat, the dog! The bird.",2)==["the","bird"],"basic")\ncheck(top_k_words("",3)==[],"empty")\ncheck(top_k_words("b a b a c",2)==["a","b"],"ties")\ncheck(top_k_words("One two",5)==["one","two"],"all")', max_tokens=260)

# long context QA
long_specs = [
 ('long1',500,'Nimbus', 'N-417', '2027-04-12', 185000),
 ('long2',1200,'Kestrel', 'K-902', '2027-06-30', 420000),
 ('long3',2500,'Orchid', 'O-233', '2027-09-05', 76000),
 ('long4',5000,'Granite', 'G-671', '2028-01-19', 1250000),
 ('long5',9000,'Solstice', 'S-058', '2027-11-27', 340000),
]
def long_context(depth, name, code, date, budget):
    base = ["The regional operations group reviewed routine schedules and facilities across several sites. ",
            "Quarterly planning notes describe staffing levels for ordinary maintenance activities. ",
            "Field teams confirmed that standard equipment checks were completed without unusual findings. ",
            "Logistics coordinators discussed warehouse access and seasonal delivery windows. ",
            "Training sessions covered general safety procedures and internal reporting steps. "]
    paras=[]; wc=0; i=0
    while wc < depth:
        seg = (f"Section {i}: " + ''.join(base[(i+j)%len(base)] for j in range(5))).strip()
        paras.append(seg); wc += len(seg.split()); i+=1
    positions = [int(len(paras)*0.25), int(len(paras)*0.55), int(len(paras)*0.82)]
    facts = [f"Program tracking code: the {name} initiative uses project code {code}.",
             f"Schedule note: the official launch date for {name} is {date}.",
             f"Budget note: the approved budget for {name} is {budget} USD."]
    for p,f in zip(positions,facts): paras[p] += " " + f
    doc='\n\n'.join(paras)
    return doc + f"\n\nQuestion: Using the document above, what are the project code, launch date, and approved budget for {name}? Return ONLY JSON with keys project (the project code), launch_date, budget_usd."
for tid,depth,name,code,date,budget in long_specs:
    add(tid,'long_context_qa',long_context(depth,name,code,date,budget),'json_exact',expected={'project':code,'launch_date':date,'budget_usd':budget},max_tokens=80)

# summaries
add('summ1','summary_rubric','Summarize the incident report. Return ONLY JSON with keys summary (<=45 words) and key_points (array).\nREPORT: On Dec 18 the checkout service was unavailable for 14 minutes. The root cause was an expired TLS certificate on the edge proxy. Engineers rotated the certificate, restored traffic, and added a 30-day expiry alert. No customer data was lost.','summary',max_summary_words=50,keyword_groups=[['checkout','checkout service'],['14 minute','14-minute','14 min'],['certificate','cert'],['alert','monitor']],max_tokens=220)
add('summ2','summary_rubric','Summarize the product memo. Return ONLY JSON with keys summary (<=45 words) and key_points (array).\nMEMO: Version 3 of the app launches in the EU on March 3. The headline feature is offline sync. Pricing is EUR 29 per seat per month. The US launch follows in May.','summary',max_summary_words=50,keyword_groups=[['march 3','march 3rd'],['eu','europe'],['offline sync'],['eur 29','29 eur','29 per seat']],max_tokens=220)
add('summ3','summary_rubric','Summarize the research abstract. Return ONLY JSON with keys summary (<=45 words) and key_points (array).\nABSTRACT: A randomized controlled trial enrolled 1,200 adults with chronic insomnia. After eight weeks, the treatment group showed an 18% improvement in sleep quality versus baseline. Mild headaches were the most common side effect.','summary',max_summary_words=50,keyword_groups=[['randomized','randomised'],['1,200','1200'],['sleep quality'],['18%','18 percent']],max_tokens=220)
add('summ4','summary_rubric','Summarize the customer call note. Return ONLY JSON with keys summary (<=45 words) and key_points (array).\nCALL NOTE: Acme is ready to buy if we support SSO integration. Their budget is $12,000 and they need deployment within six weeks. The main blocker is their security review of our SSO flow.','summary',max_summary_words=50,keyword_groups=[['acme'],['sso'],['12,000','12000'],['six weeks','6 weeks']],max_tokens=220)
add('summ5','summary_rubric','Summarize the security incident note. Return ONLY JSON with keys summary (<=45 words) and key_points (array).\nSECURITY NOTE: A phishing email compromised three mailboxes. The attacker attempted a wire transfer but the bank flagged it. The team reset passwords and enforced MFA for all accounts. No funds were transferred.','summary',max_summary_words=50,keyword_groups=[['phishing'],['three mailbox','3 mailbox'],['password','credential'],['mfa','multi-factor','2fa']],max_tokens=220)

for _t in tasks:
    _c = _t['category']
    if _c == 'code_edit': _t['max_tokens'] = max(_t['max_tokens'], 512)
    elif _c == 'tool_calls': _t['max_tokens'] = max(_t['max_tokens'], 200)
    elif _c == 'long_context_qa': _t['max_tokens'] = max(_t['max_tokens'], 128)
    elif _c == 'summary_rubric': _t['max_tokens'] = max(_t['max_tokens'], 320)
    elif _c in ('classification','extraction_json'): _t['max_tokens'] = max(_t['max_tokens'], 256)

def call_lfm(task):
    body = {'model': LFM_MODEL, 'messages': task['messages'], 'max_tokens': task.get('max_tokens',256), 'temperature': 0}
    if task.get('tools'):
        body['tools'] = task['tools']; body['tool_choice'] = 'auto'
    req = urllib.request.Request(LFM_URL, data=json.dumps(body).encode(), headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.loads(r.read())

def call_strong(task, key):
    body = {'model': STRONG_MODEL, 'messages': task['messages'], 'max_tokens': task.get('max_tokens',256), 'temperature': 0, 'thinking': {'type': 'disabled'}}
    if task.get('tools'):
        body['tools'] = task['tools']; body['tool_choice'] = 'auto'
    headers = {'Content-Type':'application/json','Authorization':'Bearer '+key,'User-Agent':'HermesAgent/1.0','x-opencode-session':str(uuid.uuid4())}
    req = urllib.request.Request(STRONG_URL, data=json.dumps(body).encode(), headers=headers)
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.loads(r.read())

def parse_resp(d):
    ch = (d.get('choices') or [{}])[0]
    msg = ch.get('message') or {}
    usage = d.get('usage') or {}
    return {'message': msg, 'finish_reason': ch.get('finish_reason'), 'usage': usage}

def run_arm(name, fn, concurrency):
    out=[]; t0=time.time()
    def one(t):
        st=time.time()
        try:
            raw=fn(t); resp=parse_resp(raw)
            sc, ok, note=verify(resp,t)
            err=None
        except Exception as e:
            resp={}; sc=0; ok=False; note='exception'; err=type(e).__name__+': '+str(e)[:160]
        return {'id':t['id'],'category':t['category'],'ok':bool(ok),'score':round(float(sc),3),'latency_s':round(time.time()-st,3),'note':note,'error':err,'response':resp}
    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        futs=[ex.submit(one,t) for t in tasks]
        for f in as_completed(futs): out.append(f.result())
    out.sort(key=lambda x: [t['id'] for t in tasks].index(x['id']))
    wall=time.time()-t0
    return {'arm':name,'wall_s':round(wall,2),'concurrency':concurrency,'tasks':out}

def main():
    key=strong_key()
    arms=[('lfm3_16',lambda t: call_lfm(t),16),('lfm3_1',lambda t: call_lfm(t),1),('strong_1',lambda t: call_strong(t,key),1),('strong_2',lambda t: call_strong(t,key),2)]
    results=[]
    for name,fn,conc in arms:
        print('running',name,'concurrency',conc,flush=True)
        r=run_arm(name,fn,conc); results.append(r)
        for cat in sorted(set(t['category'] for t in tasks)):
            xs=[x for x in r['tasks'] if x['category']==cat]
            print(name,cat,'pass',sum(x['ok'] for x in xs),'/',len(xs),'mean_score',round(statistics.mean(x['score'] for x in xs),2),flush=True)
        print(name,'wall_s',r['wall_s'],'errors',sum(bool(x['error']) for x in r['tasks']),flush=True)
    json.dump({'model_lfm':LFM_MODEL,'model_strong':STRONG_MODEL,'tasks':tasks,'results':results}, open(OUT,'w'), indent=2)
    print('WROTE',OUT)

if __name__=='__main__': main()
