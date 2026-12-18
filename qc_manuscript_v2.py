# QC for the revised journal manuscript. Usage: python qc_manuscript_v2.py Manuscript_Anonymized.docx paper_values_v2.json
# Requires pandoc. Checks: citations <-> references, banned/outdated phrases, anonymization, abstract length,
# figure/table cross-references, and traceability of every number in the text to the values file.
import re, subprocess, json, sys, math
ms = sys.argv[1] if len(sys.argv) > 1 else 'Manuscript_Anonymized.docx'
vals = json.load(open(sys.argv[2] if len(sys.argv) > 2 else 'paper_values_v2.json'))
txt = subprocess.run(['pandoc', '-t', 'plain', '--wrap=none', ms], capture_output=True, text=True).stdout
body, rest = txt.split('\nReferences\n', 1)
refs_block = rest.split('\nAppendix A')[0]
appx = 'Appendix A' + rest.split('\nAppendix A', 1)[1]
refs = [r.strip() for r in refs_block.strip().split('\n') if r.strip()]
res = []
def check(name, ok, detail=''): res.append((name, 'PASS' if ok else 'FAIL', detail))

# 1. references <-> citations
ALIAS = {'California Department of General Services': 'DGS'}
keys = []
for r in refs:
    m = re.match(r"(.+?)\.?\s\((\d{4}|n\.d\.)\)", r)
    authors, yr = m.group(1), m.group(2)
    first = authors.split(',')[0].strip()
    first = ALIAS.get(first.rstrip('.'), first)
    keys.append((first.split()[-1] if first not in ALIAS.values() else first, yr, r[:60]))
citable = body + appx
uncited = [k[2] for k in keys if not re.search(re.escape(k[0]) + r"[^()]{0,80}?\(?" + re.escape(k[1]), citable)]
check('Every reference is cited in the text', not uncited, '; '.join(uncited) or f'{len(keys)} references, all cited')
cites = re.findall(r"([A-Z][A-Za-zÀ-ſ'\-]+)(?: et al\.)?(?:,| and [A-Z][a-z]+,| & [A-Z][A-Za-zÀ-ſ\- ]+,)? \(?((?:19|20)\d{2}|n\.d\.)", citable)
names = {k[0] for k in keys} | {w for r in refs for w in re.findall(r"([A-Z][A-Za-z\u00c0-\u017f'\-]+),", r.split('(')[0])}
orph = sorted({f'{a} {y}' for a, y in cites if a not in names and a not in ('FY', 'Fiscal', 'June', 'In', 'Section', 'November') and not a.startswith('FY')})
check('Cited names all have reference entries', not orph, ', '.join(orph) or 'none missing')

# 2. banned or outdated phrases
banned = {'—': 'em dash', 'Reporting System': 'wrong SCPRS name', 'organis': 'UK spelling', 'behaviour': 'UK spelling',
          'standardis': 'UK spelling', 'initialis': 'UK spelling', 'Cavalcante': 'unverified reference', 'Ha et al': 'unverified reference',
          'heatmap': 'figure wording', 'No prior study': 'unhedged claim', 'largest publicly': 'overclaim', 'invoice count': 'records are purchase orders', 'invoice value': 'records are purchase orders', 'counted as one invoice': 'records are purchase orders',
          'bootstrap ARI': 'resampling is subsampling without replacement', 'deep incumbency': 'corrected interpretation',
          '10.67': 'Cohen d no longer reported', 'robust to data quality': 'overstated noise claim', 'Generative AI tools were used': 'declaration must name tool'}
hits = [f'{k!r} ({v})' for k, v in banned.items() if k in body]
check('No banned or outdated phrase in the main text', not hits, ', '.join(hits) or f'{len(banned)} patterns checked')

# 3. anonymization
anon = [s for s in ['Nikhil', 'Nan,', 'iimu', 'LJMU', 'Liverpool', 'nikhil'] if s in txt]
check('Manuscript is anonymized', not anon, ', '.join(anon) or 'no author identifiers')

# 4. abstract and keywords
ab = body.split('Abstract', 1)[1].split('Keywords:')[0]
nw = len(ab.split()); check('Abstract <= 250 words', nw <= 250, f'{nw} words')
kw = body.split('Keywords:')[1].split('\n')[0].split(';'); check('Keywords 1-7', 1 <= len(kw) <= 7, f'{len(kw)} keywords')

# 5. figures and tables cited in order
for kind, n in [('Fig.', 6), ('Table', 9)]:
    first = []
    for i in range(1, n + 1):
        mm = re.search(rf'{re.escape(kind)} {i}\b', body); first.append(mm.start() if mm else None)
    ok = all(f is not None for f in first) and first == sorted(first)
    check(f'{kind} 1-{n} all cited, first mentions in order', ok, str([i + 1 for i, f in enumerate(first) if f is None]) if not ok else '')

# 6. numeric traceability
flat = []
def walk(o):
    if isinstance(o, dict): [walk(v) for v in o.values()]; [walk(k) for k in o.keys()]
    elif isinstance(o, list): [walk(v) for v in o]
    elif isinstance(o, bool): pass
    elif isinstance(o, (int, float)): flat.append(float(o))
    elif isinstance(o, str):
        for s in re.findall(r'-?\d+(?:\.\d+)?', o): flat.append(float(s))
walk(vals)
tab = json.load(open('tables_text.json'))
walk(tab)
derived = set()
for v in list(flat):
    for scale in (1, 100, 1e-9, 1e-6):
        derived.add(v * scale)
# whitelisted structural numbers: years, section/table/figure numbers, K values, parameter settings stated in Methods
WL = {2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 1.0, 10.0, 12.0, 15.0, 20.0, 30.0, 40.0, 50.0, 60.0, 80.0, 90.0, 95.0, 99.0, 100.0, 300.0, 600.0, 900.0,
      1000.0, 5000.0, 0.8, 0.80, 0.75, 0.85, 0.5, 0.3, 0.7, 1.3, 1.6, 2024.0, 13.0, 14.0, 0.0, 16.0, 17.0, 11.0, 32.0, 25000.0, 10000.0,
      96162.0, 90001.0, 1983.0, 0.06, 0.2, 0.05, 0.1, 0.15, 25.0, 18.0, 36.0, 21.0, 1e-5}
def matches(x, dec):
    tol = 0.5 * 10 ** (-dec) + 1e-9
    return any(abs(x - d) <= tol for d in derived) or x in WL
nums = []
for m_ in re.finditer(r'(?<![\w.])(−|-)?(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?(?![\d])', body):
    s = m_.group(0); ctx = body[max(0, m_.start() - 25):m_.end() + 10].replace('\n', ' ')
    if re.search(r'(FY|19\d\d|20[0-2]\d)', s) or re.match(r'(19|20)\d\d$', s.replace('−', '')): continue
    if re.search(r'(Section|Table|Fig\.|RQ|Appendix|\n|\(\d{4}\)|et al\., |& [A-Z][a-z]+, )\s*$', body[max(0, m_.start() - 14):m_.start()]): continue
    v = float(s.replace(',', '').replace('−', '-'))
    dec = len(m_.group(3)) if m_.group(3) else 0
    if not matches(abs(v), dec) and not matches(v, dec): nums.append(f'{s} [..{ctx}..]')
check('Every number in the text traces to the values file (or a stated parameter)', not nums, f'{len(nums)} untraced: ' + ' | '.join(nums[:60]))

w = max(len(r[0]) for r in res)
for r in res: print(f'{r[1]:4}  {r[0]:<{w}}  {r[2]}')
print('\nTOTAL', sum(r[1] == 'PASS' for r in res), 'pass /', len(res))
