"""Post hoc usage totals derived from saved native receipts, not token estimates."""

import json
import sqlite3
from pathlib import Path
from .artifacts import save


def report(run_root, ledger_path=None, owner_prefix=None):
    root=Path(run_root)
    totals={}
    for p in sorted(root.rglob('*.receipt.json')):
        parts=p.relative_to(root).parts
        group=parts[0] if parts[0]!='preflight' else 'preflight'
        kind='grading' if 'judge' in parts else 'agent'
        key=group+'/'+kind
        t=totals.setdefault(key,{'calls':0,'input_tokens':0,'cached_input_tokens':0,
            'output_tokens':0,'reasoning_tokens':0,'lower_usd':0,'upper_usd':0})
        receipt=json.loads(p.read_text())
        t['calls']+=1
        for field in t:
            if field!='calls':t[field]+=receipt.get(field) or 0
    outcomes=[]
    for model in ['gpt-6.1-sol','gemini-3.8-flash']:
        for p in sorted((root/model).glob('*/result.json')):
            row=json.loads(p.read_text())
            outcomes.append({"model":model,"trial_id":row['trial_id'],"status":row['status'],
                             "strict_success":row.get('strict_success')})
    missing_usage=[]
    database = Path(ledger_path) if ledger_path else root/'budget.sqlite'
    ledger_upper = 0
    if database.exists():
        db=sqlite3.connect('file:'+str(database)+'?mode=ro',uri=True)
        try:
            for identifier,owner,charged,reserved,metadata in db.execute('SELECT id,owner,charged,reserved,metadata FROM calls'):
                if owner_prefix and not owner.startswith(owner_prefix): continue
                ledger_upper += charged if charged is not None else reserved
                audit=json.loads(metadata) if metadata else {}
                if audit.get('native_usage_available') is False:
                    missing_usage.append({'reservation':identifier,'owner':owner,
                        'conservative_upper_usd':(charged if charged is not None else reserved)/1e6,
                        'native_usage_available':False})
        finally:db.close()
    result={'usage_by_model_and_purpose':totals,'trials':outcomes,
            'requests_without_native_usage':missing_usage,
            'ledger_held_upper_usd':ledger_upper/1e6,
            'cost_note':'Receipt sums contain observed native usage only. Interrupted requests conservatively accounted at their full reservation remain separate in the ledger and requests_without_native_usage; their tokens and actual charges are unknown.'}
    save(root/'report.json',result)
    return result
