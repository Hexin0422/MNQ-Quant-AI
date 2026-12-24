"""Independent delayed-data PAPER strategy lifecycle. No SDK or real transport."""
import json
from contextlib import closing
from pathlib import Path
from datetime import timedelta
from decimal import Decimal
from broker.broker_ledger import ROOT, connect, canonical_json, digest
from broker.auto_paper_gate import readonly
from broker.auto_trader import (CAPITAL,MULT,TICK,MIN_EQUITY,MAX_DD,MAX_LEVERAGE,
    RISK_BUDGET,ENTRY_WINDOW,now_utc,ts,num,validate_plan)
from broker.forward_ibkr import stamp,validate_enrollment

MODE='MNQ_DELAYED_BROKER_PAPER_V1'
DB=ROOT/'data/broker/delayed_paper_v1.db'
RUN=ROOT/'data/broker/delayed_paper_v1'
CLIENT_ID=94
MAX_EXIT_ATTEMPTS=3
CANCEL_AFTER=90
LIMIT_BUFFER=Decimal('1.00')
ARM_DAYS=7
FLAGS={'official_strategy_performance':False,'live_trading_supported':False,
       'delayed_data_experiment':True,'independent_api_paper_proof':False}

def protocol():
    return {'mode':MODE,'capital':str(CAPITAL),'multiplier':str(MULT),
            'risk_budget':str(RISK_BUDGET),'max_leverage':str(MAX_LEVERAGE),
            'max_drawdown':str(MAX_DD),'minimum_equity':str(MIN_EQUITY),
            'limit_buffer_points':str(LIMIT_BUFFER),'max_exit_attempts':MAX_EXIT_ATTEMPTS,
            'cancel_after_seconds':CANCEL_AFTER,'authorization_days':ARM_DAYS,
            'quote_types':['DELAYED','LIVE'],'max_quantity':1,'tif':'DAY',
            'endpoint':'127.0.0.1:7497','client_id':CLIENT_ID,**FLAGS}

def window(p,now):
    return ts(p['entry'])+timedelta(minutes=1)<=now<=ts(p['entry'])+ENTRY_WINDOW and now<ts(p['exit'])

def ref_for(p,leg,attempt,account):
    return 'MNQD-'+digest({'signal':p['signal_id'],'leg':leg,'attempt':attempt,'account':account})[:24]

def quote_price(p,q,action,now):
    if q.get('contract')!=p['contract'] or type(q.get('con_id')) is not int or q['con_id']<=0 or q.get('quote_type') not in ('DELAYED','LIVE'):
        raise ValueError('Quote identity or type mismatch')
    if not 0<=(now-ts(q['observed_at'])).total_seconds()<=15: raise ValueError('Stale local quote callback')
    bid,ask=num(q['bid']),num(q['ask'])
    if not 0<bid<=ask or ask-bid>5 or bid%TICK or ask%TICK: raise ValueError('Invalid quote')
    price=ask+LIMIT_BUFFER if action=='BUY' else bid-LIMIT_BUFFER if action=='SELL' else Decimal(0)
    if price<=0: raise ValueError('Invalid limit')
    return price,max(ask+LIMIT_BUFFER,price)*MULT

def risk(p,q,equity,peak,now):
    validate_plan(p)
    action='BUY' if p['direction']=='LONG' else 'SELL'
    price,notional=quote_price(p,q,action,now)
    estimated=notional*num(p['volatility']); b=[]
    if not window(p,now): b.append('OUTSIDE_ENTRY_WINDOW')
    if p['direction']=='FLAT': b.append('FLAT_SIGNAL')
    if equity is None or peak is None or equity<=0: b.append('ACCOUNTING_UNKNOWN')
    else:
        if equity<MIN_EQUITY: b.append('MIN_EQUITY')
        if 1-equity/peak>=MAX_DD: b.append('DRAWDOWN_LIMIT')
        if notional/equity>MAX_LEVERAGE: b.append('LEVERAGE_LIMIT')
        if estimated>equity*RISK_BUDGET: b.append('DAILY_RISK_BUDGET')
    return {'limit_price':str(price),'notional_usd':str(notional),'estimated_daily_risk_usd':str(estimated),
            'risk_budget_usd':str(equity*RISK_BUDGET) if equity is not None else None,
            'leverage':str(notional/equity) if equity and equity>0 else None,
            'quote_type':q['quote_type'],'blockers':b,'passed':not b}

def stable(row): return {k:v for k,v in row.items() if k!='received_at_utc'}

def fill_ok(i,f):
    keys={'source':'IBKR_API','order_ref':i['ref'],'account_ref':i['account_ref'],
          'client_id':CLIENT_ID,'order_id':i['order_id'],'con_id':i['con_id'],'symbol':'MNQ',
          'side':'BOT' if i['action']=='BUY' else 'SLD'}
    if any(f.get(k)!=v for k,v in keys.items()) or not f.get('execution_id') or not f.get('execution_time') or type(f.get('permanent_id')) is not int or f['permanent_id']<=0:
        raise RuntimeError('Fill identity mismatch')
    price=num(f['price']); limit=num(i['limit_price'])
    if num(f['quantity'])!=1 or num(f['cumulative_quantity'])!=1 or price<=0 or price%TICK or (i['action']=='BUY' and price>limit) or (i['action']=='SELL' and price<limit):
        raise RuntimeError('Fill quantity or price mismatch')

def order_match(i,o):
    keys={'order_ref':i['ref'],'account_ref':i['account_ref'],'client_id':CLIENT_ID,
          'order_id':i['order_id'],'con_id':i['con_id'],'action':i['action'],'symbol':'MNQ'}
    return all(o.get(k)==v for k,v in keys.items()) and num(o.get('quantity',0))==1

def fee_value(f):
    if f.get('currency')!='USD' or abs(num(f['amount']))>100: raise RuntimeError('Fee unavailable or invalid')
    return str(num(f['amount']).normalize())

def ledger(state):
    gross=Decimal(0); total=Decimal(0); equity=peak=CAPITAL; complete=True; maxdd=Decimal(0); items=[]
    for sid in state['closed']:
        en=next(x for x in state['intents'].values() if x['intent']['signal_id']==sid and x['intent']['leg']=='ENTRY' and x['fill'])
        ex=next(x for x in state['intents'].values() if x['intent']['signal_id']==sid and x['intent']['leg']=='EXIT' and x['fill'])
        g=(num(ex['fill']['price'])-num(en['fill']['price']))*MULT*(1 if en['intent']['action']=='BUY' else -1)
        ids=[en['fill']['execution_id'],ex['fill']['execution_id']]
        fees=state['fees']; f=sum((num(fees[e]) for e in ids),Decimal(0)) if all(e in fees for e in ids) else None
        gross+=g
        if f is None: complete=False
        else:
            total+=f
            if complete:
                equity+=g-f; peak=max(peak,equity); maxdd=max(maxdd,1-equity/peak)
        items.append({'signal_id':sid,'entry_price':en['fill']['price'],'exit_price':ex['fill']['price'],
                      'entry_quote_type':en['intent']['quote']['quote_type'],'exit_quote_type':ex['intent']['quote']['quote_type'],
                      'gross_pnl_usd':str(g),'fees_usd':str(f) if f is not None else None,
                      'net_pnl_usd':str(g-f) if f is not None else None,'actual_broker_fills':True})
    return {'trades':items,'closed_trades':len(items),'gross_pnl_usd':str(gross),'fees_verified':complete,
            'commission_usd':str(total) if complete else None,'net_pnl_usd':str(gross-total) if complete else None,
            'closed_equity_usd':str(equity) if complete else None,'peak_closed_equity_usd':str(peak) if complete else None,
            'max_closed_drawdown_pct':str(maxdd*100) if complete and items else None,
            'closed_return_pct':str((equity/CAPITAL-1)*100) if complete and items else None}

def position_for(state):
    if not state['active']: return {}
    i=state['intents'][state['active']]['intent']
    return {str(i['con_id']):'1' if i['action']=='BUY' else '-1'}

def allowed_entry(state,now):
    a=state['authorization']
    if not a or not state['entries_enabled'] or now>ts(a['expires']): return False
    if a['scope']=='ONE_TRADE' and sum(x['intent']['leg']=='ENTRY' for x in state['intents'].values())>a['entries_before_arm']: return False
    return True

class Journal:
    def __init__(self,path=DB,clock=now_utc):
        self.path=Path(path); self.clock=clock
        if self.path.is_symlink() or (self.path.resolve().is_relative_to((ROOT/'data').resolve()) and self.path.resolve()!=DB.resolve()):
            raise ValueError('Protected database')
    def init(self):
        with connect(self.path) as c:
            c.executescript("""
            CREATE TABLE IF NOT EXISTS dp_events(seq INTEGER PRIMARY KEY AUTOINCREMENT,kind TEXT NOT NULL,
            payload TEXT NOT NULL,at TEXT NOT NULL,checksum TEXT NOT NULL);
            CREATE TRIGGER IF NOT EXISTS dp_no_update BEFORE UPDATE ON dp_events BEGIN SELECT RAISE(ABORT,'append only'); END;
            CREATE TRIGGER IF NOT EXISTS dp_no_delete BEFORE DELETE ON dp_events BEGIN SELECT RAISE(ABORT,'append only'); END;
            """)
            c.execute('BEGIN IMMEDIATE')
            if not c.execute('SELECT 1 FROM dp_events LIMIT 1').fetchone(): self._append(c,'INIT',protocol())
            self.replay(c)
    def _append(self,c,kind,p):
        at=stamp(self.clock()); d={'kind':kind,'payload':p,'at':at}
        c.execute('INSERT INTO dp_events(kind,payload,at,checksum) VALUES(?,?,?,?)',(kind,canonical_json(p),at,digest(d)))
    def add(self,kind,p):
        with connect(self.path) as c:
            c.execute('BEGIN IMMEDIATE'); self.replay(c); self._append(c,kind,p); self.replay(c)
    def state(self):
        if not self.path.exists(): raise RuntimeError('Run init first')
        with closing(readonly(self.path)) as c:
            c.execute('BEGIN'); return self.replay(c)
    def replay(self,c):
        s={'activated':None,'plans':{},'intents':{},'active':None,'pending':None,'closed':[],
           'skipped':{},'fees':{},'authorization':None,'entries_enabled':False,'baseline':{},'baseline_orders':{}}
        last=None
        for row in c.execute('SELECT * FROM dp_events ORDER BY seq'):
            k=row['kind']; p=json.loads(row['payload']); t=ts(row['at'])
            if digest({'kind':k,'payload':p,'at':row['at']})!=row['checksum'] or (last and t<last): raise RuntimeError('Journal integrity/clock mismatch')
            last=t
            if k=='INIT':
                if s['activated'] or p!=protocol(): raise RuntimeError('Protocol mismatch')
                s['activated']=t; continue
            if not s['activated']: raise RuntimeError('Missing initialization')
            if k=='PLAN':
                validate_enrollment(p,s['activated'],t); sid=p['signal_id']
                if sid in s['plans']: raise RuntimeError('Duplicate plan')
                s['plans'][sid]=p
            elif k=='ARM':
                if s['active'] or s['pending'] or p['scope'] not in ('ONE_TRADE','CONTINUOUS') or p.get('operator_paper_attestation') is not True or not 0<=(t-ts(p['authorized_at'])).total_seconds()<=5 or ts(p['expires'])!=ts(p['authorized_at'])+timedelta(days=ARM_DAYS):
                    raise RuntimeError('Invalid authorization')
                if s['authorization'] and p['account_ref']!=s['authorization']['account_ref']: raise RuntimeError('Account mismatch')
                if p['scope']=='CONTINUOUS' and not (s['closed'] and ledger(s)['fees_verified']): raise RuntimeError('First round trip not verified')
                if p['entries_before_arm']!=sum(x['intent']['leg']=='ENTRY' for x in s['intents'].values()): raise RuntimeError('Authorization counter mismatch')
                if s['authorization'] is None:
                    s['baseline']=p['baseline']; s['baseline_orders']=p['baseline_orders']
                elif p['baseline']!=s['baseline'] or p['baseline_orders']!=s['baseline_orders']: raise RuntimeError('Baseline cannot change')
                s['authorization']=p; s['entries_enabled']=True
            elif k=='PAUSE':
                s['entries_enabled']=False
            elif k=='SKIP':
                sid=p['signal_id']
                if sid not in s['plans'] or sid in s['skipped'] or any(x['intent']['signal_id']==sid for x in s['intents'].values()): raise RuntimeError('Invalid skip')
                if t<=ts(s['plans'][sid]['entry'])+ENTRY_WINDOW and s['plans'][sid]['direction']!='FLAT': raise RuntimeError('Premature skip')
                s['skipped'][sid]=p['reason']
            elif k=='INTENT':
                i=p; sid=i['signal_id']; plan=s['plans'][sid]; ref=i['ref']
                if not s['authorization'] or i['account_ref']!=s['authorization']['account_ref'] or ref in s['intents'] or s['pending'] or sid in s['skipped']:
                    raise RuntimeError('Intent not authorized or unresolved prior intent')
                if i['client_id']!=CLIENT_ID or type(i['order_id']) is not int or i['order_id']<=0 or any(x['intent']['order_id']==i['order_id'] for x in s['intents'].values()) or i['quantity']!=1 or i['tif']!='DAY':
                    raise RuntimeError('Invalid order identity')
                if i['ref']!=ref_for(plan,i['leg'],i['attempt'],i['account_ref']) or i['con_id']!=i['quote']['con_id']:
                    raise RuntimeError('Intent identity mismatch')
                px,_=quote_price(plan,i['quote'],i['action'],t)
                if px!=num(i['limit_price']): raise RuntimeError('Limit mismatch')
                if i['leg']=='ENTRY':
                    expected='BUY' if plan['direction']=='LONG' else 'SELL'
                    if not allowed_entry(s,t) or s['active'] or i['attempt']!=1 or i['action']!=expected or any(x['intent']['signal_id']==sid for x in s['intents'].values()): raise RuntimeError('Invalid entry')
                    a=ledger(s)
                    if not a['fees_verified'] or not risk(plan,i['quote'],num(a['closed_equity_usd']),num(a['peak_closed_equity_usd']),t)['passed']:
                        raise RuntimeError('Entry risk blocked')
                    from broker.auto_paper_transport import margin_check
                    if i.get('margin_verified') is not True: raise RuntimeError('Margin evidence required')
                    margin_check(i['margin'],num(a['closed_equity_usd']),num(i['usd_funds']))
                elif i['leg']=='EXIT':
                    if not s['active']: raise RuntimeError('No owned position')
                    en=s['intents'][s['active']]['intent']
                    attempts=[x for x in s['intents'].values() if x['intent']['signal_id']==sid and x['intent']['leg']=='EXIT']
                    if en['signal_id']!=sid or en['con_id']!=i['con_id'] or i['action']==en['action'] or i['attempt']!=len(attempts)+1 or i['attempt']>MAX_EXIT_ATTEMPTS or any(x['state']!='CANCELLED' for x in attempts):
                        raise RuntimeError('Exit ownership or retry mismatch')
                    if t<ts(plan['exit']) and s['entries_enabled']: raise RuntimeError('Premature exit')
                else: raise RuntimeError('Invalid leg')
                s['intents'][ref]={'intent':i,'at':row['at'],'state':'UNKNOWN','fill':None,'cancel_requested':False,'cancel':None}; s['pending']=ref
            elif k in ('FILL','CANCEL_REQUEST','CANCELLED'):
                ref=p['ref']
                if s['pending']!=ref: raise RuntimeError('No matching pending order')
                x=s['intents'][ref]; i=x['intent']
                if k=='CANCEL_REQUEST':
                    if x['cancel_requested'] or not order_match(i,p['open_order']): raise RuntimeError('Cancel ownership mismatch')
                    x['cancel_requested']=True
                elif k=='FILL':
                    f=p['fill']; fill_ok(i,f)
                    if any(y['fill'] and y['fill']['execution_id']==f['execution_id'] for y in s['intents'].values()): raise RuntimeError('Duplicate fill')
                    target={str(i['con_id']):'1' if i['action']=='BUY' else '-1'} if i['leg']=='ENTRY' else {}
                    if p['positions']!=target or p['open_orders']!=[]: raise RuntimeError('Fill/position reconciliation mismatch')
                    x['fill']=f; x['state']='FILLED'; s['pending']=None
                    if i['leg']=='ENTRY': s['active']=ref
                    else: s['closed'].append(i['signal_id']); s['active']=None
                else:
                    certify_cancel(i,p,s); x['cancel']=p; x['state']='CANCELLED'; s['pending']=None
            elif k=='FEE':
                eid=p['execution_id']; amount=fee_value(p)
                if not any(x['fill'] and x['fill']['execution_id']==eid for x in s['intents'].values()) or eid in s['fees']: raise RuntimeError('Invalid fee')
                s['fees'][eid]=amount
            else: raise RuntimeError('Unknown journal event')
        if not s['activated']: raise RuntimeError('No protocol')
        return s

def certify_cancel(i,p,state):
    co,st=p['completed'],p['status']
    if not order_match(i,co) or co.get('status') not in ('Cancelled','ApiCancelled') or st.get('status') not in ('Cancelled','ApiCancelled') or st.get('client_id')!=CLIENT_ID or st.get('order_id')!=i['order_id']:
        raise RuntimeError('Missing independent cancellation evidence')
    observed=ts(p['observed_at_utc'])
    if not 0<=(observed-ts(st['received_at_utc'])).total_seconds()<=120: raise RuntimeError('Stale cancellation callback')
    perm=co.get('permanent_id')
    if type(perm) is not int or perm<=0 or st.get('permanent_id')!=perm or num(st['filled'])!=0 or num(st['remaining']) not in (0,1) or num(st['average_fill_price'])!=0 or num(st['last_fill_price'])!=0 or p['matching_execution_count']!=0:
        raise RuntimeError('Not a verified zero fill cancellation')
    if p['positions']!=position_for(state) or p['open_orders']!=[]: raise RuntimeError('Cancellation position mismatch')

def completed_key(row):
    return digest({k:row.get(k) for k in ('account_ref','client_id','order_id','permanent_id','order_ref','con_id','action','quantity')})

def reconcile(state,v):
    """Full account evidence, no retry on ambiguity. Source callback freshness checked by adapter."""
    if not state['authorization']: raise RuntimeError('No paper attestation')
    account=state['authorization']['account_ref']; intents=state['intents']; pending=state['pending']
    if v['account_ref']!=account: raise RuntimeError('Account changed')
    if any(o.get('account_ref')!=account for o in v['executions']+v['completed']+v['open_orders']): raise RuntimeError('Unexpected account evidence')
    existing={x['fill']['execution_id']:x['fill'] for x in intents.values() if x['fill']}
    matches={}
    for raw in v['executions']:
        e=stable(raw); eid=e['execution_id']; ref=e.get('order_ref')
        if eid in existing:
            if existing[eid]!=e: raise RuntimeError('Archived fill changed')
        elif eid in state['baseline']:
            if state['baseline'][eid]!=e: raise RuntimeError('Baseline execution changed')
        elif pending and ref==pending:
            fill_ok(intents[pending]['intent'],e)
            if eid in matches and matches[eid]!=e: raise RuntimeError('Conflicting execution')
            matches[eid]=e
        else: raise RuntimeError('Unexpected execution; inspect PAPER account')
    for o in v['completed']:
        ref=o.get('order_ref')
        if ref in intents:
            x=intents[ref]
            if not order_match(x['intent'],o):
                raise RuntimeError('Completed order identity mismatch')
            if x['state']=='CANCELLED' and (o.get('status') not in ('Cancelled','ApiCancelled') or o.get('permanent_id')!=x['cancel']['completed']['permanent_id']):
                raise RuntimeError('Certified cancellation changed')
        elif completed_key(o) not in state['baseline_orders']:
            raise RuntimeError('Unexpected completed order')
    expected=position_for(state)
    if not pending:
        if v['positions']!=expected or v['open_orders']: raise RuntimeError('Unexpected position/open order')
        return 'CONSISTENT',None
    i=intents[pending]['intent']; orders=v['open_orders']
    if any(not order_match(i,o) or o.get('tif')!='DAY' or num(o.get('limit_price',0))!=num(i['limit_price']) for o in orders) or len(orders)>1:
        raise RuntimeError('Unowned working order')
    if len(matches)>1: raise RuntimeError('Unexpected multiple execution rows')
    if matches:
        fill=next(iter(matches.values()))
        target={str(i['con_id']):'1' if i['action']=='BUY' else '-1'} if i['leg']=='ENTRY' else {}
        if v['positions']==target and not orders:
            return 'FILL',{'ref':pending,'fill':fill,'positions':target,'open_orders':[]}
        return 'WAIT_FILL_RECONCILIATION',None
    if v['positions']!=expected: return 'UNKNOWN_POSITION_NO_FILL',None
    if orders: return 'WORKING',orders[0]
    completed=[stable(o) for o in v['completed'] if order_match(i,o)]
    statuses=[st for st in v['statuses'] if st.get('client_id')==CLIENT_ID and st.get('order_id')==i['order_id']]
    if len(completed)==1 and len(statuses)==1:
        perm=completed[0].get('permanent_id')
        matches_by_identity=sum(e.get('permanent_id')==perm or (e.get('client_id')==CLIENT_ID and e.get('order_id')==i['order_id']) for e in v['executions'])
        cert={'ref':pending,'completed':completed[0],'status':statuses[0],'matching_execution_count':matches_by_identity,
              'positions':expected,'open_orders':[],'observed_at_utc':v['observed_at_utc']}
        try: certify_cancel(i,cert,state)
        except (ValueError,RuntimeError,KeyError,ArithmeticError): pass
        else: return 'CANCELLED',cert
    return 'SUBMISSION_UNKNOWN_NO_RETRY',None
