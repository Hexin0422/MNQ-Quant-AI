"""Read-only IBKR paper entry planning; durable order-intent recovery core.
No TWS placeOrder/cancelOrder call exists in this module. The submit callable
in IntentJournal is exercised only with synthetic transports by the tests.
"""
import argparse
import json
import sqlite3
from decimal import Decimal
from datetime import timedelta
from contextlib import closing
from pathlib import Path

from broker.broker_ledger import ROOT, connect, canonical_json, digest, utc_now
from broker.auto_trader import (get_plans, validate_plan, ts, now_utc, num,
    validated_quote, contract_month, CAPITAL, MULT, MIN_EQUITY, MAX_LEVERAGE,
    RISK_BUDGET, MAX_DD, ENTRY_WINDOW, TICK)

DB = ROOT / 'data/broker/auto_paper_intents.db'
MODE = 'PAPER_ENTRY_PREFLIGHT_ONLY'


def evaluate(plan, quote, equity=CAPITAL, peak=CAPITAL, now=None):
    """Pure preflight: current quote is an estimate, not a future fill."""
    validate_plan(plan)
    now = now or now_utc()
    equity, peak = num(equity), num(peak)
    if equity <= 0 or peak < equity:
        raise ValueError('Invalid strategy equity/peak')
    if quote['contract'] != plan['contract'] or type(quote['con_id']) is not int or quote['con_id'] <= 0:
        raise ValueError('Contract mismatch')
    bid, ask = num(quote['bid']), num(quote['ask'])
    if not 0 < bid <= ask or bid % TICK or ask % TICK or ask-bid > Decimal('5'):
        raise ValueError('Invalid quote prices')
    if not 0 <= (now-ts(quote['observed_at'])).total_seconds() <= 15:
        raise ValueError('Stale quote observation')
    if quote['quote_type'] not in ('LIVE', 'DELAYED'):
        raise ValueError('Invalid quote type')
    entry, exit_ = ts(plan['entry']), ts(plan['exit'])
    if ts(plan['registered']) > now:
        raise ValueError('Future registration')
    direction = plan['direction']
    price = ask if direction == 'LONG' else bid if direction == 'SHORT' else ask
    # Risk uses the higher quote for conservative notional on either side.
    notional = ask * MULT
    volatility = num(plan['volatility'])
    risk = notional * volatility
    budget = equity * RISK_BUDGET
    blockers = []
    if now < entry + timedelta(minutes=1): blockers.append('BEFORE_ENTRY_WINDOW')
    if now > entry + ENTRY_WINDOW or now >= exit_: blockers.append('ENTRY_WINDOW_EXPIRED')
    if direction == 'FLAT': blockers.append('FLAT_SIGNAL')
    if equity < MIN_EQUITY: blockers.append('MIN_EQUITY')
    if 1-equity/peak >= MAX_DD: blockers.append('DRAWDOWN_LIMIT')
    if notional/equity > MAX_LEVERAGE: blockers.append('LEVERAGE_LIMIT')
    if risk > budget: blockers.append('DAILY_RISK_BUDGET')
    if quote['quote_type'] != 'LIVE': blockers.append('LIVE_QUOTE_UNAVAILABLE')
    # Even a LIVE quote is not an independent exchange timestamp proof.
    blockers.append('TRANSPORT_NOT_AUTHORIZED')
    return {'prediction_id':plan['prediction_id'], 'signal_id':plan['signal_id'],
        'contract':plan['contract'], 'con_id':quote['con_id'], 'direction':direction,
        'entry_time_utc':plan['entry'], 'exit_time_utc':plan['exit'],
        'quote_type':quote['quote_type'], 'quote_observed_at':quote['observed_at'],
        'indicative_limit_price':str(price), 'quantity':int(direction!='FLAT'),
        'strategy_equity_usd':str(equity), 'notional_usd':str(notional),
        'leverage':str(notional/equity), 'frozen_daily_volatility':str(volatility),
        'estimated_daily_risk_usd':str(risk), 'daily_risk_budget_usd':str(budget),
        'estimated_daily_risk_pct':str(risk/equity*100),
        'equity_needed_for_risk_budget_usd':str(risk/RISK_BUDGET),
        'risk_preview_passed':not any(b in blockers for b in ('MIN_EQUITY','DRAWDOWN_LIMIT','LEVERAGE_LIMIT','DAILY_RISK_BUDGET')),
        'blockers':blockers, 'execution_authorized':False,
        'order_submission_enabled':False, 'official_strategy_performance':False}


def readonly(path):
    c = sqlite3.connect(Path(path).resolve().as_uri()+'?mode=ro', uri=True)
    c.row_factory=sqlite3.Row
    c.execute('PRAGMA query_only=ON')
    return c


def verify_isolated_local():
    # Reuse the simulator's checksum-verifying state replay, without opening
    # its database writable or running its initializer.
    from broker.auto_trader import DB as LOCAL_DB, Engine
    if not LOCAL_DB.exists():
        return
    with closing(readonly(LOCAL_DB)) as c:
        c.execute('BEGIN')
        state=Engine.state(None,c)
    if state['enabled'] or state['active'] is not None:
        raise RuntimeError('Halt the local simulator and resolve any local position first')


def probe():
    from broker.paper_preflight import PreflightBroker, build_limit_order
    from broker.risk_engine import validate_snapshot, account_reference
    verify_isolated_local()
    plans=get_plans()
    if not plans:
        print(json.dumps({'mode':MODE,'plans':[], 'order_submission_enabled':False},indent=2)); return
    # New independent connection for each contract; no shared quote callback state.
    reports=[]
    for symbol in sorted({p['contract'] for p in plans}):
        b=PreflightBroker(); b.client_id=65
        try:
            b.connect(); account=b.verify_account()
            if b.host!='127.0.0.1' or b.port!=7497:
                raise RuntimeError('Unexpected local TWS endpoint')
            snapshot=b.get_snapshot(); validate_snapshot(snapshot)
            # Read production ledger, do not initialize or alter it.
            from broker.broker_ledger import DB_PATH
            with closing(readonly(DB_PATH)) as c:
                if c.execute('SELECT COUNT(*) FROM order_intents').fetchone()[0]:
                    raise RuntimeError('Production OMS not empty; reconciliation required')
            funds=b.get_account_summary()
            amounts=[num(x['value']) for x in funds if x['metric']=='AvailableFunds' and x['currency']=='USD']
            if len(amounts)!=1 or amounts[0]<=0: raise RuntimeError('Available funds unverified')
            with b._client.state_lock:
                if b._client.api_errors: raise RuntimeError('Account/contract query errors')
            raw=b.get_mnq_quote(contract_month(symbol))
            quote=validated_quote(raw,symbol,now_utc())
            for p in plans:
                if p['contract']!=symbol: continue
                report=evaluate(p,quote,now=now_utc())
                if p['direction']!='FLAT':
                    action='BUY' if p['direction']=='LONG' else 'SELL'
                    contract,order=build_limit_order(account,quote['con_id'],action,report['indicative_limit_price'])
                    if order.transmit or order.whatIf or order.totalQuantity!=1:
                        raise RuntimeError('Unexpected order preview flags')
                    report['order_object_preview']={'action':order.action,'quantity':str(order.totalQuantity),'order_type':order.orderType,'limit_price':report['indicative_limit_price'],'transmit':False,'what_if':False,'con_id':contract.conId}
                reports.append(report)
            # Confirm that no broker state changed during the read-only probe.
            b.verify_account(); validate_snapshot(b.get_snapshot())
        finally:
            b.disconnect()
    print(json.dumps({'mode':MODE,'capital_basis':'NEW_INDEPENDENT_EXPERIMENT_35000_USD',
        'account_whitelist_verified':True,'local_kill_switch_active':True,
        'account_flat_at_probe':True,'paper_session_independently_verified':False,
        'margin_what_if_performed':False,'plans':reports,'order_submission_enabled':False},indent=2))
    print('READ-ONLY PAPER ENTRY PREFLIGHT: PASS (diagnostics only; blockers may remain)')


class IntentJournal:
    """Offline transport contract. A claim is durable before any send attempt.
    Unknown sends never automatically return to READY. This is not yet a broker adapter.
    """
    def __init__(self,path=DB):
        self.path=Path(path)
        allowed=(ROOT/'data/broker/auto_paper_intents.db').resolve()
        if self.path.resolve().is_relative_to((ROOT/'data').resolve()) and self.path.resolve()!=allowed:
            raise ValueError('Original database protected')
        with connect(self.path) as c:
            c.executescript('''CREATE TABLE IF NOT EXISTS paper_intents (
              ref TEXT PRIMARY KEY, payload TEXT NOT NULL, checksum TEXT NOT NULL,
              recorded_at TEXT NOT NULL);
              CREATE TABLE IF NOT EXISTS paper_intent_events (
              seq INTEGER PRIMARY KEY AUTOINCREMENT, ref TEXT NOT NULL REFERENCES paper_intents(ref),
              state TEXT NOT NULL, evidence TEXT NOT NULL, checksum TEXT NOT NULL, recorded_at TEXT NOT NULL);
              CREATE TRIGGER IF NOT EXISTS pi_no_update BEFORE UPDATE ON paper_intents BEGIN SELECT RAISE(ABORT,'append only'); END;
              CREATE TRIGGER IF NOT EXISTS pi_no_delete BEFORE DELETE ON paper_intents BEGIN SELECT RAISE(ABORT,'append only'); END;
              CREATE TRIGGER IF NOT EXISTS pe_no_update BEFORE UPDATE ON paper_intent_events BEGIN SELECT RAISE(ABORT,'append only'); END;
              CREATE TRIGGER IF NOT EXISTS pe_no_delete BEFORE DELETE ON paper_intent_events BEGIN SELECT RAISE(ABORT,'append only'); END;''')

    def _event(self,c,ref,state,evidence):
        body={'ref':ref,'state':state,'evidence':evidence,'recorded_at':utc_now()}
        c.execute('INSERT INTO paper_intent_events(ref,state,evidence,checksum,recorded_at) VALUES(?,?,?,?,?)',(ref,state,canonical_json(evidence),digest(body),body['recorded_at']))

    def _read(self,c,ref):
        row=c.execute('SELECT * FROM paper_intents WHERE ref=?',(ref,)).fetchone()
        if row is None: raise KeyError('Unknown intent')
        p=json.loads(row['payload'])
        if digest(p)!=row['checksum']: raise RuntimeError('Intent checksum mismatch')
        history=[]
        for e in c.execute('SELECT * FROM paper_intent_events WHERE ref=? ORDER BY seq',(ref,)):
            evidence=json.loads(e['evidence'])
            if digest({'ref':ref,'state':e['state'],'evidence':evidence,'recorded_at':e['recorded_at']})!=e['checksum']:
                raise RuntimeError('Event checksum mismatch')
            history.append({'state':e['state'],'evidence':evidence})
        if not history: raise RuntimeError('Missing intent history')
        return p,history

    def reserve(self,p):
        required={'signal_id','leg','account_ref','con_id','action','quantity','limit_price','client_id','order_id'}
        if set(p)!=required or p['leg'] not in ('ENTRY','EXIT') or p['action'] not in ('BUY','SELL') or type(p['quantity']) is not int or p['quantity']!=1:
            raise ValueError('Invalid intent')
        if any(type(p[k]) is not int or p[k]<=0 for k in ('con_id','client_id','order_id')): raise ValueError('Invalid identity')
        if not all(isinstance(p[k],str) and len(p[k])==64 and all(ch in '0123456789abcdef' for ch in p[k]) for k in ('signal_id','account_ref')): raise ValueError('Invalid references')
        price=num(p['limit_price'])
        if price<=0 or price%TICK: raise ValueError('Invalid limit price')
        ref='MNQA-'+digest({'signal_id':p['signal_id'],'leg':p['leg'],'account_ref':p['account_ref']})[:24]
        with connect(self.path) as c:
            c.execute('BEGIN IMMEDIATE')
            if c.execute('SELECT 1 FROM paper_intents WHERE ref=?',(ref,)).fetchone():
                old,_=self._read(c,ref)
                if old!=p: raise RuntimeError('Conflicting intent; no retry')
                return ref,False
            # One owned interval at a time; an uncertain prior entry or exit
            # blocks any new interval. Never infer ownership from position alone.
            prior=[]
            for r in c.execute('SELECT ref FROM paper_intents').fetchall():
                other,hist=self._read(c,r['ref'])
                if (other['client_id'],other['order_id'])==(p['client_id'],p['order_id']):
                    raise RuntimeError('Broker order identity already reserved')
                prior.append((other,hist[-1]['state']))
            if p['leg']=='ENTRY':
                exited={o['signal_id'] for o,state in prior if o['leg']=='EXIT' and state=='FILLED'}
                if any(state!='FILLED' or (o['leg']=='ENTRY' and o['signal_id'] not in exited) for o,state in prior):
                    raise RuntimeError('Unresolved prior interval')
            else:
                entries=[o for o,state in prior if o['leg']=='ENTRY' and state=='FILLED' and o['signal_id']==p['signal_id']]
                if len(entries)!=1: raise RuntimeError('No verified owned entry')
                entry=entries[0]
                if any(entry[k]!=p[k] for k in ('account_ref','con_id','quantity','client_id')) or entry['action']==p['action']:
                    raise RuntimeError('Exit does not reduce owned position')
            c.execute('INSERT INTO paper_intents VALUES(?,?,?,?)',(ref,canonical_json(p),digest(p),utc_now()))
            self._event(c,ref,'READY',{})
        return ref,True

    def claim(self,ref):
        with connect(self.path) as c:
            c.execute('BEGIN IMMEDIATE'); p,h=self._read(c,ref)
            if h[-1]['state']!='READY': return None
            self._event(c,ref,'SUBMISSION_UNKNOWN',{'reason':'Claim recorded before transport invocation; never auto retry'})
            return p

    def simulate_send(self,ref,synthetic_transport):
        # Intentionally no actual IBKR callable and no CLI route to this method.
        if self.path.resolve()==DB.resolve(): raise PermissionError('Synthetic send forbidden on production path')
        p=self.claim(ref)
        if p is None: return False
        synthetic_transport(ref,p) # if this throws, claim remains unknown
        return True

    def reconcile_fill(self,ref,execution,position_quantity,open_order_refs):
        """Require exact execution evidence and resulting position. No inferred fills."""
        with connect(self.path) as c:
            c.execute('BEGIN IMMEDIATE'); p,h=self._read(c,ref)
            if h[-1]['state']=='FILLED':
                if h[-1]['evidence']['execution']!=execution: raise RuntimeError('Conflicting fill')
                return False
            if h[-1]['state']!='SUBMISSION_UNKNOWN': raise RuntimeError('Intent not claimed')
            expected={'order_ref':ref,'account_ref':p['account_ref'],'con_id':p['con_id'],'client_id':p['client_id'],'order_id':p['order_id'],'side':'BOT' if p['action']=='BUY' else 'SLD'}
            if any(execution.get(k)!=v for k,v in expected.items()): raise RuntimeError('Execution identity mismatch')
            if execution.get('source') not in ('SYNTHETIC','IBKR_API') or not execution.get('execution_id') or type(execution.get('permanent_id')) is not int or execution['permanent_id']<=0: raise RuntimeError('Invalid execution evidence')
            if num(execution['quantity'])!=1 or num(execution['cumulative_quantity'])!=1: raise RuntimeError('Unexpected fill quantity')
            price=num(execution['price']); limit=num(p['limit_price'])
            if price<=0 or price%TICK or (p['action']=='BUY' and price>limit) or (p['action']=='SELL' and price<limit): raise RuntimeError('Fill price mismatch')
            target=0 if p['leg']=='EXIT' else (1 if p['action']=='BUY' else -1)
            if num(position_quantity)!=target or open_order_refs!=[]: raise RuntimeError('Broker position/orders mismatch')
            # Prevent same execution ID from being assigned to multiple intents.
            for e in c.execute("SELECT evidence FROM paper_intent_events WHERE state='FILLED'"):
                if json.loads(e[0])['execution']['execution_id']==execution['execution_id']: raise RuntimeError('Execution already consumed')
            self._event(c,ref,'FILLED',{'execution':execution,'position_quantity':str(position_quantity),'open_order_refs':[]})
            return True

    def status(self,ref):
        with connect(self.path) as c:
            _,history=self._read(c,ref)
            return history[-1]['state']


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['probe'])
    parser.parse_args(); probe()

if __name__=='__main__': main()
