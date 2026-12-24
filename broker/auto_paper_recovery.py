"""Paper-intent reconciliation and cumulative accounting; broker READ ONLY.
No order transport, cancel, activation or real-money interface is implemented.
"""
import argparse
import json
import time
from contextlib import closing
from pathlib import Path
from decimal import Decimal
from broker.auto_paper_gate import DB, IntentJournal, readonly
from broker.auto_trader import CAPITAL, MULT, TICK, num, now_utc, ts
from broker.broker_ledger import ROOT, connect, digest, canonical_json, utc_now

FEE_DB = ROOT / 'data/broker/auto_paper_fees.db'


def history(path=DB):
    if not Path(path).exists():
        return []
    # Existing checksum verification; do not initialize a missing journal.
    journal = object.__new__(IntentJournal)
    with closing(readonly(path)) as c:
        c.execute('BEGIN')
        result = []
        for row in c.execute('SELECT ref FROM paper_intents ORDER BY rowid').fetchall():
            p, h = journal._read(c, row['ref'])
            if [e['state'] for e in h] not in (['READY'], ['READY','SUBMISSION_UNKNOWN'], ['READY','SUBMISSION_UNKNOWN','FILLED']):
                raise RuntimeError('Invalid intent lifecycle')
            result.append({'ref':row['ref'], 'intent':p, 'state':h[-1]['state'], 'evidence':h[-1]['evidence']})
        return result


def stable_execution(row):
    return {k:v for k,v in row.items() if k != 'received_at_utc'}


def validate_fill(ref, p, row, source='IBKR_API'):
    expected = {'source':source, 'order_ref':ref, 'account_ref':p['account_ref'],
        'con_id':p['con_id'], 'client_id':p['client_id'], 'order_id':p['order_id'],
        'side':'BOT' if p['action']=='BUY' else 'SLD'}
    if any(row.get(k)!=v for k,v in expected.items()):
        raise RuntimeError('Execution identity mismatch')
    if not row.get('execution_id') or type(row.get('permanent_id')) is not int or row['permanent_id'] <= 0:
        raise RuntimeError('Invalid execution identity')
    if num(row['quantity'])!=1 or num(row['cumulative_quantity'])!=1:
        raise RuntimeError('Invalid quantity')
    if source=='IBKR_API' and (row.get('symbol')!='MNQ' or not row.get('execution_time')):
        raise RuntimeError('Missing broker execution evidence')
    price, limit = num(row['price']), num(p['limit_price'])
    if price<=0 or price%TICK or (p['action']=='BUY' and price>limit) or (p['action']=='SELL' and price<limit):
        raise RuntimeError('Execution violates limit')


def summarize(rows, fees=None, source='IBKR_API'):
    fees = {} if fees is None else fees
    trades, active, pending, consumed = [], None, [], set()
    for r in rows:
        p, state = r['intent'], r['state']
        if state != 'FILLED':
            if pending: raise RuntimeError('Multiple unresolved intents')
            if p['leg']=='EXIT' and (active is None or p['signal_id']!=active['intent']['signal_id']):
                raise RuntimeError('Unowned pending exit')
            if p['leg']=='ENTRY' and active is not None: raise RuntimeError('Overlapping entry')
            pending.append(r)
            continue
        if pending: raise RuntimeError('Fill after unresolved intent')
        f = r['evidence']['execution']
        validate_fill(r['ref'],p,f,source)
        eid=f['execution_id']
        if eid in consumed: raise RuntimeError('Duplicate execution')
        consumed.add(eid)
        if p['leg']=='ENTRY':
            if active is not None: raise RuntimeError('Overlapping filled entry')
            active=r
            continue
        if active is None: raise RuntimeError('Unowned exit')
        a=active['intent']; e=active['evidence']['execution']
        if any(a[k]!=p[k] for k in ('signal_id','account_ref','con_id','quantity','client_id')) or a['action']==p['action']:
            raise RuntimeError('Exit does not match entry')
        gross=(num(f['price'])-num(e['price']))*MULT*(1 if a['action']=='BUY' else -1)
        ids=[e['execution_id'],eid]
        amounts=[num(fee_payload(fees[i])['amount']) for i in ids if i in fees]
        total=sum(amounts,Decimal(0)) if len(amounts)==2 else None
        trades.append({'signal_id':p['signal_id'],'gross_pnl_usd':str(gross),
            'execution_ids':ids,'fees_usd':str(total) if total is not None else None,
            'net_pnl_usd':str(gross-total) if total is not None else None})
        active=None
    gross=sum((num(t['gross_pnl_usd']) for t in trades),Decimal(0))
    # Open-entry fees do not belong to realized closed trade totals.
    net=sum((num(t['net_pnl_usd']) for t in trades),Decimal(0)) if all(t['net_pnl_usd'] is not None for t in trades) else None
    return {'closed_trades':len(trades),'gross_closed_pnl_usd':str(gross),
        'net_closed_pnl_usd':str(net) if net is not None else None,
        'closed_trade_equity_usd':str(CAPITAL+net) if net is not None else None,
        'fees_pending_trades':sum(t['fees_usd'] is None for t in trades),
        'active':active,'pending':pending,'trades':trades,'execution_ids':sorted(consumed)}


def snapshot_positions(snapshot, now=None):
    now=now or now_utc()
    if any(snapshot.get(k) is not True for k in ('connected','positions_verified','open_orders_verified')) or snapshot.get('order_submission_enabled') is not False or snapshot.get('requested_mode')!='PAPER':
        raise RuntimeError('Incomplete broker snapshot')
    if not 0 <= (now-ts(snapshot['timestamp_utc'])).total_seconds() <= 30:
        raise RuntimeError('Stale broker snapshot')
    result={}
    for p in snapshot['positions']:
        if p['symbol']!='MNQ' or p['security_type']!='FUT' or p['currency']!='USD' or p['con_id'] in result or num(p['quantity']) not in (Decimal(1),Decimal(-1)):
            raise RuntimeError('Unexpected position')
        result[p['con_id']]=num(p['quantity'])
    return result


def classify(rows, account_ref, snapshot, executions, completed, now=None, source='IBKR_API'):
    """Return recovery action only when evidence is exact. Never resend."""
    s=summarize(rows, source=source)
    positions=snapshot_positions(snapshot,now)
    if any(r['intent']['account_ref']!=account_ref for r in rows):
        raise RuntimeError('Journal account mismatch')
    if any(e.get('account_ref')!=account_ref for e in executions+completed):
        raise RuntimeError('Broker account mismatch')
    refs={r['ref']:r for r in rows}
    known={r['evidence']['execution']['execution_id']:stable_execution(r['evidence']['execution']) for r in rows if r['state']=='FILLED'}
    # Earlier manual Sandbox orders are deliberately excluded, but unknown
    # automated references or changes to known fills block recovery.
    for e in executions:
        if e.get('execution_id') in known and stable_execution(e)!=known[e['execution_id']]:
            raise RuntimeError('Historical fill changed')
        if str(e.get('order_ref','')).startswith('MNQA-') and e['order_ref'] not in refs:
            raise RuntimeError('Unknown automated execution reference')
        if e.get('order_ref') in refs and refs[e['order_ref']]['state']=='FILLED' and e.get('execution_id') not in known:
            raise RuntimeError('Extra execution for closed intent')
    for e in completed:
        if str(e.get('order_ref','')).startswith('MNQA-') and e['order_ref'] not in refs:
            raise RuntimeError('Unknown automated completed order')
    active=s['active']; pending=s['pending']
    expected={} if active is None else {active['intent']['con_id']:Decimal(1 if active['intent']['action']=='BUY' else -1)}
    result={'status':'CONSISTENT','recovery':None,'resubmit_allowed':False}
    if not pending:
        if positions!=expected or snapshot['open_orders']:
            result['status']='BLOCKED_UNEXPECTED_BROKER_STATE'
        return result
    r=pending[0]; p=r['intent']; ref=r['ref']
    matching=[stable_execution(e) for e in executions if e.get('order_ref')==ref]
    unique={}
    for e in matching:
        validate_fill(ref,p,e,source)
        key=e['execution_id']
        if key in unique and unique[key]!=e: raise RuntimeError('Conflicting duplicate fill')
        unique[key]=e
    if len(unique)>1: raise RuntimeError('Multiple fills require manual reconciliation')
    if r['state']=='READY':
        result['status']='BLOCKED_UNCLAIMED_INTENT' if not unique and positions==expected and not snapshot['open_orders'] else 'BLOCKED_UNEXPECTED_BROKER_STATE'
        return result
    if unique:
        e=next(iter(unique.values()))
        target={} if p['leg']=='EXIT' else {p['con_id']:Decimal(1 if p['action']=='BUY' else -1)}
        if positions==target and not snapshot['open_orders']:
            result.update(status='VERIFIED_FILL_RECOVERABLE',recovery={'ref':ref,'execution':e,'position_quantity':str(target.get(p['con_id'],0))})
        else: result['status']='BLOCKED_FILL_POSITION_MISMATCH'
        return result
    if snapshot['open_orders']:
        result['status']='BLOCKED_OPEN_ORDER_REVIEW'
    elif any(e.get('order_ref')==ref for e in completed):
        result['status']='BLOCKED_COMPLETED_WITHOUT_FILL'
    else: result['status']='BLOCKED_UNKNOWN_SUBMISSION'
    return result


def fee_payload(row):
    if row.get('currency')!='USD': raise RuntimeError('Fee currency mismatch')
    amount=num(row['amount'])
    if abs(amount)>=Decimal('1e100'): raise RuntimeError('Invalid fee')
    return {'currency':'USD','amount':str(amount.normalize())}


def load_fees(path=FEE_DB):
    if not Path(path).exists(): return {}
    with closing(readonly(path)) as c:
        result={}
        for r in c.execute('SELECT * FROM fee_reports'):
            data=json.loads(r['payload'])
            if digest({'execution_id':r['execution_id'],'payload':data})!=r['checksum']: raise RuntimeError('Fee checksum mismatch')
            result[r['execution_id']]=fee_payload(data)
        return result


def archive_fees(reports, allowed, path=FEE_DB):
    if Path(path).resolve().is_relative_to((ROOT/'data').resolve()) and Path(path).resolve()!=FEE_DB.resolve(): raise ValueError('Protected database')
    rows={eid:fee_payload(row) for eid,row in reports.items() if eid in allowed}
    if not rows: return
    with connect(path) as c:
        c.executescript('''CREATE TABLE IF NOT EXISTS fee_reports(execution_id TEXT PRIMARY KEY,payload TEXT NOT NULL,checksum TEXT NOT NULL,recorded_at TEXT NOT NULL);
            CREATE TRIGGER IF NOT EXISTS fee_no_update BEFORE UPDATE ON fee_reports BEGIN SELECT RAISE(ABORT,'append only'); END;
            CREATE TRIGGER IF NOT EXISTS fee_no_delete BEFORE DELETE ON fee_reports BEGIN SELECT RAISE(ABORT,'append only'); END;''')
        c.execute('BEGIN IMMEDIATE')
        for eid,p in rows.items():
            old=c.execute('SELECT payload,checksum FROM fee_reports WHERE execution_id=?',(eid,)).fetchone()
            h=digest({'execution_id':eid,'payload':p})
            if old:
                if old['payload']!=canonical_json(p) or old['checksum']!=h: raise RuntimeError('Conflicting fee evidence')
            else: c.execute('INSERT INTO fee_reports VALUES(?,?,?,?)',(eid,canonical_json(p),h,utc_now()))


def audit():
    from broker.ibkr_execution import ExecutionBroker
    from broker.portfolio_accounting import FeeClient
    from broker.risk_engine import account_reference
    from broker.auto_paper_gate import verify_isolated_local
    verify_isolated_local()
    rows=history(); b=ExecutionBroker(); b.client_id=65; b._client=FeeClient()
    try:
        b.connect(); account=account_reference(b.verify_account())
        before=b.get_snapshot(); before_positions=snapshot_positions(before)
        executions=b.get_execution_history(); completed=b.get_completed_orders()
        after=b.get_snapshot(); b.verify_account()
        if before_positions!=snapshot_positions(after) or before['open_orders']!=after['open_orders']:
            raise RuntimeError('Broker state changed during audit')
        with b._client.state_lock:
            if b._client.api_errors: raise RuntimeError('Broker returned API errors')
        result=classify(rows,account,after,executions,completed)
        # Report only; no journal writes unless a separate future recovery
        # service takes ownership and revalidates the broker snapshot.
        accounting=summarize(rows,load_fees())
        expected=set(accounting['execution_ids'])
        if expected:
            deadline=time.monotonic()+5
            while time.monotonic()<deadline:
                with b._client.state_lock:
                    if expected.issubset(b._client.fees): break
                time.sleep(.1)
            with b._client.state_lock:
                if expected.intersection(b._client.fee_conflicts): raise RuntimeError('Conflicting commission callbacks')
                fee_reports=dict(b._client.fees)
                if b._client.api_errors: raise RuntimeError('Broker returned API errors')
            # Only fee callbacks for exact execution IDs in verified journal
            # AND current execution history may be archived.
            visible={e['execution_id'] for e in executions}
            if result['status']=='CONSISTENT': archive_fees(fee_reports,expected & visible)
            accounting=summarize(rows,load_fees())
        print(json.dumps({'mode':'PAPER_RECOVERY_READ_ONLY','timestamp_utc':utc_now(),
            'reconciliation_status':result['status'],'recoverable_fill_detected':result['recovery'] is not None,
            'journal_intents':len(rows),'broker_positions':len(after['positions']),'broker_open_orders':len(after['open_orders']),
            'historical_executions_visible':len(executions),'historical_completed_orders_visible':len(completed),
            'closed_trades':accounting['closed_trades'],'gross_closed_pnl_usd':accounting['gross_closed_pnl_usd'],
            'net_closed_pnl_usd':accounting['net_closed_pnl_usd'],'closed_trade_equity_usd':accounting['closed_trade_equity_usd'],
            'fees_pending_trades':accounting['fees_pending_trades'],'resubmit_allowed':False,'broker_order_submission_enabled':False,
            'official_strategy_performance':False},indent=2))
        if result['status']!='CONSISTENT': raise SystemExit(2)
        print('READ-ONLY RECOVERY AUDIT: PASS (not execution authorization)')
    finally: b.disconnect()


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('command',choices=['audit']); p.parse_args(); audit()

if __name__=='__main__': main()
