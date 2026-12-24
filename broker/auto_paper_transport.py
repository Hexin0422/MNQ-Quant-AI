"""IBKR paper transport release candidate. Probe is read only; executable
transport is guarded by explicit local authorization and the existing stop.
No live-account support. One IOC limit attempt per interval leg.
"""
import argparse
import json
import time
from contextlib import closing
from decimal import Decimal
from getpass import getpass
from threading import Event

from broker.broker_ledger import ROOT, DB_PATH, connect, digest, canonical_json
from broker.auto_trader import (CAPITAL, MULT, MAX_DD, MIN_EQUITY, now_utc, ts,
    num, get_plans, validate_plan, contract_month, validated_quote)
from broker.auto_paper_gate import (DB, IntentJournal, evaluate, readonly,
    verify_isolated_local)
from broker.auto_paper_recovery import (history, summarize, classify,
    snapshot_positions, load_fees, archive_fees)
from broker.auto_supervisor import supervisor_lock

CLIENT_ID = 67
# This release candidate has not been exercised with the user's installed API.
# Keep executable transport unavailable until a reviewed integration release.
TRANSPORT_RELEASED = False
ARM_REASON = 'Dedicated IBKR paper transport authorized by operator'
RUN_DIR = ROOT/'data/broker/auto_paper_transport'


def approved(state, account_ref):
    return (state.get('halted') == 0 and state.get('account_ref') == account_ref
            and state.get('reason') == ARM_REASON)


def entry_blockers(plan, quote, equity, peak, now):
    # The legacy evaluate function never authorizes a transport. Retain
    # every economic, time and quote blocker; transport approval is separate.
    return [x for x in evaluate(plan,quote,equity,peak,now)['blockers']
            if x != 'TRANSPORT_NOT_AUTHORIZED']


def accounting(rows, fees):
    a = summarize(rows, fees)
    equity = a['closed_trade_equity_usd']
    if equity is None:
        return a, None, None
    running = peak = CAPITAL
    for trade in a['trades']:
        running += num(trade['net_pnl_usd'])
        peak = max(peak,running)
    if running != num(equity):
        raise RuntimeError('Equity mismatch')
    return a, running, peak


def margin_check(margin, equity, funds):
    # Account summary must establish USD before interpreting What-If fields.
    if margin.get('warning') or margin.get('commission_currency') != 'USD':
        raise RuntimeError('Margin warning or fee currency unverified')
    if margin.get('status') not in ('PreSubmitted','Submitted'):
        raise RuntimeError('Unexpected What-If status')
    init = num(margin['initMarginAfter']); maint = num(margin['maintMarginAfter'])
    change = num(margin['initMarginChange'])
    fee = num(margin['estimated_commission'])
    if not 0 < maint <= init <= equity or not 0 < change <= funds or not 0 <= fee <= 100:
        raise RuntimeError('Margin or estimated fee out of bounds')
    if init + fee > equity or change + fee > funds:
        raise RuntimeError('Insufficient funds')


def save_plan(plan, path=DB):
    from pathlib import Path
    path=Path(path).resolve()
    if path.is_relative_to((ROOT/'data').resolve()) and path!=DB.resolve():
        raise ValueError('Protected database')
    validate_plan(plan)
    with connect(path) as c:
        c.executescript('''CREATE TABLE IF NOT EXISTS transport_plans(
          signal_id TEXT PRIMARY KEY, payload TEXT NOT NULL, checksum TEXT NOT NULL);
          CREATE TRIGGER IF NOT EXISTS tp_no_update BEFORE UPDATE ON transport_plans BEGIN SELECT RAISE(ABORT,'append only'); END;
          CREATE TRIGGER IF NOT EXISTS tp_no_delete BEFORE DELETE ON transport_plans BEGIN SELECT RAISE(ABORT,'append only'); END;''')
        c.execute('BEGIN IMMEDIATE')
        row=c.execute('SELECT payload,checksum FROM transport_plans WHERE signal_id=?',(plan['signal_id'],)).fetchone()
        value=canonical_json(plan); h=digest(plan)
        if row:
            if row['payload']!=value or row['checksum']!=h: raise RuntimeError('Plan conflict')
        else: c.execute('INSERT INTO transport_plans VALUES(?,?,?)',(plan['signal_id'],value,h))


def load_plan(signal_id,path=DB):
    with closing(readonly(path)) as c:
        row=c.execute('SELECT payload,checksum FROM transport_plans WHERE signal_id=?',(signal_id,)).fetchone()
    if row is None: raise RuntimeError('Owned interval schedule unavailable')
    plan=json.loads(row['payload']); validate_plan(plan)
    if plan['signal_id']!=signal_id or digest(plan)!=row['checksum']:
        raise RuntimeError('Plan checksum mismatch')
    return plan


def claim_and_send(journal, intent, check, send):
    """Commit identity before transport. Never retry a reserved/unknown leg."""
    check()
    ref, created = journal.reserve(intent)
    if not created:
        raise RuntimeError('Existing intent; no resubmit')
    if journal.claim(ref) != intent:
        raise RuntimeError('Claim not acquired')
    check()
    send(ref, intent)
    return ref


def ensure_no_other_execution():
    verify_isolated_local()
    with closing(readonly(DB_PATH)) as c:
        if c.execute('SELECT COUNT(*) FROM order_intents').fetchone()[0]:
            raise RuntimeError('Original OMS must remain isolated')


def build_ioc(account, con_id, action, price):
    from broker.paper_preflight import build_limit_order
    contract, order = build_limit_order(account, con_id, action, price)
    order.tif = 'IOC'
    if order.transmit or order.whatIf or order.totalQuantity != 1 or order.orderType != 'LMT':
        raise RuntimeError('Invalid IOC order template')
    return contract, order


def sdk_check():
    # Constructs the actual installed API classes, but never connects.
    b = make_broker()
    contract, order = build_ioc('DU_TEST', 1, 'BUY', '25000.25')
    assert contract.symbol == 'MNQ' and contract.secType == 'FUT'
    assert order.tif == 'IOC' and not order.transmit and not order.whatIf
    assert b._client.id_ready is not None and b._client.margin_ready is not None
    assert isinstance(b._client.fees, dict)
    try:
        b._client.placeOrder(1, contract, order)
    except PermissionError:
        pass
    else:
        raise AssertionError('Original direct submit guard missing')
    print('INSTALLED IBAPI OBJECT CHECK: PASS; no connection or order')


def make_broker():
    # Lazy imports allow all deterministic tests to run without IBAPI.
    from ibapi.client import EClient
    from broker.margin_preview import MarginClient, make_whatif_order, verify_whatif
    from broker.portfolio_accounting import FeeClient
    from broker.paper_preflight import PreflightBroker, build_limit_order
    from broker.risk_engine import SafetyStore, account_reference

    class Client(MarginClient,FeeClient):
        def __init__(self):
            super().__init__(); self.id_ready=Event()
        def nextValidId(self,orderId):
            super().nextValidId(orderId); self.id_ready.set()
        def position(self,account,contract,position,avgCost):
            if account not in self.accounts:
                with self.state_lock: self.api_errors.append({'code':'UNEXPECTED_POSITION_ACCOUNT'})
                return
            super().position(account,contract,position,avgCost)
        def openOrder(self,orderId,contract,order,orderState):
            if order.account not in self.accounts:
                with self.state_lock: self.api_errors.append({'code':'UNEXPECTED_ORDER_ACCOUNT'})
                return
            if orderId==self.margin_order_id and Decimal(str(order.lmtPrice))!=self.margin_expected['price']:
                self.margin_error='What-If price mismatch'; self.margin_ready.set(); return
            super().openOrder(orderId,contract,order,orderState)

    class Broker(PreflightBroker):
        def __init__(self):
            super().__init__(); self.client_id=CLIENT_ID; self._client=Client(); self.used_id=0; self.sent=False
        def verify_account(self):
            if self.host!='127.0.0.1' or self.port!=7497 or self.client_id!=CLIENT_ID or not self.is_connected():
                raise RuntimeError('Unexpected paper endpoint')
            accounts=self.get_accounts()
            if len(accounts)!=1 or not accounts[0].startswith('DU'):
                raise RuntimeError('Paper-account identity not accepted')
            account=accounts[0]; SafetyStore().verify_account(account_reference(account)); return account
        def require_approval(self):
            if not TRANSPORT_RELEASED: raise PermissionError('Transport release locked')
            account=self.verify_account()
            if not approved(SafetyStore().status(),account_reference(account)):
                raise PermissionError('Paper transport is not armed')
            ensure_no_other_execution(); self.clean_errors(); return account
        def clean_errors(self):
            with self._client.state_lock:
                if self._client.api_errors:
                    raise RuntimeError('IBKR errors; inspect TWS and reconnect')
        def next_id(self):
            self._client.id_ready.clear(); self._client.reqIds(-1)
            if not self._client.id_ready.wait(15): raise TimeoutError('Order ID unavailable')
            self.clean_errors()
            self.used_id=max(self.used_id+1,self._client.next_order_id,1)
            return self.used_id
        def state(self, rows):
            account=account_reference(self.verify_account())
            before=self.get_snapshot(); pos=snapshot_positions(before)
            executions=self.get_execution_history(); completed=self.get_completed_orders()
            after=self.get_snapshot()
            if pos!=snapshot_positions(after) or before['open_orders']!=after['open_orders']:
                raise RuntimeError('Broker state changed during reconciliation')
            self.clean_errors()
            for e in executions+completed+after['open_orders']:
                if type(e.get('order_id')) is int: self.used_id=max(self.used_id,e['order_id'])
            return classify(rows,account,after,executions,completed),after,executions
        def quote(self,symbol):
            raw=self.get_mnq_quote(contract_month(symbol))
            q=validated_quote(raw,symbol,now_utc())
            # Delayed-data notice is acceptable for probe only; no send path.
            return q
        def usd_funds(self):
            rows=self.get_account_summary(); self.clean_errors()
            def get(metric):
                values=[num(r['value']) for r in rows if r['metric']==metric and r['currency']=='USD']
                if len(values)!=1 or values[0]<=0: raise RuntimeError('USD funds unverified')
                return values[0]
            get('NetLiquidation'); return min(get('AvailableFunds'),get('ExcessLiquidity'))
        def whatif(self,q,action,price):
            account=self.require_approval(); c=self._client
            contract,order=make_whatif_order(account,q['con_id'],action,price)
            verify_whatif(contract,order,account)
            c.margin_order_id=self.next_id(); c.margin_expected={'con_id':q['con_id'],'account':account,'action':action,'price':num(price)}
            c.margin_ready.clear()
            EClient.placeOrder(c,c.margin_order_id,contract,order)
            if not c.margin_ready.wait(20): raise TimeoutError('What-If unavailable')
            self.clean_errors()
            if c.margin_error or c.margin_result is None: raise RuntimeError('What-If rejected or unverified')
            return c.margin_result
        def send(self,ref,p):
            account=self.require_approval()
            if p['account_ref']!=account_reference(account) or p['client_id']!=CLIENT_ID or p['order_id']!=self.used_id or p['quantity']!=1:
                raise RuntimeError('Transport identity mismatch')
            if self.sent: raise RuntimeError('Connection already attempted an executable order')
            matches=[r for r in history() if r['ref']==ref]
            if len(matches)!=1 or matches[0]['state']!='SUBMISSION_UNKNOWN' or matches[0]['intent']!=p:
                raise RuntimeError('Durable claimed intent unavailable')
            contract,order=build_ioc(account,p['con_id'],p['action'],p['limit_price'])
            order.orderRef=ref; order.transmit=True
            if order.whatIf or not order.transmit or order.totalQuantity!=1 or order.orderType!='LMT':
                raise RuntimeError('Unexpected executable order')
            # Sole executable order route. No automatic repeat or replacement.
            self.sent=True
            EClient.placeOrder(self._client,p['order_id'],contract,order)
        def record_fees(self,rows,executions):
            ids=set(summarize(rows)['execution_ids']) & {r['execution_id'] for r in executions}
            with self._client.state_lock:
                if ids.intersection(self._client.fee_conflicts): raise RuntimeError('Conflicting fees')
                fees=dict(self._client.fees)
            archive_fees(fees,ids)
    return Broker()


def arm():
    if not TRANSPORT_RELEASED:
        raise PermissionError('Transport release locked; use probe and sdk-check only')
    # An explicit local setup operation, never called from the scheduler.
    # Manual TWS paper-session verification is necessary; DU/port alone is not proof.
    from broker.risk_engine import SafetyStore, account_reference
    from broker.auto_paper_gate import DB
    ensure_no_other_execution()
    with supervisor_lock(RUN_DIR):
        b=make_broker()
        try:
            b.connect(); account=b.verify_account(); rows=history()
            r,s,_=b.state(rows)
            if r['status']!='CONSISTENT' or s['positions'] or s['open_orders']:
                raise RuntimeError('Clean flat broker account required')
            a,eq,peak=accounting(rows,load_fees())
            if eq is None or eq<MIN_EQUITY or 1-eq/peak>=MAX_DD: raise RuntimeError('Accounting or drawdown block')
            plans=get_plans()
            if not plans: raise RuntimeError('No validated signal')
            q=b.quote(plans[0]['contract'])
            if q['quote_type']!='LIVE': raise RuntimeError('LIVE market data required; authorization unchanged')
            b.clean_errors()
            print('Verify red simulated trading banner in TWS. Never authorize a live session.')
            if getpass('Type the exact PAPER account ID: ')!=account or input('Type AUTHORIZE PAPER ONLY: ')!='AUTHORIZE PAPER ONLY':
                raise PermissionError('Paper authorization not confirmed')
            b.verify_account(); ensure_no_other_execution()
            r,s,_=b.state(rows)
            if r['status']!='CONSISTENT' or s['positions'] or s['open_orders']: raise RuntimeError('State changed')
            store=SafetyStore()
            # Existing stop remains authoritative. Do not use arm-preview.
            from broker.broker_ledger import utc_now
            with connect(store.db_path) as c:
                c.execute('BEGIN IMMEDIATE')
                changed=c.execute('UPDATE safety_state SET halted=0,reason=?,updated_at_utc=? WHERE id=1 AND account_ref=? AND halted=1',(ARM_REASON,utc_now(),account_reference(account))).rowcount
                if changed!=1: raise RuntimeError('Existing safety state changed; no authorization')
            print('Paper transport armed; no orders sent. Operator attestation, not independent API proof.')
        finally: b.disconnect()


def probe():
    from broker.risk_engine import SafetyStore,account_reference
    b=make_broker()
    try:
        b.connect(); account=b.verify_account(); rows=history(); result,snapshot,_=b.state(rows)
        a,eq,peak=accounting(rows,load_fees()); plans=get_plans(); checks=[]
        try: ensure_no_other_execution(); isolated=True
        except Exception: isolated=False
        for p in plans:
            # Separate socket per probe is unnecessary for a shared MNQ contract;
            # distinct symbols get a new broker connection below via cycle.
            if checks and p['contract']!=plans[0]['contract']: continue
            if not checks: q=b.quote(p['contract'])
            if eq is None or eq<=0:
                checks.append({'prediction_id':p['prediction_id'],'quote_type':q['quote_type'],'blockers':['ACCOUNTING_UNVERIFIED_OR_NONPOSITIVE']})
                continue
            report=evaluate(p,q,eq,peak,now_utc())
            checks.append({'prediction_id':p['prediction_id'],'quote_type':q['quote_type'],'estimated_daily_risk_usd':report['estimated_daily_risk_usd'],'blockers':report['blockers']})
        print(json.dumps({'mode':'TRANSPORT_READ_ONLY_PROBE','reconciliation':result['status'],
              'local_and_original_oms_isolated':isolated,'explicitly_armed':approved(SafetyStore().status(),account_reference(account)),
              'paper_session_independently_verified':False,'accounting_verified':eq is not None,
              'transport_release_locked':not TRANSPORT_RELEASED,
              'plans':checks,'other_contract_plans_not_probed':len(plans)-len(checks),'orders_sent':0},indent=2))
    finally: b.disconnect()


def cycle():
    from broker.risk_engine import SafetyStore,account_reference
    with supervisor_lock(RUN_DIR):
        b=make_broker()
        try:
            b.connect(); account=account_reference(b.verify_account()); rows=history()
            result,snapshot,executions=b.state(rows)
            if result['status']=='VERIFIED_FILL_RECOVERABLE':
                # Exact broker evidence only. No synthetic callback accepted.
                rec=result['recovery']; IntentJournal().reconcile_fill(rec['ref'],rec['execution'],rec['position_quantity'],[])
                rows=history(); b.record_fees(rows,executions)
                return 'RECOVERED_FILL'
            if result['status']!='CONSISTENT': return result['status']
            b.record_fees(rows,executions); a,eq,peak=accounting(rows,load_fees())
            active=a['active']
            if not approved(SafetyStore().status(),account):
                return 'HALTED_OPEN_POSITION_REVIEW' if active else 'HALTED'
            if not TRANSPORT_RELEASED: return 'TRANSPORT_RELEASE_LOCKED'
            b.require_approval()
            if active:
                p=load_plan(active['intent']['signal_id']); old=active['intent']
                # Time exit is not contingent on fresh research or fee availability.
                if now_utc()<ts(p['exit']): return 'HOLDING_UNTIL_EXIT'
                q=b.quote(p['contract'])
                if q['quote_type']!='LIVE' or q['con_id']!=old['con_id']: return 'EXIT_BLOCKED_QUOTE'
                action='SELL' if old['action']=='BUY' else 'BUY'
                price=q['bid'] if action=='SELL' else q['ask']; leg='EXIT'
            else:
                if eq is None: return 'FEES_PENDING'
                used={r['intent']['signal_id'] for r in rows}
                plans=sorted(get_plans(),key=lambda p:p['entry'])
                from broker.auto_trader import ENTRY_WINDOW
                from datetime import timedelta
                now=now_utc()
                plans=[p for p in plans if p['signal_id'] not in used and p['direction']!='FLAT' and ts(p['entry'])+timedelta(minutes=1)<=now<=ts(p['entry'])+ENTRY_WINDOW and now<ts(p['exit'])]
                if not plans: return 'NO_ELIGIBLE_ENTRY'
                p=plans[0]; q=b.quote(p['contract'])
                blockers=entry_blockers(p,q,eq,peak,now_utc())
                if blockers: return 'ENTRY_BLOCKED:'+','.join(blockers)
                action='BUY' if p['direction']=='LONG' else 'SELL'; price=q['ask'] if action=='BUY' else q['bid']; leg='ENTRY'
                funds=b.usd_funds(); margin_check(b.whatif(q,action,price),eq,funds)
                save_plan(p)
            # Reconcile again immediately before allocating order identity.
            r,s,_=b.state(rows)
            if r['status']!='CONSISTENT': return r['status']
            fresh=b.quote(p['contract'])
            if fresh['quote_type']!='LIVE' or fresh['con_id']!=q['con_id']: return 'QUOTE_CHANGED'
            # Do not silently change a margin-previewed limit. Wait for next cycle.
            if (fresh['ask'] if action=='BUY' else fresh['bid'])!=price: return 'LIMIT_CHANGED_RECHECK'
            if leg=='ENTRY' and entry_blockers(p,fresh,eq,peak,now_utc()): return 'ENTRY_RECHECK_BLOCKED'
            if leg=='EXIT' and now_utc()<ts(p['exit']): return 'EXIT_TOO_EARLY'
            oid=b.next_id()
            intent={'signal_id':p['signal_id'],'leg':leg,'account_ref':account,'con_id':fresh['con_id'],
                    'action':action,'quantity':1,'limit_price':price,'client_id':CLIENT_ID,'order_id':oid}
            def check():
                b.require_approval()
                if not 0<=(now_utc()-ts(fresh['observed_at'])).total_seconds()<=15: raise RuntimeError('Quote expired before send')
                if leg=='ENTRY' and entry_blockers(p,fresh,eq,peak,now_utc()): raise RuntimeError('Entry recheck failed')
            claim_and_send(IntentJournal(),intent,check,b.send)
            # Never report a fill from the return value of placeOrder.
            return 'IOC_SUBMISSION_UNKNOWN_AWAIT_RECONCILIATION'
        finally: b.disconnect()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['probe','sdk-check','arm','once','watch'])
    command=parser.parse_args().command
    if command=='probe': probe(); return
    if command=='sdk-check': sdk_check(); return
    if command=='arm': arm(); return
    while True:
        try:
            outcome=cycle(); print(now_utc().isoformat(),outcome,flush=True)
        except Exception as exc:
            print(now_utc().isoformat(),'BLOCKED',type(exc).__name__,flush=True)
            if command=='once': raise
        if command=='once': return
        time.sleep(60)

if __name__=='__main__': main()
