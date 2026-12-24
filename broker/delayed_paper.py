"""Explicitly authorized, PAPER-only delayed quote experiment. Default disarmed.
First strategy round trip must be supervised. No live-account route.
"""
import argparse
import inspect
import json
import time
import traceback
from contextlib import closing
from datetime import timedelta
from getpass import getpass
from pathlib import Path
from threading import Event
from decimal import Decimal

from broker.delayed_paper_core import (MODE, DB, RUN, CLIENT_ID, FLAGS, CAPITAL, MULT, MAX_DD, MIN_EQUITY,
    ARM_DAYS, MAX_EXIT_ATTEMPTS, CANCEL_AFTER, Journal, now_utc, ts, num, stamp, window,
    quote_price,risk,ref_for,ledger,position_for,allowed_entry,reconcile,fee_value,stable,completed_key,order_match)
from broker.forward_ibkr import Journal as ShadowJournal, contract_identity, heartbeat
from broker.auto_trader import contract_month, ENTRY_WINDOW
from broker.auto_supervisor import supervisor_lock
from broker.auto_paper_gate import readonly
from broker.auto_paper_recovery import history
from broker.auto_paper_transport import ensure_no_other_execution, margin_check

def isolated():
    from broker.auto_paper_transport import TRANSPORT_RELEASED
    if TRANSPORT_RELEASED: raise RuntimeError("Original transport must remain locked")
    ensure_no_other_execution()
    if history(): raise RuntimeError('Original transport intents must remain empty')

def make_broker():
    from ibapi.client import EClient
    from ibapi.contract import Contract
    from ibapi.order_cancel import OrderCancel
    from broker.paper_quote import ScopedQuoteClient, fetch_book
    from broker.margin_preview import MarginClient, make_whatif_order, verify_whatif
    from broker.portfolio_accounting import FeeClient
    from broker.paper_preflight import PreflightBroker, build_limit_order
    from broker.risk_engine import SAFETY_DB,account_reference
    # Validate actual installed SDK before a DAY order can be considered.
    inspect.signature(EClient.cancelOrder).bind(None,1,OrderCancel())

    class Client(ScopedQuoteClient,MarginClient,FeeClient):
        def __init__(self):
            super().__init__(); self.id_ready=Event(); self.owned_cancel_id=None
        def nextValidId(self,orderId):
            super().nextValidId(orderId); self.id_ready.set()
        def error(self,reqId,errorTime,errorCode,errorString,advancedOrderRejectJson=''):
            if self.route_paper_quote_error(reqId,errorCode): return
            if errorCode==202 and reqId==self.owned_cancel_id: return
            super().error(reqId,errorTime,errorCode,errorString,advancedOrderRejectJson)
        def position(self,account,contract,position,avgCost):
            if account not in self.accounts:
                with self.state_lock: self.api_errors.append({'code':'UNEXPECTED_ACCOUNT'})
                return
            super().position(account,contract,position,avgCost)
        def openOrder(self,orderId,contract,order,state):
            if order.account not in self.accounts:
                with self.state_lock: self.api_errors.append({'code':'UNEXPECTED_ACCOUNT'})
                return
            if orderId==self.margin_order_id:
                if num(order.lmtPrice)!=self.margin_expected['price'] or order.tif!='DAY':
                    self.margin_error='What-if price/tif mismatch'; self.margin_ready.set(); return
                super().openOrder(orderId,contract,order,state); return
            super().openOrder(orderId,contract,order,state)
            with self.state_lock:
                row=self.open_orders[(order.clientId,orderId)]
                row.update(order_ref=order.orderRef,account_ref=account_reference(order.account),
                           tif=order.tif,limit_price=str(order.lmtPrice))
        def reqGlobalCancel(self,*args,**kwargs): raise PermissionError('Global cancel prohibited')

    class Broker(PreflightBroker):
        def __init__(self):
            super().__init__(); self.client_id=CLIENT_ID; self._client=Client(); self.used=0; self.sent=False
        def verify_account(self):
            if (self.host,self.port,self.client_id)!=('127.0.0.1',7497,CLIENT_ID): raise PermissionError('Unexpected endpoint')
            accounts=self.get_accounts()
            if len(accounts)!=1 or not accounts[0].startswith('DU'): raise PermissionError('PAPER account required')
            with closing(readonly(SAFETY_DB)) as c:
                state=c.execute('SELECT account_ref,halted FROM safety_state WHERE id=1').fetchone()
            if not state or state['account_ref']!=account_reference(accounts[0]) or state['halted']!=1:
                raise PermissionError('Enrolled PAPER account and original kill switch required')
            isolated()
            return accounts[0]
        def ref(self): return account_reference(self.verify_account())
        def clean(self):
            with self._client.state_lock:
                if self._client.api_errors or not self.is_connected(): raise RuntimeError('API errors or disconnect')
        def snap(self):
            ref=self.ref(); s=self.get_snapshot(); self.clean()
            if not all(s.get(k) is True for k in ('connected','positions_verified','open_orders_verified')) or s.get('requested_mode')!='PAPER' or not 0<=(now_utc()-ts(s['timestamp_utc'])).total_seconds()<=30:
                raise RuntimeError('Unverified position/order snapshot')
            pos={}
            for p in s['positions']:
                if p['symbol']!='MNQ' or p['security_type']!='FUT' or p['currency']!='USD' or num(p['quantity']) not in (-1,1) or str(p['con_id']) in pos:
                    raise RuntimeError('Unexpected account position')
                pos[str(p['con_id'])]=str(int(num(p['quantity'])))
            orders=sorted(s['open_orders'],key=lambda o:(o['client_id'],o['order_id']))
            if any(o.get('account_ref')!=ref for o in orders): raise RuntimeError('Unexpected order account')
            return pos,orders
        def view(self):
            account=self.ref(); before=self.snap()
            ex=self.get_execution_history(); completed=self.get_completed_orders(); after=self.snap()
            self.clean()
            if before!=after or self.ref()!=account: raise RuntimeError('Broker state changed during read-only reconciliation')
            with self._client.state_lock:
                statuses=list(self._client.order_status_rows.values()); fees=dict(self._client.fees); conflicts=set(self._client.fee_conflicts)
            for o in ex+completed+after[1]:
                if type(o.get('order_id')) is int: self.used=max(self.used,o['order_id'])
            return {'account_ref':account,'positions':after[0],'open_orders':after[1],'executions':ex,
                    'completed':completed,'statuses':statuses,'fees':fees,'fee_conflicts':conflicts,
                    'observed_at_utc':stamp(now_utc())}
        def quote(self,p):
            self.ref(); self.clean()
            d=self.resolve_mnq(contract_month(p['contract'])); cid=contract_identity(d,p['contract'],p['expiration'])
            c=Contract(); c.conId=cid; c.symbol='MNQ'; c.secType='FUT'; c.exchange='CME'; c.currency='USD'
            q=fetch_book(self._client,c,self.is_connected); self.clean()
            return {'contract':p['contract'],'con_id':cid,'quote_type':q['quote_type'],'bid':q['bid'],'ask':q['ask'],
                    'observed_at':q['observed_at'],'exchange_timestamp_verified':False,'api_codes':q['api_codes']}
        def number(self,state):
            self.clean(); c=self._client
            with c.state_lock:
                if not c.id_ready.is_set() or type(c.next_order_id) is not int: raise RuntimeError('Order ID handshake unavailable')
                prior=max([0,self.used]+[x['intent']['order_id'] for x in state['intents'].values()])
                oid=max(prior+1,c.next_order_id,1)
                while oid in (1001,2001,3001,4001) or c.paper_quotes.owns(oid): oid+=1
                # Reserve the scoped market-data ID range; do not conflate order/error callbacks.
                if oid>=800000: raise RuntimeError('Order ID out of range')
                self.used=oid
            return oid
        def approval(self,j,entry=False,claimed=False):
            s=j.state(); a=s['authorization']
            if not a or a['account_ref']!=self.ref(): raise PermissionError('No matching PAPER authorization')
            if entry:
                if not s['entries_enabled'] or now_utc()>ts(a['expires']): raise PermissionError('New entries paused/expired')
                count=sum(x['intent']['leg']=='ENTRY' for x in s['intents'].values())
                if a['scope']=='ONE_TRADE' and count>a['entries_before_arm']+(1 if claimed else 0): raise PermissionError('One-trade scope exhausted')
            self.clean(); return s
        def funds(self):
            self.ref(); rows=self.get_account_summary(); self.clean()
            def usd(k):
                n=[num(x['value']) for x in rows if x['metric']==k and x['currency']=='USD']
                if len(n)!=1 or n[0]<=0: raise RuntimeError('USD funds unverifiable')
                return n[0]
            usd('NetLiquidation'); return min(usd('AvailableFunds'),usd('ExcessLiquidity'))
        def margin(self,j,q,action,price,equity,funds):
            s=self.approval(j,entry=True)
            if s['pending'] or s['active'] or self.snap()!=({},[]): raise RuntimeError('What-if requires flat account')
            a=self.verify_account(); c=self._client
            contract,order=make_whatif_order(a,q['con_id'],action,price); verify_whatif(contract,order,a)
            c.margin_order_id=self.number(s); c.margin_expected={'con_id':q['con_id'],'account':a,'action':action,'price':num(price)}
            c.margin_ready.clear(); c.margin_result=None; c.margin_error=None
            EClient.placeOrder(c,c.margin_order_id,contract,order) # whatIf=True only
            if not c.margin_ready.wait(20): raise TimeoutError('What-if unavailable')
            self.clean()
            if c.margin_error or c.margin_result is None: raise RuntimeError('What-if response unverified')
            margin_check(c.margin_result,equity,funds)
            return c.margin_result
        def send(self,j,i):
            s=self.approval(j,entry=i['leg']=='ENTRY',claimed=True)
            if self.sent or s['pending']!=i['ref'] or s['intents'][i['ref']]['intent']!=i or i['order_id']!=self.used:
                raise PermissionError('Only the durably claimed order may be submitted')
            if self.snap()!=(position_for(s),[]): raise RuntimeError('Position/orders changed before send')
            p=s['plans'][i['signal_id']]
            px,_=quote_price(p,i['quote'],i['action'],now_utc())
            if px!=num(i['limit_price']): raise RuntimeError('Quote/limit invalid')
            if i['leg']=='ENTRY':
                a=ledger(s)
                if not risk(p,i['quote'],num(a['closed_equity_usd']),num(a['peak_closed_equity_usd']),now_utc())['passed']:
                    raise RuntimeError('Entry risk changed')
            contract,order=build_limit_order(self.verify_account(),i['con_id'],i['action'],i['limit_price'])
            order.orderRef=i['ref']; order.transmit=True
            if order.whatIf or order.tif!='DAY' or order.orderType!='LMT' or order.totalQuantity!=1 or order.account!=self.verify_account():
                raise RuntimeError('Executable order template mismatch')
            # Final authorization and freshness immediately before sole send.
            self.approval(j,entry=i['leg']=='ENTRY',claimed=True)
            quote_price(p,i['quote'],i['action'],now_utc())
            self.sent=True
            EClient.placeOrder(self._client,i['order_id'],contract,order)
        def cancel(self,j,i):
            s=self.approval(j)
            if s['pending']!=i['ref'] or not s['intents'][i['ref']]['cancel_requested']: raise PermissionError('Cancel claim missing')
            positions,orders=self.snap()
            if positions!=position_for(s) or len(orders)!=1 or not order_match(i,orders[0]) or orders[0]['tif']!='DAY' or num(orders[0]['limit_price'])!=num(i['limit_price']):
                raise RuntimeError('Working order changed before cancellation')
            self._client.owned_cancel_id=i['order_id']
            EClient.cancelOrder(self._client,i['order_id'],OrderCancel())
    return Broker()

def enroll(j,shadow):
    _,src=shadow.state(); s=j.state()
    for sid,p in s['plans'].items():
        if sid not in src or src[sid]['plan']!=p: raise RuntimeError('Source plan changed')
    for sid,x in sorted(src.items(),key=lambda k:k[1]['plan']['entry']):
        p=x['plan']
        if sid not in s['plans'] and ts(p['entry'])-j.clock()>=timedelta(minutes=1):
            j.add('PLAN',p)

def arm(j,b,scope,attest):
    s=j.state(); v=b.view()
    if s['active'] or s['pending'] or v['positions'] or v['open_orders']: raise RuntimeError('Flat account without unresolved orders required')
    if s['authorization']:
        reconcile(s,v)
        baseline=s['baseline']; completed=s['baseline_orders']
    else:
        baseline={x['execution_id']:stable(x) for x in v['executions']}
        completed={completed_key(x):True for x in v['completed']}
        if any(str(x.get('order_ref','')).startswith('MNQD-') for x in v['executions']+v['completed']):
            raise RuntimeError('Unknown delayed strategy history')
    if scope=='CONTINUOUS' and not (s['closed'] and ledger(s)['fees_verified']): raise RuntimeError('First model-driven round trip and fees must be verified')
    if not attest(b.verify_account(),scope): raise PermissionError('Operator paper attestation missing')
    again=b.view()
    if again['positions'] or again['open_orders'] or again['account_ref']!=v['account_ref']: raise RuntimeError('Account changed during authorization')
    if {x['execution_id']:stable(x) for x in again['executions']}!={x['execution_id']:stable(x) for x in v['executions']} or {completed_key(x) for x in again['completed']}!={completed_key(x) for x in v['completed']}:
        raise RuntimeError('Activity changed during authorization')
    now=j.clock()
    j.add('ARM',{'account_ref':v['account_ref'],'authorized_at':stamp(now),'expires':stamp(now+timedelta(days=ARM_DAYS)),
                 'scope':scope,'operator_paper_attestation':True,'baseline':baseline,'baseline_orders':completed,
                 'entries_before_arm':sum(x['intent']['leg']=='ENTRY' for x in s['intents'].values())})

def archive_fees(j,v):
    s=j.state()
    known={x['fill']['execution_id']:x['fill'] for x in s['intents'].values() if x['fill']}
    visible={x['execution_id']:stable(x) for x in v['executions']}
    for eid in set(known)&set(visible)&set(v['fees']):
        if known[eid]!=visible[eid] or eid in v['fee_conflicts']: raise RuntimeError('Fee evidence conflict')
        try: amount=fee_value(v['fees'][eid])
        except (RuntimeError,ValueError,ArithmeticError): continue
        if eid in s['fees']:
            if s['fees'][eid]!=amount: raise RuntimeError('Archived fee changed')
        else: j.add('FEE',{'execution_id':eid,'amount':amount,'currency':'USD'})

def handle_pending(j,b,v,result,payload):
    s=j.state(); x=s['intents'][s['pending']]; i=x['intent']
    if result in ('FILL','CANCELLED'):
        j.add(result,payload)
        archive_fees(j,v)
        return result
    if result=='WORKING' and not x['cancel_requested']:
        expired=(j.clock()-ts(x['at'])).total_seconds()>=CANCEL_AFTER
        paused=i['leg']=='ENTRY' and not s['entries_enabled']
        if expired or paused:
            j.add('CANCEL_REQUEST',{'ref':i['ref'],'open_order':payload})
            b.cancel(j,i)
            # Try to retain terminal callback evidence on the same socket.
            deadline=time.monotonic()+10
            while time.monotonic()<deadline:
                time.sleep(1); v=b.view(); result,payload=reconcile(j.state(),v)
                if result in ('FILL','CANCELLED'):
                    j.add(result,payload); archive_fees(j,v); return result
                if result not in ('WORKING','SUBMISSION_UNKNOWN_NO_RETRY','WAIT_FILL_RECONCILIATION'): break
            return 'CANCEL_REQUESTED_WAIT_FOR_EVIDENCE'
    return result

def intent(j,b,p,q,action,leg,attempt,reason=None,margin=None,funds=None):
    s=j.state(); price,_=quote_price(p,q,action,j.clock()); ref=ref_for(p,leg,attempt,s['authorization']['account_ref'])
    i={'signal_id':p['signal_id'],'ref':ref,'account_ref':s['authorization']['account_ref'],'client_id':CLIENT_ID,
       'order_id':b.number(s),'con_id':q['con_id'],'action':action,'leg':leg,'attempt':attempt,'quantity':1,
       'limit_price':str(price),'tif':'DAY','quote':q,'margin_verified':leg=='ENTRY','margin':margin,
       'usd_funds':str(funds) if funds is not None else None,'exit_reason':reason}
    j.add('INTENT',i) # commit unknown submission before transport
    b.send(j,i)
    return leg+'_SUBMISSION_ATTEMPTED'

def step(j,b):
    s=j.state()
    if not s['authorization']: return 'DISARMED'
    v=b.view(); result,payload=reconcile(s,v)
    if s['pending']: return handle_pending(j,b,v,result,payload)
    try:
        archive_fees(j,v)
    except (RuntimeError,ValueError,ArithmeticError):
        if not s['active']: raise
        # Conflicted fee evidence may not prevent an owned risk-reducing exit.
        if s['entries_enabled']: j.add('PAUSE',{'reason':'FEE_EVIDENCE_CONFLICT'})
    s=j.state(); a=ledger(s); now=j.clock()
    if s['active']:
        x=s['intents'][s['active']]; old=x['intent']; p=s['plans'][old['signal_id']]
        # Exit is not contingent on fee availability, new research, or entry authorization expiry.
        due=now>=ts(p['exit']) or not s['entries_enabled']; reason='PAUSED' if not s['entries_enabled'] else 'SCHEDULED'
        q=b.quote(p); action='SELL' if old['action']=='BUY' else 'BUY'
        if q['con_id']!=old['con_id']: raise RuntimeError('Exit contract changed')
        px,_=quote_price(p,q,action,j.clock())
        if not due and a['fees_verified']:
            eq=num(a['closed_equity_usd']); peak=num(a['peak_closed_equity_usd'])
            mark=eq+(px-num(x['fill']['price']))*MULT*(1 if old['action']=='BUY' else -1)
            if mark<MIN_EQUITY or 1-mark/peak>=MAX_DD:
                due=True; reason='DELAYED_MARK_RISK'; j.add('PAUSE',{'reason':'DELAYED_MARK_RISK'})
        if not due: return 'HOLDING_OWNED_PAPER_POSITION'
        attempts=[y for y in s['intents'].values() if y['intent']['signal_id']==p['signal_id'] and y['intent']['leg']=='EXIT']
        if len(attempts)>=MAX_EXIT_ATTEMPTS: return 'EXIT_ATTEMPTS_EXHAUSTED_MANUAL_REVIEW'
        v=b.view(); state=j.state()
        if reconcile(state,v)[0]!='CONSISTENT': raise RuntimeError('Exit state changed')
        q=b.quote(p)
        if q['con_id']!=old['con_id']: raise RuntimeError('Exit contract changed')
        return intent(j,b,p,q,action,'EXIT',len(attempts)+1,reason)
    # No new risk while closed fees are unverified.
    if not allowed_entry(s,now): return 'ENTRIES_DISABLED_OR_SCOPE_EXHAUSTED'
    if not a['fees_verified']: return 'CLOSED_FEES_PENDING'
    used={y['intent']['signal_id'] for y in s['intents'].values()}|set(s['skipped'])
    for p in sorted(s['plans'].values(),key=lambda p:p['entry']):
        sid=p['signal_id']
        if sid in used: continue
        if now>ts(p['entry'])+ENTRY_WINDOW or p['direction']=='FLAT':
            j.add('SKIP',{'signal_id':sid,'reason':'FLAT' if p['direction']=='FLAT' else 'ENTRY_WINDOW_ENDED'})
            continue
        if not window(p,now): continue
        q=b.quote(p); eq=num(a['closed_equity_usd']); peak=num(a['peak_closed_equity_usd'])
        check=risk(p,q,eq,peak,j.clock())
        if not check['passed']: return 'ENTRY_BLOCKED:'+','.join(check['blockers'])
        action='BUY' if p['direction']=='LONG' else 'SELL'
        funds=b.funds(); margin=b.margin(j,q,action,check['limit_price'],eq,funds)
        v=b.view()
        if reconcile(j.state(),v)[0]!='CONSISTENT': raise RuntimeError('Entry state changed after preview')
        fresh=b.quote(p)
        check2=risk(p,fresh,eq,peak,j.clock())
        if not check2['passed'] or fresh['con_id']!=q['con_id'] or check2['limit_price']!=check['limit_price']:
            return 'ENTRY_RISK_OR_LIMIT_CHANGED_RECHECK'
        return intent(j,b,p,fresh,action,'ENTRY',1,margin=margin,funds=funds)
    return 'NO_ELIGIBLE_ENTRY'

def run_cycle(j,shadow=None,directory=RUN,factory=make_broker):
    with supervisor_lock(directory):
        start=j.clock(); error=None; location=None
        try:
            # Existing position/pending order management must precede research refresh.
            s=j.state()
            owned=bool(s['pending'] or s['active'])
            if shadow is not None and not owned: enroll(j,shadow)
            if s['authorization']:
                b=factory()
                try: b.connect(); outcome=step(j,b)
                finally: b.disconnect()
            else: outcome='DISARMED'
            if shadow is not None and owned: enroll(j,shadow)
        except Exception as exc:
            outcome='BLOCKED_INSPECT_PAPER_ACCOUNT'; error=type(exc).__name__
            frame=traceback.extract_tb(exc.__traceback__)[-1]
            location=f'{Path(frame.filename).name}:{frame.lineno}:{frame.name}'
        h={'mode':MODE,'started_at_utc':stamp(start),'completed_at_utc':stamp(j.clock()),
           'outcome':outcome,'error_type':error,'error_location':location,**FLAGS}
        heartbeat(Path(directory),h); return h

def probe(j,b):
    v=b.view(); s=j.state(); a=ledger(s); checks=[]
    if s['authorization']: rec=reconcile(s,v)[0]
    else: rec='UNARMED_FLAT' if not v['positions'] and not v['open_orders'] else 'UNARMED_NOT_FLAT'
    for p in sorted(s['plans'].values(),key=lambda x:x['entry']):
        if ts(p['entry'])+timedelta(hours=1)<j.clock(): continue
        q=b.quote(p)
        checks.append({'prediction_id':p['prediction_id'],'quote':q,
                       'risk':risk(p,q,num(a['closed_equity_usd']) if a['fees_verified'] else None,
                                   num(a['peak_closed_equity_usd']) if a['fees_verified'] else None,j.clock())})
    return {'mode':MODE,'read_only_probe':True,'reconciliation':rec,'positions':len(v['positions']),
            'open_orders':len(v['open_orders']),'whitelist_verified':True,'usd_funds_verified':b.funds()>0,'checks':checks,
            'authorization_exists':s['authorization'] is not None,'what_if_performed':False,'orders_sent':0,**FLAGS}

def report(j):
    s=j.state(); a=s['authorization']; summary=ledger(s)
    return {'mode':MODE,'entries_enabled':s['entries_enabled'],'entry_scope_available':allowed_entry(s,j.clock()),
            'new_entry_eligible_for_further_checks':allowed_entry(s,j.clock()) and not s['active'] and not s['pending'] and summary['fees_verified'],
            'authorization_scope':a['scope'] if a else None,'authorization_expires_utc':a['expires'] if a else None,
            'enrolled_predictions':len(s['plans']),'skipped_signals':len(s['skipped']),
            'plans':[{'prediction_id':p['prediction_id'],'contract':p['contract'],'direction':p['direction'],
                      'entry_time_utc':p['entry'],'exit_time_utc':p['exit'],'forecast_pct':str(num(p['forecast'])*100),
                      'skip_reason':s['skipped'].get(p['signal_id']),
                      'order_attempts':[{'leg':x['intent']['leg'],'state':x['state'],'attempt':x['intent']['attempt']}
                          for x in s['intents'].values() if x['intent']['signal_id']==p['signal_id']]}
                     for p in sorted(s['plans'].values(),key=lambda p:p['entry'])],
            'claimed_order_attempts':len(s['intents']),'pending_order':s['pending'] is not None,
            'owned_position':s['active'] is not None,'accounting':summary,
            'actual_broker_fills':any(x['fill'] for x in s['intents'].values()),
            'limitations':'Delayed callback timestamps are not exchange timestamps. No live execution support. '
            'Pending/unknown outcomes and external activity block new entries. Exit may require operator intervention. '
            'Missing fees block new entries but never a risk-reducing exit.',**FLAGS}

def attest(account,scope):
    print('Verify the TWS red simulated PAPER banner, exact account, no unexplained historical activity.')
    print('This separately authorized delayed-data experiment can send actual simulated orders. Keep the first run supervised.')
    phrase='AUTHORIZE ONE MODEL PAPER TRADE' if scope=='ONE_TRADE' else 'AUTHORIZE CONTINUOUS MODEL PAPER'
    return getpass('Exact PAPER account ID (hidden): ')==account and input('Type '+phrase+': ')==phrase

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('command',choices=['init','sdk-check','probe','status','arm-one','arm-continuous','pause','once','watch'])
    cmd=a.parse_args().command; j=Journal(); shadow=ShadowJournal()
    if cmd=='sdk-check':
        from broker.paper_preflight import build_limit_order
        from broker.margin_preview import make_whatif_order,verify_whatif
        b=make_broker()
        contract,order=build_limit_order('DU_TEST',1,'BUY','25000.25')
        if contract.symbol!='MNQ' or order.orderType!='LMT' or order.tif!='DAY' or order.transmit or order.whatIf or order.totalQuantity!=1:
            raise RuntimeError('Unexpected DAY order template')
        mc,mo=make_whatif_order('DU_TEST',1,'BUY','25000.25')
        verify_whatif(mc,mo,'DU_TEST')
        if not isinstance(b._client.fees,dict) or b._client.margin_ready is None: raise RuntimeError('Callback initialization failed')
        try: b._client.placeOrder(1,contract,order)
        except PermissionError: pass
        else: raise RuntimeError('Direct SDK order guard absent')
        print('SDK OBJECT CHECK: PASS; no connection/order'); return
    if cmd=='init':
        shadow.state()
        with supervisor_lock(RUN): j.init(); enroll(j,shadow)
        print('DELAYED PAPER JOURNAL INITIALIZED; entries disabled; no order.'); return
    if cmd=='status':
        print(json.dumps(report(j),indent=2,allow_nan=False)); return
    if cmd=='pause':
        j.add('PAUSE',{'reason':'Operator paused new entries; owned position managed by running loop'})
        print('NEW ENTRIES PAUSED. Keep watch running to reconcile and close owned positions; inspect TWS.'); return
    if cmd in ('probe','arm-one','arm-continuous'):
        with supervisor_lock(RUN):
            enroll(j,shadow); b=make_broker()
            try:
                b.connect()
                if cmd=='probe': print(json.dumps(probe(j,b),indent=2,allow_nan=False))
                else:
                    arm(j,b,'ONE_TRADE' if cmd=='arm-one' else 'CONTINUOUS',attest)
                    print('PAPER AUTHORIZATION RECORDED; no order sent by arm.')
            finally: b.disconnect()
        return
    while True:
        out=run_cycle(j,shadow)
        print(json.dumps(out,allow_nan=False),flush=True)
        if cmd=='once': return
        time.sleep(5 if j.state()['pending'] else 60)

if __name__=='__main__': main()
