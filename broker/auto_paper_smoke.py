"""One-time, supervised IBKR PAPER engineering round trip. No model signals.
The production transport release flag and strategy safety state are never changed.
The operator must attest the PAPER session; the API alone cannot prove it.
"""
import argparse
import hashlib
import json
import time
import uuid
from contextlib import closing
from decimal import Decimal
from getpass import getpass
from pathlib import Path
from threading import Event

from broker.broker_ledger import ROOT, connect, canonical_json, digest, utc_now
from broker.auto_paper_gate import readonly
from broker.auto_paper_recovery import history, stable_execution, validate_fill, snapshot_positions, fee_payload
from broker.auto_paper_transport import ensure_no_other_execution, build_ioc, margin_check
from broker.auto_trader import num, now_utc, ts
from broker.auto_supervisor import supervisor_lock
from broker.paper_quote import ScopedQuoteClient, fetch_book, obtain_quote, QuoteUnavailable

DB = ROOT / 'data/broker/paper_smoke_once.db'
RETRY_DB = ROOT / 'data/broker/paper_smoke_day_once.db'
LOCK = ROOT / 'data/broker/paper_smoke_lock'
ARCHIVE_PATH = ROOT / 'data/broker/paper_smoke_audit_20261216.html'
ARCHIVE_EVIDENCE = {'report_sha256': '1b1ce83378b451a6d7d46148c6b341adc37cee4c6a6ff51a01018b946b485c52', 'source': 'OPERATOR_EXPORTED_TWS_AUDIT_TRAIL', 'account_ref': '28bee6b42d672e31422161c9c79c7c428314d2df79ec483ea9a93e93150e5dc4', 'last_displayed_report_time': '20261217-05:16:19', 'terminal': {'order_id': 4, 'permanent_id': 763513053, 'client_id': 68, 'order_ref': 'MNQSM-c6f16cd2acf34fc9a7ea', 'account_ref': '28bee6b42d672e31422161c9c79c7c428314d2df79ec483ea9a93e93150e5dc4', 'con_id': 840227399, 'action': 'BUY', 'quantity': '1', 'limit_price': '26343.5', 'status': 'Cancelled', 'tif': 'IOC', 'cumulative_quantity': '0', 'remaining_quantity': '0', 'average_price': '0', 'report_time': '20261216-09:46:47'}, 'fills': [{'execution_id': '000130e8.6b21c878.01.01', 'order_ref': 'MNQSB-11e0fbf8d86c4b24b0a0', 'account_ref': '28bee6b42d672e31422161c9c79c7c428314d2df79ec483ea9a93e93150e5dc4', 'con_id': 840227399, 'client_id': 55, 'order_id': 1, 'permanent_id': 511564383, 'side': 'BOT', 'quantity': '1', 'cumulative_quantity': '1', 'price': '26264.5'}, {'execution_id': '000130e8.6b21c88c.01.01', 'order_ref': 'MNQSB-4b1fff2ce1674503ab93', 'account_ref': '28bee6b42d672e31422161c9c79c7c428314d2df79ec483ea9a93e93150e5dc4', 'con_id': 840227399, 'client_id': 55, 'order_id': 2, 'permanent_id': 511564388, 'side': 'SLD', 'quantity': '1', 'cumulative_quantity': '1', 'price': '26284.75'}]}
CLIENT_ID = 68
SYMBOL = 'MNQH27.CME'
CON_ID = 840227399
MONTH = '202703'
HOLD_SECONDS = 300
MAX_NOTIONAL = Decimal('60000')
MAX_INITIAL_MARGIN = Decimal('10000')
LIMIT_BUFFER = Decimal('1.00')


class Journal:
    def __init__(self, path=DB):
        self.path = Path(path)
        if self.path.resolve().is_relative_to((ROOT/'data').resolve()) and self.path.resolve() not in (DB.resolve(), RETRY_DB.resolve()):
            raise ValueError('Protected database')

    def rows(self):
        if not self.path.exists(): return {}
        with closing(readonly(self.path)) as c:
            rows = c.execute('SELECT * FROM smoke_events ORDER BY rowid').fetchall()
        result = {}
        for row in rows:
            data=json.loads(row['payload'])
            if digest({'kind':row['kind'],'payload':data,'at':row['at']})!=row['checksum']:
                raise RuntimeError('Smoke journal checksum mismatch')
            result[row['kind']]=data
        return result

    def add(self, kind, payload):
        with connect(self.path) as c:
            c.executescript('''CREATE TABLE IF NOT EXISTS smoke_events(kind TEXT PRIMARY KEY, payload TEXT NOT NULL, at TEXT NOT NULL, checksum TEXT NOT NULL);
            CREATE TRIGGER IF NOT EXISTS smoke_no_update BEFORE UPDATE ON smoke_events BEGIN SELECT RAISE(ABORT,'append only'); END;
            CREATE TRIGGER IF NOT EXISTS smoke_no_delete BEFORE DELETE ON smoke_events BEGIN SELECT RAISE(ABORT,'append only'); END;''')
            c.execute('BEGIN IMMEDIATE')
            at=utc_now()
            c.execute('INSERT INTO smoke_events VALUES(?,?,?,?)',(kind,canonical_json(payload),at,digest({'kind':kind,'payload':payload,'at':at})))


def match_fill(intent, executions):
    ref=intent['ref']; unique={}
    for e in executions:
        if e.get('order_ref')!=ref:
            if e.get('client_id')==intent['client_id'] and e.get('order_id')==intent['order_id']:
                raise RuntimeError('Order identity collision')
            continue
        validate_fill(ref,intent,e)
        e=stable_execution(e); eid=e['execution_id']
        if eid in unique and unique[eid]!=e: raise RuntimeError('Conflicting execution evidence')
        unique[eid]=e
    if len(unique)>1: raise RuntimeError('Unexpected multiple executions')
    return next(iter(unique.values()),None)


def quote_limit(q, action, now=None):
    now=now or now_utc()
    if q['contract']!=SYMBOL or q['con_id']!=CON_ID or q['quote_type'] not in ('LIVE','DELAYED'):
        raise RuntimeError('Quote identity/type mismatch')
    if not 0<=(now-ts(q['observed_at'])).total_seconds()<=15:
        raise RuntimeError('Quote callback stale')
    bid,ask=num(q['bid']),num(q['ask'])
    if not 0<bid<=ask or ask-bid>5 or bid%Decimal('.25') or ask%Decimal('.25'):
        raise RuntimeError('Invalid bid/ask')
    if action=='BUY':
        price=ask+LIMIT_BUFFER
        if price*2>MAX_NOTIONAL: raise RuntimeError('Engineering notional cap exceeded')
    elif action=='SELL': price=bid-LIMIT_BUFFER
    else: raise ValueError('Invalid action')
    if price<=0: raise RuntimeError('Invalid limit')
    return price


def account_summary(entry, exit_, fees):
    gross=(num(exit_['price'])-num(entry['price']))*2
    ids={entry['execution_id'],exit_['execution_id']}
    if len(ids)!=2: raise RuntimeError('Duplicate execution ID')
    verified=ids.issubset(fees)
    total=sum((num(fee_payload(fees[i])['amount']) for i in ids),Decimal(0)) if verified else None
    return {'gross_pnl_usd':str(gross),'commission_usd':str(total) if verified else None,
            'net_pnl_usd':str(gross-total) if verified else None,'fees_verified':verified,
            'official_strategy_performance':False}


def allocate_order_id(handshake_received, next_valid_id, used_id):
    """Use the fresh connection's nextValidId, then increment locally."""
    if not handshake_received or type(next_valid_id) is not int or next_valid_id < 0:
        raise RuntimeError('Valid handshake order ID unavailable; no order submitted')
    if type(used_id) is not int or used_id < 0:
        raise RuntimeError('Invalid local order ID high-water mark')
    candidate=max(used_id+1,next_valid_id,1)
    if candidate >= 2147483647:
        raise RuntimeError('Order ID out of range')
    return candidate


def owned_cancel_notice(req_id, code, active_order_id):
    return code == 202 and type(active_order_id) is int and req_id == active_order_id


def cancelled_evidence(intent, completed):
    matches=[]
    for row in completed:
        same_id=(row.get('client_id'),row.get('order_id'))==(intent['client_id'],intent['order_id'])
        if row.get('order_ref')!=intent['ref'] and not same_id: continue
        if (not same_id or row.get('order_ref')!=intent['ref'] or row.get('account_ref')!=intent['account_ref']
                or row.get('con_id')!=intent['con_id'] or row.get('action')!=intent['action']
                or num(row.get('quantity'))!=Decimal(1) or type(row.get('permanent_id')) is not int
                or row['permanent_id']<=0):
            raise RuntimeError('Completed order identity mismatch')
        matches.append({k:v for k,v in row.items() if k!='received_at_utc'})
    if not matches: return None
    if any(r!=matches[0] for r in matches): raise RuntimeError('Conflicting completed order evidence')
    row=matches[0]
    return row if row.get('status') in ('Cancelled','ApiCancelled') else None


def make_broker():
    from ibapi.client import EClient
    from broker.margin_preview import MarginClient, make_whatif_order, verify_whatif
    from broker.portfolio_accounting import FeeClient
    from broker.paper_preflight import PreflightBroker
    from broker.risk_engine import account_reference

    class Client(ScopedQuoteClient, MarginClient, FeeClient):
        def __init__(self):
            super().__init__(); self.id_ready=Event(); self.active_order_id=None; self.order_notices=[]
        def nextValidId(self,orderId):
            super().nextValidId(orderId); self.id_ready.set()
        def error(self,reqId,errorTime,errorCode,errorString,advancedOrderRejectJson=""):
            if self.route_paper_quote_error(reqId,errorCode):
                print("IBKR quote message:",reqId,errorCode,flush=True)
                return
            if owned_cancel_notice(reqId,errorCode,self.active_order_id):
                msg=str(errorString)
                for account in self.accounts: msg=msg.replace(account,'[REDACTED]')
                with self.state_lock: self.order_notices.append({'order_id':reqId,'code':errorCode,'message':msg})
                print('IBKR order cancellation notice:',reqId,msg,flush=True)
                return
            super().error(reqId,errorTime,errorCode,errorString,advancedOrderRejectJson)
            if errorCode==321:
                msg=str(errorString)
                for account in self.accounts:
                    msg=msg.replace(account,'[REDACTED]')
                print('IBKR 321 detail:',msg,flush=True)
        def position(self,account,contract,position,avgCost):
            if account not in self.accounts:
                with self.state_lock: self.api_errors.append({'code':'UNEXPECTED_POSITION_ACCOUNT'})
                return
            super().position(account,contract,position,avgCost)
        def openOrder(self,orderId,contract,order,state):
            if order.account not in self.accounts:
                with self.state_lock: self.api_errors.append({'code':'UNEXPECTED_ORDER_ACCOUNT'})
                return
            if orderId==self.margin_order_id and num(order.lmtPrice)!=self.margin_expected['price']:
                self.margin_error='What-If price mismatch'; self.margin_ready.set(); return
            super().openOrder(orderId,contract,order,state)

    class Broker(PreflightBroker):
        def __init__(self):
            super().__init__(); self.client_id=CLIENT_ID; self._client=Client(); self.used_id=0; self.sent=False
            self.attested_ref=None; self.day_order=False
        def verify_account(self):
            if (self.host,self.port,self.client_id)!=('127.0.0.1',7497,CLIENT_ID) or not self.is_connected():
                raise RuntimeError('Unexpected local PAPER endpoint')
            account=super().verify_account() # enrolled DU account, original strategy halt must remain active
            if not account.startswith('DU'): raise RuntimeError('Unexpected account prefix')
            return account
        def ref(self): return account_reference(self.verify_account())
        def approve(self):
            from broker.auto_paper_transport import TRANSPORT_RELEASED
            if TRANSPORT_RELEASED: raise RuntimeError('Strategy release must remain locked')
            if self.attested_ref!=self.ref(): raise PermissionError('Missing current PAPER operator attestation')
            ensure_no_other_execution()
            if history(): raise RuntimeError('Strategy transport journal not empty')
            self.clean()
        def clean(self):
            with self._client.state_lock:
                errors=[e for e in self._client.api_errors if not (e.get('request_id')==4001 and e.get('code')==10167)]
            if errors or not self.is_connected(): raise RuntimeError('Unexpected broker errors or disconnect; inspect TWS')
        def snapshot(self):
            self.verify_account(); s=self.get_snapshot(); p=snapshot_positions(s); self.clean()
            return p,s['open_orders']
        def executions(self):
            rows=self.get_execution_history(); self.clean()
            for e in rows:
                if type(e.get('order_id')) is int: self.used_id=max(self.used_id,e['order_id'])
            return rows
        def completed(self):
            rows=self.get_completed_orders(); self.clean()
            for row in rows:
                if row.get('client_id')==CLIENT_ID and type(row.get('order_id')) is int:
                    self.used_id=max(self.used_id,row['order_id'])
            return rows
        def quote(self):
            # Request IDs and callback book are isolated from legacy strategy quote paths.
            self.verify_account(); self.clean()
            from ibapi.contract import Contract
            details=self.resolve_mnq(MONTH)
            if details['ConId']!=CON_ID or details['LocalSymbol'] not in ('MNQH7','MNQH27'):
                raise RuntimeError('Unexpected fixed test contract')
            contract=Contract(); contract.conId=CON_ID; contract.symbol='MNQ'; contract.secType='FUT'; contract.exchange='CME'; contract.currency='USD'
            d=fetch_book(self._client,contract,self.is_connected)
            self.clean()
            print('QUOTE READY:',json.dumps(d,sort_keys=True),flush=True)
            return {'contract':SYMBOL,'con_id':CON_ID,'quote_type':d['quote_type'],'bid':d['bid'],'ask':d['ask'],
                    'observed_at':d['observed_at'],'source':'IBKR_SCOPED_PAPER_QUOTE','exchange_timestamp_verified':False}
        def next_id(self):
            c=self._client
            self.clean()
            with c.state_lock:
                self.used_id=allocate_order_id(c.id_ready.is_set(),c.next_order_id,self.used_id)
                while c.paper_quotes.owns(self.used_id):
                    self.used_id=allocate_order_id(True,c.next_order_id,self.used_id)
            return self.used_id
        def funds(self):
            self.verify_account(); rows=self.get_account_summary(); self.clean()
            def get(metric):
                vs=[num(r['value']) for r in rows if r['metric']==metric and r['currency']=='USD']
                if len(vs)!=1 or vs[0]<=0: raise RuntimeError('USD account funds unverified')
                return vs[0]
            get('NetLiquidation'); return min(get('AvailableFunds'),get('ExcessLiquidity'))
        def preview(self,price):
            self.approve(); account=self.verify_account(); c=self._client
            funds=self.funds()
            contract,order=make_whatif_order(account,CON_ID,'BUY',price); verify_whatif(contract,order,account)
            c.margin_order_id=self.next_id(); c.margin_expected={'con_id':CON_ID,'account':account,'action':'BUY','price':price}
            c.margin_ready.clear(); c.margin_result=None; c.margin_error=None
            EClient.placeOrder(c,c.margin_order_id,contract,order)
            if not c.margin_ready.wait(20): raise TimeoutError('What-If unavailable')
            self.clean()
            if c.margin_error or c.margin_result is None: raise RuntimeError('What-If not verified')
            margin_check(c.margin_result,MAX_INITIAL_MARGIN,funds)
            return c.margin_result
        def send(self,intent,journal):
            self.approve()
            if self.sent: raise RuntimeError('One executable order per connection')
            if intent['account_ref']!=self.ref() or intent['client_id']!=CLIENT_ID or intent['con_id']!=CON_ID or intent['order_id']!=self.used_id or intent['quantity']!=1:
                raise RuntimeError('Order identity mismatch')
            records=journal.rows(); kind=intent['leg']+'_INTENT'
            if records.get(kind)!=intent or records['AUTHORIZED']['account_ref']!=self.ref(): raise RuntimeError('Durable one-time intent unavailable')
            if intent['leg']=='ENTRY':
                if intent['action']!='BUY' or 'ENTRY_FILL' in records or 'EXIT_INTENT' in records or 'MARGIN_PREVIEW' not in records or num(intent['limit_price'])*2>MAX_NOTIONAL: raise RuntimeError('Invalid entry')
                expected={}
            elif intent['leg']=='EXIT':
                if intent['action']!='SELL' or 'ENTRY_FILL' not in records or 'EXIT_FILL' in records: raise RuntimeError('Invalid exit')
                validate_fill(records['ENTRY_INTENT']['ref'],records['ENTRY_INTENT'],records['ENTRY_FILL'])
                expected={CON_ID:Decimal(1)}
            else: raise RuntimeError('Invalid leg')
            if self.snapshot()!=(expected,[]): raise RuntimeError('Account position/orders changed before submit')
            if not 0<=(now_utc()-ts(intent['quote_observed_at'])).total_seconds()<=15: raise RuntimeError('Quote expired before submit; no retry')
            if self.day_order:
                if journal.path.resolve()!=RETRY_DB.resolve(): raise RuntimeError('Wrong DAY test journal')
                from broker.paper_preflight import build_limit_order
                if intent.get('tif')!='DAY': raise RuntimeError('Missing DAY intent')
                contract,order=build_limit_order(self.verify_account(),CON_ID,intent['action'],intent['limit_price'])
            else:
                contract,order=build_ioc(self.verify_account(),CON_ID,intent['action'],intent['limit_price'])
            order.orderRef=intent['ref']; order.transmit=True
            if order.whatIf or order.tif!=('DAY' if self.day_order else 'IOC') or order.totalQuantity!=1 or order.orderType!='LMT': raise RuntimeError('Order template mismatch')
            self.sent=True
            self._client.active_order_id=intent['order_id']
            EClient.placeOrder(self._client,intent['order_id'],contract,order)
        def cancel_owned(self,intent,journal):
            from ibapi.order_cancel import OrderCancel
            self.approve()
            if not self.day_order or self._client.active_order_id!=intent['order_id'] or journal.rows().get(intent['leg']+'_INTENT')!=intent:
                raise RuntimeError('Cancellation not bound to current DAY order')
            p,orders=self.snapshot()
            if p not in ({},{CON_ID:Decimal(1)}): raise RuntimeError('Unexpected position before cancel')
            if not orders: return False
            if len(orders)!=1: raise RuntimeError('Unexpected open orders before cancel')
            row=orders[0]
            if (row.get('order_id')!=intent['order_id'] or row.get('client_id')!=CLIENT_ID
                    or row.get('con_id')!=CON_ID or row.get('action')!=intent['action'] or num(row.get('quantity'))!=1):
                raise RuntimeError('Cannot identify owned open order')
            journal.add(intent['leg']+'_CANCEL_INTENT',{'order_id':intent['order_id'],'ref':intent['ref'],'at':utc_now()})
            EClient.cancelOrder(self._client,intent['order_id'],OrderCancel())
            return True
        def fees(self,ids):
            with self._client.state_lock:
                if set(ids)&self._client.fee_conflicts: raise RuntimeError('Conflicting fee reports')
                return {i:fee_payload(self._client.fees[i]) for i in ids if i in self._client.fees}
    return Broker()


def make_day_broker():
    # Fail before placing a DAY order if this SDK cannot cancel it.
    from ibapi.order_cancel import OrderCancel
    from ibapi.client import EClient
    import inspect
    inspect.signature(EClient.cancelOrder).bind(None,1,OrderCancel())
    b=make_broker(); b.day_order=True
    return b


def connected(factory):
    from contextlib import contextmanager
    @contextmanager
    def manager():
        b=factory()
        try:
            b.connect(); yield b
        finally: b.disconnect()
    return manager()


def allowed_history(executions, baseline, own):
    known={}
    for r in baseline+own:
        eid=r['execution_id']; evidence=stable_execution(r)
        if eid in known and known[eid]!=evidence: raise RuntimeError('Conflicting known execution identity')
        known[eid]=evidence
    for e in executions:
        if e['execution_id'] not in known or stable_execution(e)!=known[e['execution_id']]:
            raise RuntimeError('Unexpected or changed execution during test')


def leg(b,j,leg_name,baseline,entry=None,clock=time.monotonic,sleep=time.sleep):
    b.approve()
    expected={} if entry is None else {CON_ID:Decimal(1)}
    action='BUY' if entry is None else 'SELL'
    if b.snapshot()!=(expected,[]): raise RuntimeError('Unexpected starting position/orders')
    allowed_history(b.executions(),baseline,[] if entry is None else [entry])
    q=obtain_quote(b.quote,action,attempts=3 if entry is not None else 2,sleep=sleep); price=quote_limit(q,action)
    margin=None
    if entry is None:
        margin=b.preview(price)
        q=obtain_quote(b.quote,action,attempts=2,sleep=sleep); new=quote_limit(q,action)
        # Never increase the executable limit above the checked preview.
        price=min(price,new)
    intent={'ref':'MNQSM-'+uuid.uuid4().hex[:20], 'leg':leg_name,'account_ref':b.ref(),
            'client_id':CLIENT_ID,'order_id':b.next_id(),'con_id':CON_ID,'quantity':1,
            'action':action,'limit_price':str(price),'quote_type':q['quote_type'],'quote_observed_at':q['observed_at']}
    day=getattr(b,'day_order',False)
    if day: intent['tif']='DAY'
    if not 0<=(now_utc()-ts(q['observed_at'])).total_seconds()<=15:
        raise RuntimeError('Quote expired before intent; no executable order sent')
    if entry is None: j.add('MARGIN_PREVIEW',margin)
    j.add(leg_name+'_INTENT',intent) # irrevocable claim before send
    b.send(intent,j)
    print(leg_name+' ORDER SENT; waiting for broker execution evidence',flush=True)
    deadline=clock()+75
    endpos={CON_ID:Decimal(1)} if entry is None else {}
    cancellation_attempted=False
    while clock()<deadline or (day and not cancellation_attempted):
        if day and clock()>=deadline:
            cancellation_attempted=True
            b.cancel_owned(intent,j)
            deadline=clock()+30
        rows=b.executions(); fill=match_fill(intent,rows)
        allowed_history(rows,baseline,([] if entry is None else [entry])+([fill] if fill else []))
        p,orders=b.snapshot()
        if fill and p==endpos and orders==[]:
            j.add(leg_name+'_FILL',fill)
            print(leg_name+' FILL VERIFIED at '+fill['price'],flush=True)
            return fill
        if day and not fill and p==expected and not orders:
            terminal=cancelled_evidence(intent,b.completed())
            if terminal:
                # Recheck after terminal callback; a cancellation is not proof of zero fills by itself.
                after=b.executions(); allowed_history(after,baseline,[] if entry is None else [entry])
                if match_fill(intent,after) or b.snapshot()!=(expected,[]):
                    raise RuntimeError('Late execution or changed position; inspect TWS')
                j.add(leg_name+'_CANCELLED',terminal)
                raise RuntimeError(leg_name+' cancelled without visible fill; no resubmission. Inspect TWS.')
        if p not in (expected,endpos): raise RuntimeError('Unexpected broker position')
        if any(o.get('order_id')!=intent['order_id'] or o.get('client_id')!=CLIENT_ID for o in orders): raise RuntimeError('Unexpected open order')
        sleep(2)
    raise RuntimeError(leg_name+' outcome not confirmed; no retry. Inspect TWS positions/orders.')


def resume_record_kind(records):
    """Allow at most two explicit recoveries, never after any order intent."""
    if set(records)=={'AUTHORIZED'}:
        return 'REAUTHORIZED'
    if set(records)=={'AUTHORIZED','REAUTHORIZED'}:
        old=records['AUTHORIZED']; prior=records['REAUTHORIZED']
        if (prior.get('paper_operator_attestation') is not True
                or prior.get('account_ref')!=old.get('account_ref')
                or prior.get('prior_authorization_hash')!=digest(old)):
            raise RuntimeError('Prior reauthorization evidence mismatch')
        return 'REAUTHORIZED_2'
    raise RuntimeError('Resume blocked: unexpected events or recovery limit reached')


def verify_resume(j,b):
    # Only pre-intent interruptions can be recovered. Keep original evidence.
    records=j.rows()
    resume_record_kind(records)
    old=records['AUTHORIZED']
    if old.get('paper_operator_attestation') is not True or old.get('account_ref')!=b.ref():
        raise RuntimeError('Prior authorization account/evidence mismatch')
    baseline=old['baseline']
    if not isinstance(baseline,list): raise RuntimeError('Invalid archived baseline')
    current=b.executions()
    allowed_history(current,baseline,[])
    if {e['execution_id'] for e in current}!={e['execution_id'] for e in baseline}:
        raise RuntimeError('Original execution baseline not fully visible; no resume')
    if any(e.get('client_id')==CLIENT_ID or str(e.get('order_ref') or '').startswith('MNQSM-') for e in current+b.completed()):
        raise RuntimeError('Existing smoke order/execution evidence; no resume')
    if b.snapshot()!=({},[]): raise RuntimeError('Resume requires flat account without orders')
    return old


def resume_check(j):
    ensure_no_other_execution()
    if history(): raise RuntimeError('Strategy transport journal not empty')
    with connected(make_broker) as b:
        old=verify_resume(j,b)
        print(json.dumps({'mode':'READ_ONLY_RESUME_CHECK','journal_events':list(j.rows()),
            'baseline_execution_count':len(old['baseline']), 'flat':True,'open_orders':0,
            'resume_eligible':True,'fresh_operator_attestation_required':True,'orders_sent':0},indent=2))
    print('RESUME CHECK: PASS; no execution authorization')


def archived_terminal(intent, baseline):
    """Verify exact operator export previously reviewed, never synthesize API fills."""
    if not ARCHIVE_PATH.is_file() or ARCHIVE_PATH.is_symlink():
        raise RuntimeError('Original audit report missing or invalid path')
    ev=ARCHIVE_EVIDENCE
    if hashlib.sha256(ARCHIVE_PATH.read_bytes()).hexdigest()!=ev['report_sha256']:
        raise RuntimeError('Original audit report checksum mismatch')
    terminal=ev['terminal']
    for key in ('order_id','client_id','account_ref','con_id','action'):
        if intent.get(key)!=terminal[key]: raise RuntimeError('Archived order identity mismatch')
    if intent.get('ref')!=terminal['order_ref'] or num(intent['quantity'])!=num(terminal['quantity']) or num(intent['limit_price'])!=num(terminal['limit_price']):
        raise RuntimeError('Archived order terms mismatch')
    if terminal['status']!='Cancelled' or any(num(terminal[k])!=0 for k in ('cumulative_quantity','remaining_quantity','average_price')):
        raise RuntimeError('Archived zero-fill cancellation unverified')
    expected={r['execution_id']:r for r in ev['fills']}
    if len(baseline)!=len(expected) or {r['execution_id'] for r in baseline}!=set(expected):
        raise RuntimeError('Archived baseline execution identities mismatch')
    for row in baseline:
        report=expected[row['execution_id']]
        if row.get('source')!='IBKR_API': raise RuntimeError('Original baseline source mismatch')
        for k,v in report.items():
            if k in ('quantity','cumulative_quantity','price'):
                if num(row[k])!=num(v): raise RuntimeError('Archived baseline values mismatch')
            elif row.get(k)!=v: raise RuntimeError('Archived baseline identity mismatch: '+k)
    return terminal


def verify_cancelled_attempt(prior,b):
    records=prior.rows()
    if set(records)!={'AUTHORIZED','REAUTHORIZED','REAUTHORIZED_2','MARGIN_PREVIEW','ENTRY_INTENT'}:
        raise RuntimeError('Original journal not in expected cancelled-entry state')
    old=records['AUTHORIZED']; intent=records['ENTRY_INTENT']
    if (old.get('paper_operator_attestation') is not True or old.get('account_ref')!=b.ref()
            or intent.get('account_ref')!=b.ref() or intent.get('leg')!='ENTRY' or intent.get('action')!='BUY'
            or intent.get('quantity')!=1 or intent.get('con_id')!=CON_ID or intent.get('client_id')!=CLIENT_ID):
        raise RuntimeError('Original journal identity mismatch')
    for kind in ('REAUTHORIZED','REAUTHORIZED_2'):
        record=records[kind]
        if record.get('prior_authorization_hash')!=digest(old) or record.get('account_ref')!=b.ref() or record.get('paper_operator_attestation') is not True:
            raise RuntimeError('Original authorization chain mismatch')
    baseline=old['baseline']; current=b.executions()
    allowed_history(current,baseline,[])
    if match_fill(intent,current): raise RuntimeError('Original fill detected; no new order')
    use_archive=ARCHIVE_PATH.exists()
    if use_archive:
        archived=archived_terminal(intent,baseline)
    elif {e['execution_id'] for e in current}!={e['execution_id'] for e in baseline}:
        raise RuntimeError('Original execution history missing or changed')
    completed=b.completed(); terminal=cancelled_evidence(intent,completed)
    if use_archive:
        # If the API still has a row, require it to agree with the reviewed export.
        if any(e.get('order_ref')==intent['ref'] or (e.get('client_id'),e.get('order_id'))==(intent['client_id'],intent['order_id']) for e in completed):
            if terminal is None or terminal['permanent_id']!=archived['permanent_id']:
                raise RuntimeError('Current completed order conflicts with archive')
        terminal=dict(archived, evidence_source=ARCHIVE_EVIDENCE['source'], report_sha256=ARCHIVE_EVIDENCE['report_sha256'])
    elif terminal is None or 'Partial Decimal Quantity' not in terminal.get('completed_status',''):
        raise RuntimeError('Original specific cancellation not verified')
    if any((e.get('client_id')==CLIENT_ID or str(e.get('order_ref') or '').startswith('MNQSM-'))
           and e.get('order_ref')!=intent['ref'] for e in completed):
        raise RuntimeError('Unexpected smoke order evidence')
    if b.snapshot()!=({},[]): raise RuntimeError('Retry requires flat account without orders')
    after=b.executions(); allowed_history(after,baseline,[])
    if ({e['execution_id'] for e in after}!={e['execution_id'] for e in current} or match_fill(intent,after) or b.snapshot()!=({},[])):
        raise RuntimeError('Broker state changed during terminal verification')
    evidence={'original_journal_hash':digest(records),'terminal':terminal,'baseline':baseline}
    if use_archive:
        evidence.update(report_sha256=ARCHIVE_EVIDENCE['report_sha256'],historical_source=ARCHIVE_EVIDENCE['source'],report_last_displayed_time=ARCHIVE_EVIDENCE['last_displayed_report_time'],history_gap_not_independently_verified=True)
    return evidence


def day_check(prior,j):
    if j.rows(): raise RuntimeError('DAY test already started; use day-audit')
    ensure_no_other_execution()
    if history(): raise RuntimeError('Strategy transport journal not empty')
    with connected(make_day_broker) as b:
        evidence=verify_cancelled_attempt(prior,b)
        print(json.dumps({'mode':'READ_ONLY_DAY_CHECK','old_order':evidence['terminal'],'flat':True,'open_orders':0,'orders_sent':0},indent=2))
    print('DAY CHECK: PASS; no execution authorization')


def day_resume_kind(records):
    old=records.get('AUTHORIZED')
    if not isinstance(old,dict): raise RuntimeError('DAY authorization absent')
    # Recovery is permitted only before margin preview or any executable intent.
    kinds=['DAY_REAUTHORIZED','DAY_REAUTHORIZED_2','DAY_REAUTHORIZED_3']
    for i,kind in enumerate(kinds):
        if set(records)=={'AUTHORIZED',*kinds[:i]}:
            for k in kinds[:i]:
                r=records[k]
                if (r.get('account_ref')!=old.get('account_ref') or r.get('paper_operator_attestation') is not True
                    or r.get('prior_authorization_hash')!=digest(old)):
                    raise RuntimeError('DAY authorization chain mismatch')
            return kind
    raise RuntimeError('DAY resume blocked: margin/intent exists or recovery limit reached')


def verify_day_resume(prior,j,b):
    records=j.rows(); day_resume_kind(records); old=records['AUTHORIZED']
    evidence=verify_cancelled_attempt(prior,b)
    if (old.get('account_ref')!=b.ref() or old.get('paper_operator_attestation') is not True
        or old.get('baseline')!=evidence['baseline'] or old.get('prior_cancelled_attempt')!=evidence):
        raise RuntimeError('DAY original authorization/evidence mismatch')
    return old


def day_quote_check(prior,j):
    ensure_no_other_execution()
    if history(): raise RuntimeError('Strategy transport journal not empty')
    with connected(make_day_broker) as b:
        if j.rows(): verify_day_resume(prior,j,b)
        else: verify_cancelled_attempt(prior,b)
        q=obtain_quote(b.quote,'BUY'); price=quote_limit(q,'BUY')
        if b.snapshot()!=({},[]): raise RuntimeError('Account state changed during quote check')
        print(json.dumps({'mode':'READ_ONLY_DAY_QUOTE_CHECK','journal_events':list(j.rows()),'quote_type':q['quote_type'],
             'bid':q['bid'],'ask':q['ask'],'entry_limit_preview':str(price),'flat':True,'open_orders':0,'orders_sent':0},indent=2))
    print('DAY QUOTE CHECK: PASS; no execution authorization')


def run_once(j,factory=make_broker,attest=None,sleep=time.sleep,clock=time.monotonic,hold=HOLD_SECONDS,resume=False,prior=None,day_resume=False):
    if day_resume:
        if prior is None or resume: raise RuntimeError('Invalid DAY recovery mode')
        day_resume_kind(j.rows())
    elif resume:
        resume_record_kind(j.rows())
    elif j.rows(): raise RuntimeError('One-time journal already exists; use audit, never reset or resubmit')
    with connected(factory) as b:
        if b.snapshot()!=({},[]): raise RuntimeError('Test requires flat account without orders')
        account=b.verify_account()
        if resume: verify_resume(j,b)
        if day_resume: verify_day_resume(prior,j,b)
        elif prior is not None: verify_cancelled_attempt(prior,b)
        if prior is not None: quote_limit(obtain_quote(b.quote,'BUY',sleep=sleep),'BUY')
        if attest is None or not attest(account): raise PermissionError('PAPER operator confirmation missing')
        if b.verify_account()!=account: raise RuntimeError('Account changed during attestation')
        ref=b.ref(); b.attested_ref=ref; b.approve()
        if day_resume:
            old=verify_day_resume(prior,j,b)
            baseline=old['baseline']
            quote_limit(obtain_quote(b.quote,'BUY',sleep=sleep),'BUY')
            kind=day_resume_kind(j.rows())
            j.add(kind,{'account_ref':ref,'paper_operator_attestation':True,'prior_authorization_hash':digest(old),'at':utc_now()})
        elif resume:
            old=verify_resume(j,b)
            baseline=old['baseline']
            kind=resume_record_kind(j.rows())
            j.add(kind,{'account_ref':ref,'paper_operator_attestation':True,
                'prior_authorization_hash':digest(old),'at':utc_now()})
        else:
            evidence=verify_cancelled_attempt(prior,b) if prior is not None else None
            baseline=evidence['baseline'] if evidence else [stable_execution(e) for e in b.executions()]
            if b.snapshot()!=({},[]): raise RuntimeError('Account changed before authorization')
            authorization={'account_ref':ref,'paper_operator_attestation':True,'independent_api_paper_proof':False,'baseline':baseline,'at':utc_now()}
            if evidence: authorization['prior_cancelled_attempt']=evidence
            if prior is not None: quote_limit(obtain_quote(b.quote,'BUY',sleep=sleep),'BUY')
            j.add('AUTHORIZED',authorization)
        entry=leg(b,j,'ENTRY',baseline,clock=clock,sleep=sleep)
        hold_deadline=clock()+hold
        # Missing/invalid fee evidence must never prevent a risk-reducing exit.
        try:
            entry_fees=b.fees([entry['execution_id']]); j.add('ENTRY_FEES_OBSERVED',entry_fees)
        except Exception:
            entry_fees={}; print('Entry fee evidence unavailable; proceed to scheduled exit.',flush=True)
    print('Holding period started after verified fill: '+str(hold)+' seconds. Keep TWS connected.',flush=True)
    sleep(max(0,hold_deadline-clock()))
    return finish_exit(j,factory,ref,baseline,entry,entry_fees,clock,sleep)


def finish_exit(j,factory,ref,baseline,entry,entry_fees,clock=time.monotonic,sleep=time.sleep):
    # Retry a new connection only before any executable EXIT intent exists.
    # An unavailable quote or disconnected read-only preflight is not an order retry.
    for attempt in (1,2):
        try:
            return exit_session(j,factory,ref,baseline,entry,entry_fees,clock,sleep)
        except (QuoteUnavailable,ConnectionError,TimeoutError) as exc:
            records=j.rows()
            if ('EXIT_INTENT' in records or records.get('ENTRY_FILL')!=entry or attempt==2
                    or isinstance(exc,QuoteUnavailable) and not exc.retryable):
                print('EXIT NOT VERIFIED: inspect TWS immediately; no automatic order retry.',flush=True)
                raise
            print('EXIT pre-intent connectivity/quote recovery; reconnecting once. No order resubmission.',flush=True)
            sleep(2)


def exit_session(j,factory,ref,baseline,entry,entry_fees,clock,sleep):
    with connected(factory) as b:
        if b.ref()!=ref: raise RuntimeError('Account changed before exit')
        b.attested_ref=ref; b.approve()
        exit_=leg(b,j,'EXIT',baseline,entry,clock=clock,sleep=sleep)
        ids=[entry['execution_id'],exit_['execution_id']]
        deadline=clock()+15
        fees=dict(entry_fees)
        while clock()<deadline:
            rows=b.executions(); allowed_history(rows,baseline,[entry,exit_])
            fresh=b.fees(ids)
            if any(k in fees and fees[k]!=v for k,v in fresh.items()): raise RuntimeError('Conflicting fee evidence')
            fees.update(fresh)
            if set(ids).issubset(fees): break
            sleep(1)
        if b.snapshot()!=({},[]): raise RuntimeError('Final flat snapshot unavailable')
        result=account_summary(entry,exit_,fees)
        j.add('COMPLETION',{'fees':fees,'result':result,'flat_at_audit':True,'at':utc_now()})
        return {'mode':'ONE_TIME_PAPER_ENGINEERING','status':'ROUND_TRIP_VERIFIED','entry_price':entry['price'],'exit_price':exit_['price'],**result}


def attest(account):
    print('Confirm TWS visibly says SIMULATED / PAPER TRADING. Never run in a live session.')
    print('One BUY and one SELL attempt only. Delayed quotes; IOC may fail. Monitor this first run.')
    return getpass('Exact PAPER account ID (hidden): ')==account and input('Type AUTHORIZE ONE PAPER TEST: ')=='AUTHORIZE ONE PAPER TEST'


def attest_day(account):
    print('Confirm TWS visibly says SIMULATED / PAPER TRADING. Never run in a live session.')
    print('One new BUY and one SELL attempt only, DAY limit orders, 75-second polling target then cancel. Stay at TWS; disconnects may leave working orders.')
    if ARCHIVE_PATH.exists():
        print('Historical export is not a live query. Review all orders/trades after the report; do not proceed if any unexplained activity exists.')
        print('Authorization below also confirms you reviewed the intervening history and found no unexplained activity.')
    return getpass('Exact PAPER account ID (hidden): ')==account and input('Type AUTHORIZE ONE PAPER DAY TEST: ')=='AUTHORIZE ONE PAPER DAY TEST'


def probe(j):
    ensure_no_other_execution()
    if history(): raise RuntimeError('Strategy journal must be empty')
    with connected(make_broker) as b:
        p,o=b.snapshot(); q=b.quote(); funds=b.funds()
        print(json.dumps({'mode':'READ_ONLY_SMOKE_PROBE','paper_account_operator_attestation_required':True,'independent_api_paper_proof':False,
          'flat':p=={},'open_orders':len(o),'quote_type':q['quote_type'],'entry_limit_preview':str(quote_limit(q,'BUY')),
          'available_usd':str(funds),'one_time_journal_exists':bool(j.rows()),'margin_what_if_performed':False,'orders_sent':0},indent=2))
        if p or o or j.rows(): raise RuntimeError('Not ready for one-time run')


def audit(j):
    records=j.rows(); result={'mode':'READ_ONLY_SMOKE_AUDIT','journal_events':list(records),'automatic_resubmission':False,'official_strategy_performance':False}
    with connected(make_broker) as b:
        p,o=b.snapshot(); rows=b.executions()
        result.update(broker_positions={str(k):str(v) for k,v in p.items()},broker_open_orders=len(o))
        fills={}
        if records and records['AUTHORIZED']['account_ref']!=b.ref(): raise RuntimeError('Audit account mismatch')
        for kind in ('ENTRY','EXIT'):
            if kind+'_INTENT' in records:
                fill=match_fill(records[kind+'_INTENT'],rows)
                archived=records.get(kind+'_FILL')
                if fill and archived and fill!=archived: raise RuntimeError('Archived execution conflict')
                if fill or archived: fills[kind]=fill or archived
                result[kind.lower()+'_fill_visible_now']=bool(fill)
                result[kind.lower()+'_price']=(fill or archived or {}).get('price')
        if records:
            allowed_history(rows,records['AUTHORIZED']['baseline'],list(fills.values()))
        if set(fills)=={'ENTRY','EXIT'} and not p and not o:
            ids=[v['execution_id'] for v in fills.values()]
            fees=dict(records.get('ENTRY_FEES_OBSERVED',{}))
            for report in (records.get('COMPLETION',{}).get('fees',{}), b.fees(ids)):
                if any(k in fees and fees[k]!=v for k,v in report.items()): raise RuntimeError('Conflicting fee evidence')
                fees.update(report)
            result.update(account_summary(fills['ENTRY'],fills['EXIT'],fees)); result['status']='ROUND_TRIP_VERIFIED'
        else: result['status']='NO_VERIFIED_ROUND_TRIP; inspect TWS if any intent exists'
    print(json.dumps(result,indent=2))


def day_mode(j):
    rows=j.rows()
    if not rows: return 'NEW'
    day_resume_kind(rows) # reject any margin or executable intent; no reset
    return 'PRE_INTENT_RESUME'


def market_check():
    # Independent read-only quote diagnostic; no authorization/journal writes.
    with connected(make_day_broker) as b:
        q=obtain_quote(b.quote,'BUY'); price=quote_limit(q,'BUY')
        p,o=b.snapshot()
        print(json.dumps({'mode':'READ_ONLY_MARKET_CHECK','quote_type':q['quote_type'],
          'bid':q['bid'],'ask':q['ask'],'entry_limit_preview':str(price),
          'flat':not p,'open_orders':len(o),'orders_sent':0},indent=2))
    print('MARKET CHECK: PASS; no execution authorization')


def day_ready(prior,j):
    mode=day_mode(j)
    day_quote_check(prior,j)
    print('DAY READY: PASS; mode='+mode+'; no execution authorization')


def day_execute(prior,j):
    mode=day_mode(j)
    return run_once(j,factory=make_day_broker,attest=attest_day,prior=prior,day_resume=(mode=='PRE_INTENT_RESUME'))


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('command',choices=['probe','run','audit','resume-check','resume','day-check','day-run','day-audit','day-quote-check','day-resume','market-check','day-ready','day-execute']); args=parser.parse_args(); j=Journal()
    try:
        with supervisor_lock(LOCK):
            if args.command=='market-check': market_check()
            elif args.command=='day-ready': day_ready(j,Journal(RETRY_DB))
            elif args.command=='day-execute': print(json.dumps(day_execute(j,Journal(RETRY_DB)),indent=2))
            elif args.command=='day-check': day_check(j,Journal(RETRY_DB))
            elif args.command=='day-run': print(json.dumps(run_once(Journal(RETRY_DB),factory=make_day_broker,attest=attest_day,prior=j),indent=2))
            elif args.command=='day-quote-check': day_quote_check(j,Journal(RETRY_DB))
            elif args.command=='day-resume': print(json.dumps(run_once(Journal(RETRY_DB),factory=make_day_broker,attest=attest_day,prior=j,day_resume=True),indent=2))
            elif args.command=='day-audit': audit(Journal(RETRY_DB))
            elif args.command=='probe': probe(j)
            elif args.command=='audit': audit(j)
            elif args.command=='resume-check': resume_check(j)
            else: print(json.dumps(run_once(j,attest=attest,resume=args.command=='resume'),indent=2))
    except (Exception,KeyboardInterrupt) as e:
        print('STOPPED:',type(e).__name__,str(e),flush=True)
        print('Do not rerun or delete the journal. Inspect TWS immediately; if a position remains, manually resolve in PAPER. Use audit after re-enabling Read-Only API.',flush=True)
        raise SystemExit(1)

if __name__=='__main__': main()
