"""Prospective paper strategy readiness monitor. No order submission, cancellation,
margin write requests, transport arming, or synthetic trading. Uses Phase69A
locked plans and appends independent diagnostic records."""
import argparse
import json
import plistlib
import sys
from contextlib import closing
from datetime import timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from broker.broker_ledger import ROOT, DB_PATH, connect, canonical_json, digest
from broker.auto_trader import now_utc, ts, num, validate_plan, contract_month, ENTRY_WINDOW
from broker.auto_paper_gate import evaluate, readonly, verify_isolated_local
from broker.auto_paper_recovery import history, classify, snapshot_positions, load_fees
from broker.auto_paper_transport import accounting
from broker.auto_supervisor import supervisor_lock
from broker.forward_ibkr import Journal as ShadowJournal, contract_identity, stamp, heartbeat
from broker.paper_quote import QuoteUnavailable

MODE='MNQ_PAPER_READINESS_MONITOR_V1'
DB=ROOT/'data/broker/paper_readiness_v1.db'
RUN=ROOT/'data/broker/paper_readiness_v1'
LABEL='com.mnqquantai.paperreadinessv1'
POLL=120
LEAD=timedelta(minutes=15)
MINUTE=timedelta(minutes=1)
FLAGS={'order_submission_enabled':False,'execution_authorized':False,
       'broker_orders_sent':0,'actual_broker_fills':False,'official_strategy_performance':False}
LOCKED=['TRANSPORT_NOT_AUTHORIZED','KILL_SWITCH_ACTIVE','MARGIN_NOT_VERIFIED',
        'PAPER_SESSION_NOT_INDEPENDENTLY_VERIFIED']

def window(p,now):
    start=ts(p['entry'])+MINUTE
    end=ts(p['entry'])+ENTRY_WINDOW
    if now<start: return 'FUTURE'
    if now>end or now>=ts(p['exit']): return 'EXPIRED'
    return 'IN_WINDOW'

def decision(p, now, context, quote):
    """A diagnostic calculation, not permission or an order intent."""
    validate_plan(p)
    state=window(p,now)
    blockers=list(LOCKED)
    if state=='FUTURE': blockers.append('BEFORE_ENTRY_WINDOW')
    if state=='EXPIRED': blockers.append('ENTRY_WINDOW_EXPIRED')
    if p['direction']=='FLAT': blockers.append('FLAT_SIGNAL')
    if context['reconciliation']!='CONSISTENT': blockers.append('ACCOUNT_RECONCILIATION_BLOCKED')
    if context['broker_positions'] or context['broker_open_orders']: blockers.append('ACCOUNT_NOT_FLAT')
    if not context['local_and_original_oms_isolated']: blockers.append('OTHER_EXECUTION_NOT_ISOLATED')
    if context['strategy_pending_or_active']: blockers.append('STRATEGY_INTENT_UNRESOLVED')
    if p['signal_id'] in context['used_signals']: blockers.append('SIGNAL_ALREADY_USED')
    if not context['usd_funds_verified']: blockers.append('USD_FUNDS_UNVERIFIED')
    equity,peak=context['equity'],context['peak']
    preview=None
    if equity is None or peak is None or num(equity)<=0:
        blockers.append('ACCOUNTING_UNVERIFIED_OR_NONPOSITIVE')
    else:
        if quote['quote_type'] not in ('LIVE','DELAYED') or quote.get('exchange_timestamp_verified') is not False:
            raise ValueError('Unexpected quotation evidence')
        preview=evaluate(p,quote,equity,peak,now)
        blockers.extend(preview['blockers'])
    if quote['quote_type']!='LIVE': blockers.append('LIVE_QUOTE_UNAVAILABLE')
    return {'checked_at_utc':stamp(now),'window':state,'quote':quote,
            'account':{k:v for k,v in context.items() if k!='used_signals'},
            'risk_preview':preview,'blockers':list(dict.fromkeys(blockers)),**FLAGS}

def failed(p,now,stage,exc):
    q=exc.diagnostic if isinstance(exc,QuoteUnavailable) else None
    # Quote diagnostics contain only request IDs, market fields and API codes.
    return {'checked_at_utc':stamp(now),'window':window(p,now),'quote':None,
            'account':None,'risk_preview':None,'error_stage':stage,
            'error_type':type(exc).__name__,'quote_diagnostic':q,
            'blockers':['READ_ONLY_CHECK_FAILED','TRANSPORT_NOT_AUTHORIZED'],**FLAGS}

def inspect_broker(p):
    """Read-only client with request-scoped quotes and guarded account identity."""
    from broker.ibkr_execution import ExecutionBroker, ExecutionClient
    from broker.risk_engine import SAFETY_DB, account_reference
    from broker.paper_quote import ScopedQuoteClient, fetch_book
    from ibapi.contract import Contract

    class Client(ScopedQuoteClient, ExecutionClient):
        def error(self,reqId,errorTime,errorCode,errorString,advancedOrderRejectJson=''):
            if self.route_paper_quote_error(reqId,errorCode): return
            super().error(reqId,errorTime,errorCode,errorString,advancedOrderRejectJson)
        def position(self,account,contract,position,avgCost):
            if account not in self.accounts:
                with self.state_lock: self.api_errors.append({'code':'UNEXPECTED_POSITION_ACCOUNT'})
                return
            super().position(account,contract,position,avgCost)
        def openOrder(self,orderId,contract,order,orderState):
            if order.account not in self.accounts:
                with self.state_lock: self.api_errors.append({'code':'UNEXPECTED_ORDER_ACCOUNT'})
                return
            super().openOrder(orderId,contract,order,orderState)
        def placeOrder(self,*args,**kwargs): raise PermissionError('Read-only monitor')
        def cancelOrder(self,*args,**kwargs): raise PermissionError('Read-only monitor')
        def reqGlobalCancel(self,*args,**kwargs): raise PermissionError('Read-only monitor')

    class Broker(ExecutionBroker):
        def verify_account(self):
            if self.host!='127.0.0.1' or self.port!=7497 or self.client_id!=93:
                raise PermissionError('Unexpected endpoint')
            accounts=self.get_accounts()
            if len(accounts)!=1 or not accounts[0].startswith('DU'):
                raise PermissionError('Paper account required')
            with closing(readonly(SAFETY_DB)) as c:
                state=c.execute('SELECT account_ref,halted FROM safety_state WHERE id=1').fetchone()
            if not state or state['account_ref']!=account_reference(accounts[0]) or state['halted']!=1:
                raise PermissionError('Whitelisted PAPER account and active halt required')
            return accounts[0]

    stage='CONNECT'
    b=Broker(); b.client_id=93; b._client=Client()
    try:
        b.connect()
        stage='ACCOUNT_IDENTITY'
        ref=account_reference(b.verify_account())
        stage='ISOLATION'
        try:
            verify_isolated_local()
            with closing(readonly(DB_PATH)) as c:
                isolated=c.execute('SELECT COUNT(*) FROM order_intents').fetchone()[0]==0
        except (RuntimeError,ValueError,OSError): isolated=False
        stage='RECONCILIATION'
        rows=history()
        before=b.get_snapshot(); positions=snapshot_positions(before)
        executions=b.get_execution_history(); completed=b.get_completed_orders()
        after=b.get_snapshot()
        if positions!=snapshot_positions(after) or before['open_orders']!=after['open_orders']:
            raise RuntimeError('State changed during reconciliation')
        with b._client.state_lock:
            statuses=list(b._client.order_status_rows.values())
        import inspect
        if "statuses" in inspect.signature(classify).parameters:
            result=classify(rows,ref,after,executions,completed,statuses=statuses)
        elif not rows:
            result=classify(rows,ref,after,executions,completed)
        else:
            raise RuntimeError("Legacy reconciliation API requires upgrade for existing strategy intents")

        rec,eq,peak=accounting(rows,load_fees())
        stage='ACCOUNT_FUNDS'
        funds=b.get_account_summary()
        def positive_usd(key):
            v=[num(r['value']) for r in funds if r['metric']==key and r['currency']=='USD']
            return len(v)==1 and v[0]>0
        ctx={'reconciliation':result['status'],'broker_positions':len(after['positions']),
             'broker_open_orders':len(after['open_orders']),
             'local_and_original_oms_isolated':isolated,
             'strategy_pending_or_active':bool(rec['pending'] or rec['active']),
             'used_signals':sorted({r['intent']['signal_id'] for r in rows}),
             'usd_funds_verified':all(positive_usd(k) for k in ('AvailableFunds','ExcessLiquidity','NetLiquidation')),
             'equity':str(eq) if eq is not None else None,'peak':str(peak) if peak is not None else None,
             'snapshot_at_utc':after['timestamp_utc'],'account_whitelist_verified':True}
        stage='CONTRACT_IDENTITY'
        details=b.resolve_mnq(contract_month(p['contract']))
        cid=contract_identity(details,p['contract'],p['expiration'])
        contract=Contract(); contract.conId=cid; contract.symbol='MNQ'; contract.secType='FUT'
        contract.exchange='CME'; contract.currency='USD'
        stage='QUOTE'
        d=fetch_book(b._client,contract,b.is_connected)
        stage='FINAL_CHECK'
        if account_reference(b.verify_account())!=ref or history()!=rows:
            raise RuntimeError('Account or journal changed during probe')
        with b._client.state_lock:
            if b._client.api_errors: raise RuntimeError('Unexpected API error')
        now=now_utc()
        if not 0<=(now-ts(after['timestamp_utc'])).total_seconds()<=30:
            raise RuntimeError('Account snapshot stale at quote')
        quote={'bid':d['bid'],'ask':d['ask'],'con_id':cid,'contract':p['contract'],
               'quote_type':d['quote_type'],'observed_at':d['observed_at'],
               'source':'IBKR_REQUEST_SCOPED_READ_ONLY_BOOK','exchange_timestamp_verified':False,
               'api_codes':d['api_codes'],'callback_age_seconds':d['callback_age_seconds']}
        return decision(p,now,ctx,quote)
    except Exception as exc:
        return failed(p,now_utc(),stage,exc)
    finally:
        b.disconnect()

class Journal:
    def __init__(self,path=DB):
        self.path=Path(path)
        if self.path.is_symlink() or (self.path.resolve().is_relative_to((ROOT/'data').resolve()) and self.path.resolve()!=DB.resolve()):
            raise ValueError('Protected database')
    def init(self):
        with connect(self.path) as c:
            c.executescript("""
              CREATE TABLE IF NOT EXISTS readiness_cycles(seq INTEGER PRIMARY KEY AUTOINCREMENT,payload TEXT NOT NULL,checksum TEXT NOT NULL);
              CREATE TRIGGER IF NOT EXISTS readiness_no_update BEFORE UPDATE ON readiness_cycles BEGIN SELECT RAISE(ABORT,'append only'); END;
              CREATE TRIGGER IF NOT EXISTS readiness_no_delete BEFORE DELETE ON readiness_cycles BEGIN SELECT RAISE(ABORT,'append only'); END;
            """)
    def _read(self,c):
        result=[]; prev=None
        for row in c.execute('SELECT * FROM readiness_cycles ORDER BY seq'):
            d=json.loads(row['payload'])
            if digest(d)!=row['checksum'] or d['mode']!=MODE or any(d.get(k)!=v for k,v in FLAGS.items()):
                raise RuntimeError('Readiness record invalid')
            start,end=ts(d['started_at_utc']),ts(d['completed_at_utc'])
            if end<start or (prev and start<prev): raise RuntimeError('Nonmonotonic readiness history')
            prev=end
            for item in d['checks']:
                validate_plan(item['plan']); r=item['result']; t=ts(r['checked_at_utc'])
                if not start<=t<=end or r['window']!=window(item['plan'],t) or any(r.get(k)!=v for k,v in FLAGS.items()) or 'TRANSPORT_NOT_AUTHORIZED' not in r['blockers']:
                    raise RuntimeError('Invalid recorded check')
            result.append(d)
        return result
    def rows(self):
        if not self.path.exists(): return []
        with closing(readonly(self.path)) as c: return self._read(c)
    def append(self,d):
        with connect(self.path) as c:
            c.execute('BEGIN IMMEDIATE')
            c.execute('INSERT INTO readiness_cycles(payload,checksum) VALUES (?,?)',(canonical_json(d),digest(d)))
            self._read(c)

def aggregate(states,rows,now):
    all_checks={}
    for row in rows:
        for item in row['checks']:
            p=item['plan']; sid=p['signal_id']
            if sid not in states or states[sid]['plan']!=p:
                raise RuntimeError('Phase69A source plan missing or changed')
            all_checks.setdefault(sid,[]).append(item['result'])
    items=[]
    for sid,s in sorted(states.items(),key=lambda pair:pair[1]['plan']['entry']):
        p=s['plan']; checks=all_checks.get(sid,[]); in_window=[r for r in checks if r['window']=='IN_WINDOW']
        w=window(p,now)
        if w=='EXPIRED': stage='WINDOW_ENDED_CHECKED' if in_window else 'WINDOW_ENDED_WITHOUT_CHECK'
        elif w=='IN_WINDOW': stage='IN_WINDOW_CHECKED' if in_window else 'IN_WINDOW_AWAITING_CHECK'
        else: stage='WAITING_FOR_ENTRY'
        items.append({'prediction_id':p['prediction_id'],'contract':p['contract'],'direction':p['direction'],
                      'forecast_pct':str(num(p['forecast'])*100),'entry_time_utc':p['entry'],'exit_time_utc':p['exit'],
                      'entry_chicago':ts(p['entry']).astimezone(ZoneInfo('America/Chicago')).isoformat(),
                      'exit_chicago':ts(p['exit']).astimezone(ZoneInfo('America/Chicago')).isoformat(),
                      'decision_status':stage,'checks_in_entry_window':len(in_window),
                      'latest_check':checks[-1] if checks else None,
                      'last_in_window_check':in_window[-1] if in_window else None,
                      'shadow_status':s['terminal'] or ('ENTRY_CAPTURED' if s['entry'] else 'WAITING_FOR_ENTRY')})
    return items

def run_cycle(j,shadow,directory=RUN,probe=False,clock=now_utc,provider=inspect_broker):
    with supervisor_lock(directory):
        start=clock(); j.init(); rows=j.rows()
        checks=[]; error=None
        try:
            _,states=shadow.state()
            prior=aggregate(states,rows,clock())
            seen={x['prediction_id'] for x in prior if x['latest_check'] and not x['latest_check'].get('error_type')}
            for s in sorted(states.values(),key=lambda s:s['plan']['entry']):
                p=s['plan']; n=clock(); w=window(p,n)
                if w=='EXPIRED': continue
                # Background monitoring polls near the window. First check (or
                # explicit probe) also previews future plans. No past quote replay.
                if w=='FUTURE' and ts(p['entry'])-n>LEAD and not probe and p['prediction_id'] in seen: continue
                try: r=provider(p)
                except Exception as ex: r=failed(p,clock(),'PROVIDER',ex)
                checks.append({'plan':p,'result':r})
        except Exception as ex:
            error=type(ex).__name__
        d={'mode':MODE,'started_at_utc':stamp(start),'completed_at_utc':stamp(clock()),
           'outcome':'BLOCKED' if error else 'CHECK_ERROR' if any(x['result'].get('error_type') for x in checks) else 'OK',
           'error_type':error,'checks':checks,**FLAGS}
        # Archive only meaningful checks/errors; keep idle health separately.
        if checks or error: j.append(d)
        heartbeat(Path(directory),{k:v for k,v in d.items() if k!='checks'})
        return d

def status(j,shadow,clock=now_utc,directory=RUN):
    now=clock(); _,states=shadow.state(); rows=j.rows()
    h=Path(directory)/'heartbeat.json'
    last=json.loads(h.read_text()) if h.exists() else None
    if last and (last.get('mode')!=MODE or any(last.get(k)!=v for k,v in FLAGS.items())): raise RuntimeError('Invalid heartbeat')
    age=(now-ts(last['completed_at_utc'])).total_seconds() if last else None
    return {'mode':MODE,'scheduler_health':'NO_CYCLE' if age is None else 'STALE' if not 0<=age<=360 else last['outcome'],
            'last_cycle_utc':last['completed_at_utc'] if last else None,'last_cycle_age_seconds':age,
            'last_cycle_error_type':last['error_type'] if last else None,'cycles_recorded':len(rows),
            'plans':aggregate(states,rows,now),
            'limitations':'Readiness diagnostics only. Delayed quotes are not live prices; no order, What-If margin preview, fill or PnL. Prior checks are not current authorization.',**FLAGS}

def launch_config(python,root,directory):
    return {'Label':LABEL,'ProgramArguments':[str(python),'-u','-m','broker.paper_readiness','once'],
            'WorkingDirectory':str(root),'RunAtLoad':True,'StartInterval':POLL,
            'StandardOutPath':str(directory/'stdout.log'),'StandardErrorPath':str(directory/'stderr.log'),
            'EnvironmentVariables':{'PYTHONUNBUFFERED':'1'}}

def configure():
    if sys.platform!='darwin': raise RuntimeError('macOS required')
    ShadowJournal().state()
    cfg=launch_config(Path(sys.executable),ROOT,RUN)
    path=Path.home()/'Library/LaunchAgents'/f'{LABEL}.plist'
    RUN.mkdir(parents=True,exist_ok=True); path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        with path.open('rb') as f:
            if plistlib.load(f)!=cfg: raise RuntimeError('Existing LaunchAgent differs; no overwrite')
    else:
        with path.open('xb') as f: plistlib.dump(cfg,f)
    print('CONFIGURED (not loaded):',path)

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('command',choices=['probe','once','status','configure'])
    cmd=a.parse_args().command
    if cmd=='configure': configure(); return
    j=Journal(); shadow=ShadowJournal()
    if cmd=='status':
        print(json.dumps(status(j,shadow),indent=2,allow_nan=False)); return
    out=run_cycle(j,shadow,probe=cmd=='probe')
    print(json.dumps(out,indent=2,allow_nan=False))
    if out['outcome']!='OK': raise SystemExit(2)

if __name__=='__main__': main()
