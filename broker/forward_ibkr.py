"""Independent prospective model evaluation using IBKR historical TRADES bars.

No orders, fills, simulated portfolio or changes to MNQ_FORWARD_V2. Every
observation is enrolled before entry and captured inside an immutable window.
"""
import argparse
import hashlib
import json
import math
import os
import plistlib
import sys
import tempfile
import time
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import Event, Lock

from broker.auto_trader import get_plans, validate_plan, contract_month, now_utc, ts, num
from broker.broker_ledger import ROOT, connect, canonical_json, digest
from broker.auto_paper_gate import readonly
from broker.auto_supervisor import supervisor_lock, refresh_signals

MODE = 'MNQ_IBKR_HISTORICAL_SHADOW_V1'
DB = ROOT / 'data/broker/ibkr_forward_v1.db'
RUN = ROOT / 'data/broker/ibkr_forward_v1'
LABEL = 'com.mnqquantai.ibkrforwardv1'
POLL = 120
ENTRY_WINDOW = timedelta(minutes=60)
EXIT_WINDOW = timedelta(hours=48)
MINUTE = timedelta(minutes=1)
SOURCE = 'IBKR_HISTORICAL_TRADES_1M'
FLAGS = {'official_strategy_performance':False,'actual_broker_fills':False,
         'order_submission_enabled':False,'broker_orders_sent':0}
INFO = {2104,2106,2107,2108,2158}
HIST_ID = 9201

class DataUnavailable(RuntimeError):
    def __init__(self, reason, codes=()):
        self.reason = reason
        self.codes = sorted(set(codes))
        super().__init__(reason)

def stamp(t):
    return t.astimezone(timezone.utc).isoformat()

def protocol():
    return {'mode':MODE,'source':SOURCE,'source_experiment':'MNQ_FORWARD_V2',
            'model':'Expanding_Single','capture':'exact completed scheduled minute OPEN; positive OHLCV; no substitutes',
            'entry_capture_window_minutes':60,'exit_capture_window_hours':48,
            'minimum_enrollment_lead_seconds':60,'returns':'exit_open/entry_open-1',
            'execution':'OBSERVATIONS ONLY; no position simulation, no orders, no settlement of V2',
            'module_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),**FLAGS}

def validate_enrollment(plan, activated, recorded):
    validate_plan(plan)
    entry, exit_, registered = (ts(plan[k]) for k in ('entry','exit','registered'))
    if any(t.second or t.microsecond for t in (entry,exit_)):
        raise ValueError('Plan schedule not aligned to whole minute')
    if registered > recorded or recorded < activated or entry-recorded < MINUTE:
        raise ValueError('Enrollment not prospective')
    if entry-activated < MINUTE:
        raise ValueError('Plan predates activation')

def validate_bar(row, target):
    if ts(row['bar_time_utc']) != target:
        raise DataUnavailable('EXACT_MINUTE_UNAVAILABLE')
    o,h,l,c,v = (num(row[k]) for k in ('open','high','low','close','volume'))
    if v <= 0 or v != v.to_integral_value():
        raise DataUnavailable('INVALID_TRADE_VOLUME')
    if min(o,h,l,c) <= 0 or any(p%num('.25') for p in (o,h,l,c)):
        raise DataUnavailable('INVALID_TICK_OR_PRICE')
    if h < max(o,l,c) or l > min(o,h,c):
        raise DataUnavailable('INVALID_OHLC')
    return {k:str(x) for k,x in zip(('open','high','low','close','volume'),(o,h,l,c,v))}

def contract_identity(details, symbol, expiration=None):
    month=contract_month(symbol)
    local='MNQ'+symbol[3]+symbol[4:6]
    expiry=str(details['Expiration'])
    if (type(details['ConId']) is not int or details['ConId']<=0 or details['Symbol']!='MNQ'
        or details['LocalSymbol'] not in (local,local[:-2]+local[-1])
        or details['Exchange']!='CME' or details['Currency']!='USD'
        or num(details['Multiplier'])!=2 or num(details['MinimumTick'])!=num('.25')
        or len(expiry)!=8 or not expiry.isdigit() or not expiry.startswith(month)):
        raise DataUnavailable('CONTRACT_IDENTITY_MISMATCH')
    if expiration and expiry!=expiration.replace('-',''):
        raise DataUnavailable('CONTRACT_EXPIRATION_MISMATCH')
    return details['ConId']

def exact_evidence(rows, details, symbol, target, started, completed, expiration=None):
    if not target+MINUTE <= started <= completed:
        raise DataUnavailable('INVALID_CAPTURE_CHRONOLOGY')
    cid=contract_identity(details,symbol,expiration)
    matches=[r for r in rows if ts(r['bar_time_utc'])==target]
    if not matches:
        raise DataUnavailable('EXACT_MINUTE_UNAVAILABLE')
    if len(matches)!=1:
        raise DataUnavailable('DUPLICATE_EXACT_MINUTE')
    return {'source':SOURCE,'contract':symbol,'con_id':cid,'contract_details':details,
            'bar_time_utc':stamp(target),'request_started_utc':stamp(started),
            'download_completed_utc':stamp(completed),'ohlcv':validate_bar(matches[0],target),
            'completed_callback_verified':True,'verified_fill':False}

def validate_evidence(e, plan, leg, recorded):
    target=ts(plan['entry' if leg=='ENTRY' else 'exit'])
    end=target+(ENTRY_WINDOW if leg=='ENTRY' else EXIT_WINDOW)
    required_cid=contract_identity(e['contract_details'],plan['contract'],plan['expiration'])
    if (e.get('source')!=SOURCE or e.get('contract')!=plan['contract'] or e.get('con_id')!=required_cid
        or e.get('verified_fill') is not False or e.get('completed_callback_verified') is not True):
        raise ValueError('Evidence identity mismatch')
    if not target+MINUTE <= ts(e['request_started_utc']) <= ts(e['download_completed_utc']) <= recorded <= end:
        raise ValueError('Capture outside locked window')
    validate_bar(dict(e['ohlcv'],bar_time_utc=e['bar_time_utc']),target)

def fetch_exact(symbol, target, expiration=None):
    """A new read-only socket per bounded historical request. No order methods."""
    from broker.ibkr_adapter import IBKRClient, IBKRPaperBroker
    from broker.risk_engine import SAFETY_DB, account_reference
    from ibapi.contract import Contract

    class HistoryClient(IBKRClient):
        def __init__(self):
            super().__init__()
            self.done=Event(); self.rows=[]; self.errors=[]; self.completed=False; self.guard=Lock()
        def historicalData(self, reqId, bar):
            if reqId!=HIST_ID: return
            with self.guard:
                if self.completed: return
                try:
                    t=datetime.fromtimestamp(int(bar.date),timezone.utc)
                    self.rows.append({'bar_time_utc':stamp(t),'open':str(bar.open),
                                      'high':str(bar.high),'low':str(bar.low),
                                      'close':str(bar.close),'volume':str(bar.volume)})
                except (ValueError,TypeError,OverflowError,OSError):
                    self.errors.append('INVALID_BAR_TIMESTAMP'); self.done.set()
        def historicalDataEnd(self, reqId, start, end):
            if reqId==HIST_ID:
                with self.guard:
                    self.completed=True; self.done.set()
        def error(self,reqId,errorTime,errorCode,errorString,advancedOrderRejectJson=""):
            if errorCode in INFO: return
            # Do not log raw error text that could contain account data.
            if reqId in (HIST_ID,2001,-1):
                with self.guard:
                    self.errors.append(str(errorCode))
                    if reqId==HIST_ID or errorCode in (1100,1300): self.done.set()
        def placeOrder(self,*args,**kwargs):
            raise PermissionError('Read-only historical client')
        def cancelOrder(self,*args,**kwargs):
            raise PermissionError('Read-only historical client')

    now=now_utc()
    if now < target+MINUTE:
        raise DataUnavailable('MINUTE_NOT_COMPLETE')
    b=IBKRPaperBroker(); b.client_id=92; b._client=HistoryClient()
    c=b._client
    requested=False
    try:
        b.connect()
        account=b.get_accounts()[0]
        with closing(readonly(SAFETY_DB)) as db:
            state=db.execute('SELECT account_ref,halted FROM safety_state WHERE id=1').fetchone()
        if not account.startswith('DU') or not state or state['account_ref']!=account_reference(account) or state['halted']!=1:
            raise PermissionError('Approved PAPER account and original halt required')
        details=b.resolve_mnq(contract_month(symbol))
        cid=contract_identity(details,symbol,expiration)
        with c.guard:
            if c.errors: raise DataUnavailable('BROKER_API_ERROR',c.errors)
        contract=Contract()
        contract.conId=cid; contract.symbol='MNQ'; contract.secType='FUT'
        contract.exchange='CME'; contract.currency='USD'
        started=now_utc()
        # Query a completed interval near the exact target, never the latest quote.
        end=min(started.replace(second=0,microsecond=0),target+timedelta(minutes=10))
        if end<target+MINUTE: raise DataUnavailable('MINUTE_NOT_COMPLETE')
        requested=True
        c.reqHistoricalData(HIST_ID,contract,end.strftime('%Y%m%d %H:%M:%S UTC'),
                            '7200 S','1 min','TRADES',0,2,False,[])
        ready=c.done.wait(45)
        completed=now_utc()
        with c.guard:
            errors=list(c.errors); rows=list(c.rows); finished=c.completed
        if errors: raise DataUnavailable('BROKER_API_ERROR',errors)
        if not ready or not finished or not b.is_connected():
            raise DataUnavailable('HISTORY_INCOMPLETE_OR_TIMEOUT')
        return exact_evidence(rows,details,symbol,target,started,completed,expiration)
    finally:
        if requested and b.is_connected() and not c.completed:
            try: c.cancelHistoricalData(HIST_ID)
            except Exception: pass
        b.disconnect()

def event_body(kind, sid, payload, recorded):
    return {'kind':kind,'signal_id':sid,'payload':payload,'recorded_at':recorded}

class Journal:
    def __init__(self,path=DB,clock=now_utc):
        self.path=Path(path); self.clock=clock
        if self.path.resolve().is_relative_to((ROOT/'data').resolve()) and self.path.resolve()!=DB.resolve():
            raise ValueError('Original database forbidden')
        if self.path.is_symlink(): raise ValueError('Journal symlink forbidden')
    def initialize(self):
        with connect(self.path) as c:
            c.executescript('''
            CREATE TABLE IF NOT EXISTS ibkr_shadow_events(
              seq INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT NOT NULL,
              signal_id TEXT NOT NULL, payload TEXT NOT NULL, recorded_at TEXT NOT NULL,
              checksum TEXT NOT NULL);
            CREATE UNIQUE INDEX IF NOT EXISTS ibkr_shadow_unique
            ON ibkr_shadow_events(kind,signal_id) WHERE kind!='ATTEMPT_FAILED';
            CREATE TRIGGER IF NOT EXISTS ibkr_shadow_no_update BEFORE UPDATE ON ibkr_shadow_events
            BEGIN SELECT RAISE(ABORT,'append only'); END;
            CREATE TRIGGER IF NOT EXISTS ibkr_shadow_no_delete BEFORE DELETE ON ibkr_shadow_events
            BEGIN SELECT RAISE(ABORT,'append only'); END;
            ''')
            c.execute('BEGIN IMMEDIATE')
            if not c.execute('SELECT 1 FROM ibkr_shadow_events LIMIT 1').fetchone():
                self._append(c,'ACTIVATED','',protocol(),self.clock())
            else: self.replay(c)
    def _append(self,c,kind,sid,payload,recorded):
        at=stamp(recorded)
        body=event_body(kind,sid,payload,at)
        c.execute('INSERT INTO ibkr_shadow_events(kind,signal_id,payload,recorded_at,checksum) VALUES(?,?,?,?,?)',
                  (kind,sid,canonical_json(payload),at,digest(body)))
    def replay(self,c):
        records=c.execute('SELECT * FROM ibkr_shadow_events ORDER BY seq').fetchall()
        activated=None; states={}; previous=None
        for r in records:
            kind,sid,at=r['kind'],r['signal_id'],ts(r['recorded_at'])
            payload=json.loads(r['payload'])
            if digest(event_body(kind,sid,payload,r['recorded_at']))!=r['checksum']:
                raise RuntimeError('Journal checksum mismatch')
            if previous and at<previous: raise RuntimeError('Clock moved backwards')
            previous=at
            if kind=='ACTIVATED':
                if activated or sid or payload!=protocol(): raise RuntimeError('Protocol mismatch')
                activated=at; continue
            if not activated: raise RuntimeError('Missing activation')
            if kind=='PLAN':
                if sid in states or payload['signal_id']!=sid: raise RuntimeError('Duplicate plan')
                validate_enrollment(payload,activated,at)
                states[sid]={'plan':payload,'enrolled_at':stamp(at),'entry':None,'exit':None,
                             'terminal':None,'failures':0,'last_error':None}
                continue
            if sid not in states: raise RuntimeError('Unknown plan')
            s=states[sid]; p=s['plan']
            if s['terminal']: raise RuntimeError('Event after terminal')
            if kind=='ATTEMPT_FAILED':
                leg=payload['leg']; expected='EXIT' if s['entry'] else 'ENTRY'
                if leg!=expected: raise RuntimeError('Failure for wrong leg')
                s['failures']+=1; s['last_error']=payload
                continue
            if kind=='ENTRY_CAPTURED':
                if s['entry']: raise RuntimeError('Duplicate entry')
                validate_evidence(payload,p,'ENTRY',at); s['entry']=payload; s['last_error']=None
            elif kind=='EXIT_CAPTURED':
                if not s['entry'] or s['exit']: raise RuntimeError('Invalid exit lifecycle')
                validate_evidence(payload,p,'EXIT',at)
                if s['entry']['con_id']!=payload['con_id']: raise RuntimeError('Exit contract changed')
                s['exit']=payload; s['terminal']='OBSERVATION_SETTLED'; s['last_error']=None
            elif kind in ('ENTRY_MISSED','EXIT_MISSED'):
                leg='EXIT' if s['entry'] else 'ENTRY'
                target=ts(p['exit' if s['entry'] else 'entry'])
                if kind!=leg+'_MISSED' or at<=target+(EXIT_WINDOW if s['entry'] else ENTRY_WINDOW):
                    raise RuntimeError('Premature or invalid miss')
                s['terminal']=kind
            else: raise RuntimeError('Unexpected event '+kind)
        if not activated: raise RuntimeError('Missing activation')
        return activated, states
    def state(self):
        if not self.path.exists(): raise RuntimeError('Run init before use')
        with closing(readonly(self.path)) as c:
            c.execute('BEGIN')
            return self.replay(c)
    def add(self,kind,sid,payload):
        # Replay and validate before committing; failed transition rolls back.
        with connect(self.path) as c:
            c.execute('BEGIN IMMEDIATE')
            self.replay(c)
            self._append(c,kind,sid,payload,self.clock())
            self.replay(c)

def due(j,provider=fetch_exact):
    _, states=j.state()
    # A shared boundary can serve two observations; request only once per cycle.
    cache={}
    for sid,s in sorted(states.items(),key=lambda x:(not bool(x[1]['entry']),x[1]['plan']['entry'])):
        if s['terminal']: continue
        p=s['plan']; leg='EXIT' if s['entry'] else 'ENTRY'
        target=ts(p['exit' if leg=='EXIT' else 'entry'])
        deadline=target+(EXIT_WINDOW if leg=='EXIT' else ENTRY_WINDOW)
        now=j.clock()
        if now>deadline:
            j.add(leg+'_MISSED',sid,{'reason':'CAPTURE_WINDOW_EXPIRED','last_error':s['last_error']})
            continue
        if now<target+MINUTE: continue
        key=(p['contract'],p['expiration'],stamp(target))
        try:
            if key not in cache: cache[key]=provider(p['contract'],target,p['expiration'])
            e=cache[key]
            # Recheck at the time the journal append will occur.
            validate_evidence(e,p,leg,j.clock())
            if s['entry'] and s['entry']['con_id']!=e['con_id']:
                raise ValueError('Exit contract changed')
        except (DataUnavailable,TimeoutError,ConnectionError,PermissionError,ValueError,RuntimeError,OSError) as exc:
            reason=exc.reason if isinstance(exc,DataUnavailable) else type(exc).__name__
            codes=exc.codes if isinstance(exc,DataUnavailable) else []
            j.add('ATTEMPT_FAILED',sid,{'leg':leg,'reason':reason,'api_codes':codes})
            continue
        # Journal integrity or transition failures are not data failures.
        j.add(leg+'_CAPTURED',sid,e)

def enroll(j, plans):
    activation, states=j.state()
    for p in sorted(plans,key=lambda x:x['entry']):
        validate_plan(p)
        sid=p['signal_id']
        if sid in states:
            if states[sid]['plan']!=p: raise RuntimeError('Locked plan changed')
            continue
        now=j.clock()
        if ts(p['entry'])-now<MINUTE: continue # no retrospective enrollment
        validate_enrollment(p,activation,now)
        j.add('PLAN',sid,p)
        states[sid]={'plan':p}

def report(j):
    activation, states=j.state(); items=[]; errors=[]; correct=0; counts={}
    for s in sorted(states.values(),key=lambda x:x['plan']['entry']):
        p=s['plan']; status=s['terminal'] or ('ENTRY_CAPTURED' if s['entry'] else 'WAITING_FOR_ENTRY')
        d={'prediction_id':p['prediction_id'],'contract':p['contract'],'direction':p['direction'],
           'forecast_pct':str(num(p['forecast'])*100),'entry_time_utc':p['entry'],'exit_time_utc':p['exit'],
           'enrolled_at_utc':s['enrolled_at'],'status':status,'attempt_failures':s['failures'],
           'last_data_error':s['last_error'],'entry_open':s['entry']['ohlcv']['open'] if s['entry'] else None,
           'exit_open':s['exit']['ohlcv']['open'] if s['exit'] else None}
        if s['exit']:
            actual=num(d['exit_open'])/num(d['entry_open'])-1
            f=num(p['forecast']); error=float((f-actual)*100)
            errors.append(error); correct+=int((f>0)==(actual>0) and (f<0)==(actual<0))
            d['observed_return_pct']=str(actual*100)
        counts[status]=counts.get(status,0)+1; items.append(d)
    n=len(errors)
    return {'mode':MODE,'activated_at_utc':stamp(activation),'enrolled_predictions':len(items),
            'settled_observations':n,'counts':counts,'rmse_pct':math.sqrt(sum(x*x for x in errors)/n) if n else None,
            'mae_pct':sum(abs(x) for x in errors)/n if n else None,
            'direction_accuracy_pct':100*correct/n if n else None,
            'observations':items,'limitations':'Selected captured observations only; historical bar opens are not fills; no strategy PnL or trading.',**FLAGS}

def heartbeat(directory, data):
    directory.mkdir(parents=True,exist_ok=True)
    fd,name=tempfile.mkstemp(dir=directory,prefix='.heartbeat-')
    try:
        with os.fdopen(fd,'w') as f:
            json.dump(data,f,allow_nan=False); f.flush(); os.fsync(f.fileno())
        os.replace(name,directory/'heartbeat.json')
    finally:
        if os.path.exists(name): os.unlink(name)

def cycle(j,directory=RUN,provider=fetch_exact,plan_source=get_plans,refresh=refresh_signals):
    with supervisor_lock(directory):
        started=j.clock(); error=None; stage='CAPTURE'
        try:
            # Protect already enrolled observations from research refresh failures.
            due(j,provider)
            stage='REFRESH_SIGNALS'
            refresh()
            stage='ENROLL_LOCKED_PLANS'
            enroll(j,plan_source())
        except Exception as exc:
            error=type(exc).__name__
        try:
            r=report(j)
            # Only a currently missing observation error is a data warning;
            # historical failures remain visible in report.
            data_pending=any(o['last_data_error'] and not o['status'].endswith('MISSED') for o in r['observations'])
            out={'mode':MODE,'started_at_utc':stamp(started),'completed_at_utc':stamp(j.clock()),
                 'outcome':'BLOCKED' if error else 'PENDING_DATA_RETRY' if data_pending else 'OK',
                 'error_type':error,'error_stage':stage if error else None,'enrolled_predictions':r['enrolled_predictions'],
                 'settled_observations':r['settled_observations'],'counts':r['counts'],**FLAGS}
        except Exception as exc:
            out={'mode':MODE,'completed_at_utc':stamp(j.clock()),'outcome':'BLOCKED','error_type':type(exc).__name__,**FLAGS}
        heartbeat(Path(directory),out)
        return out

def launch_config(python,root,directory):
    return {'Label':LABEL,'ProgramArguments':[str(python),'-u','-m','broker.forward_ibkr','once'],
            'WorkingDirectory':str(root),'RunAtLoad':True,'StartInterval':POLL,
            'StandardOutPath':str(directory/'stdout.log'),'StandardErrorPath':str(directory/'stderr.log'),
            'EnvironmentVariables':{'PYTHONUNBUFFERED':'1'}}

def configure():
    if sys.platform!='darwin': raise RuntimeError('macOS only')
    if not DB.is_file() or not (ROOT/'.venv/bin/python').is_file(): raise RuntimeError('Initialize first; research venv required')
    python=Path(sys.executable) # preserve virtualenv path
    path=Path.home()/'Library/LaunchAgents'/f'{LABEL}.plist'
    cfg=launch_config(python,ROOT,RUN)
    RUN.mkdir(parents=True,exist_ok=True); path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        with path.open('rb') as f:
            if plistlib.load(f)!=cfg: raise RuntimeError('Existing LaunchAgent differs; refusing overwrite')
    else:
        with path.open('xb') as f: plistlib.dump(cfg,f)
    print('CONFIGURED (not loaded):',path)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['init','probe','once','watch','status','configure'])
    p.add_argument('--contract'); p.add_argument('--at')
    a=p.parse_args(); j=Journal()
    if a.command=='probe':
        if not a.contract or not a.at: p.error('probe needs --contract and --at')
        t=ts(a.at)
        if t.second or t.microsecond: p.error('Minute-aligned --at required')
        print(json.dumps({'mode':'READ_ONLY_HISTORICAL_PROBE','evidence':fetch_exact(a.contract,t),**FLAGS},indent=2))
        return
    if a.command=='init':
        with supervisor_lock(RUN):
            j.initialize()
        print('IBKR SHADOW INITIALIZED; no historical backfill or orders.'); return
    if a.command=='configure': configure(); return
    if a.command=='status':
        r=report(j); h=RUN/'heartbeat.json'
        r['heartbeat']=json.loads(h.read_text()) if h.exists() else None
        r['heartbeat_age_seconds']=(now_utc()-ts(r['heartbeat']['completed_at_utc'])).total_seconds() if r['heartbeat'] else None
        age=r['heartbeat_age_seconds']
        r['scheduler_health']='NO_HEARTBEAT' if age is None else 'STALE_HEARTBEAT' if not 0<=age<=360 else r['heartbeat']['outcome']
        print(json.dumps(r,indent=2,allow_nan=False)); return
    j.state()
    while True:
        try: out=cycle(j)
        except BlockingIOError: out={'mode':MODE,'outcome':'OTHER_CYCLE_ACTIVE',**FLAGS}
        print(json.dumps(out,allow_nan=False),flush=True)
        if a.command=='once':
            if out['outcome']=='BLOCKED': raise SystemExit(1)
            return
        time.sleep(POLL)

if __name__=='__main__':
    try: main()
    except DataUnavailable as exc:
        print(json.dumps({'status':'BLOCKED','reason':exc.reason,'api_codes':exc.codes,**FLAGS}))
        raise SystemExit(1)
