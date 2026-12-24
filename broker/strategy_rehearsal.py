"""Prospective model-driven MNQ strategy rehearsal using Phase69A captured bars.
No SDK, broker connection, executable orders, or broker fills.
Proxy prices and costs are explicitly hypothetical and separate from V2.
"""
import argparse
import json
import plistlib
import sys
from contextlib import closing
from datetime import timedelta
from pathlib import Path
from decimal import Decimal
from broker.broker_ledger import ROOT, connect, canonical_json, digest
from broker.auto_trader import (CAPITAL, MULT, TICK, FEE, MIN_EQUITY,
    MAX_LEVERAGE, RISK_BUDGET, MAX_DD, now_utc, ts, num, validate_plan)
from broker.auto_paper_gate import readonly
from broker.auto_supervisor import supervisor_lock
from broker.forward_ibkr import (Journal as ShadowJournal, stamp, heartbeat,
    validate_evidence, validate_enrollment, ENTRY_WINDOW, EXIT_WINDOW)

MODE='MNQ_MODEL_STRATEGY_REHEARSAL_V1'
DB=ROOT/'data/broker/strategy_rehearsal_v1.db'
RUN=ROOT/'data/broker/strategy_rehearsal_v1'
LABEL='com.mnqquantai.strategyrehearsalv1'
POLL=120
FLAGS={'broker_orders_sent':0,'actual_broker_fills':False,'order_submission_enabled':False,
       'execution_authorized':False,'official_strategy_performance':False}
LIMITATIONS=('Prospectively enrolled historical-open proxy rehearsal. Prices and costs are estimates, '
             'not marketable order prices or IBKR fills. No intraday quotes, actual margin verification, '
             'working-order/partial-fill simulation, or intraday drawdown protection. '
             'One contract, no overlapping positions; closed-equity drawdown only.')

def protocol():
    return {'mode':MODE,'source':'MNQ_IBKR_HISTORICAL_SHADOW_V1','capital_usd':str(CAPITAL),
            'max_contracts':1,'multiplier':str(MULT),'assumed_one_way_fee_usd':str(FEE),
            'assumed_adverse_slippage_points_per_side':str(TICK),
            'daily_risk_budget_fraction':str(RISK_BUDGET),'max_leverage':str(MAX_LEVERAGE),
            'max_closed_equity_drawdown_fraction':str(MAX_DD),'minimum_equity_usd':str(MIN_EQUITY),
            'limitations':LIMITATIONS,**FLAGS}

def validate_source(e,p,leg):
    # Phase69A itself validates its journal hash, chronology and exact minute.
    validate_evidence(e,p,leg,ts(e['download_completed_utc']))

def sign(p): return 1 if p['direction']=='LONG' else -1 if p['direction']=='SHORT' else 0

def ticket(p,e,leg):
    validate_source(e,p,leg)
    side=sign(p) * (1 if leg=='ENTRY' else -1)
    if not side: raise ValueError('Flat plan has no ticket')
    o=num(e['ohlcv']['open'])
    price=o+TICK*side
    if price<=0: raise ValueError('Invalid proxy price')
    return {'signal_id':p['signal_id'],'contract':p['contract'],'con_id':e['con_id'],'leg':leg,
            'action':'BUY' if side>0 else 'SELL','quantity':1,'reference_open':str(o),
            'proxy_price':str(price),'scheduled_time_utc':p['entry' if leg=='ENTRY' else 'exit'],
            'source':'IBKR_HISTORICAL_TRADES_1M_PLUS_ASSUMED_SLIPPAGE',
            'ticket_kind':'HYPOTHETICAL_ONLY','transmit':False,'verified_fill':False}

def risk(p,e,equity,peak):
    validate_source(e,p,'ENTRY')
    # Conservative notional on either side, including one tick adverse allowance.
    notional=(num(e['ohlcv']['open'])+TICK)*MULT
    vol=num(p['volatility']); estimated=notional*vol
    reasons=[]
    if equity<MIN_EQUITY: reasons.append('MIN_EQUITY')
    if peak<=0 or equity<=0: reasons.append('NONPOSITIVE_EQUITY')
    elif 1-equity/peak>=MAX_DD: reasons.append('CLOSED_EQUITY_DRAWDOWN_LIMIT')
    if equity<=0 or notional/equity>MAX_LEVERAGE: reasons.append('LEVERAGE_LIMIT')
    if estimated>equity*RISK_BUDGET: reasons.append('DAILY_RISK_BUDGET')
    return {'estimated_notional_usd':str(notional),'estimated_daily_risk_usd':str(estimated),
            'daily_risk_budget_usd':str(equity*RISK_BUDGET),
            'leverage':str(notional/equity) if equity>0 else None,
            'strategy_closed_equity_usd':str(equity),'closed_equity_peak_usd':str(peak),
            'frozen_volatility':str(vol),'blockers':reasons,'passed':not reasons,
            'quote_and_margin_not_verified':True}

def close_trade(p,entry,exit_e):
    ex=ticket(p,exit_e,'EXIT'); en=entry['ticket']
    if en['con_id']!=ex['con_id']: raise RuntimeError('Contract changed between proxy entry and exit')
    gross=(num(ex['proxy_price'])-num(en['proxy_price']))*MULT*sign(p)
    fee=2*FEE
    return {'entry_ticket':en,'exit_ticket':ex,'gross_proxy_pnl_usd':str(gross),
            'assumed_fees_usd':str(fee),'net_proxy_pnl_usd':str(gross-fee),
            'actual_fees_verified':False,'verified_fill':False}

class Journal:
    def __init__(self,path=DB,clock=now_utc):
        self.path=Path(path); self.clock=clock
        if self.path.is_symlink() or (self.path.resolve().is_relative_to((ROOT/'data').resolve()) and self.path.resolve()!=DB.resolve()):
            raise ValueError('Protected database')
    def init(self):
        with connect(self.path) as c:
            c.executescript("""
            CREATE TABLE IF NOT EXISTS rehearsal_events(seq INTEGER PRIMARY KEY AUTOINCREMENT,kind TEXT NOT NULL,
            sid TEXT NOT NULL,recorded TEXT NOT NULL,payload TEXT NOT NULL,checksum TEXT NOT NULL,UNIQUE(kind,sid));
            CREATE TRIGGER IF NOT EXISTS rehearsal_no_update BEFORE UPDATE ON rehearsal_events BEGIN SELECT RAISE(ABORT,'append only'); END;
            CREATE TRIGGER IF NOT EXISTS rehearsal_no_delete BEFORE DELETE ON rehearsal_events BEGIN SELECT RAISE(ABORT,'append only'); END;
            """)
            c.execute('BEGIN IMMEDIATE')
            if not c.execute('SELECT 1 FROM rehearsal_events LIMIT 1').fetchone():
                self._write(c,'ACTIVATED','',protocol())
            self.replay(c)
    def _write(self,c,kind,sid,payload):
        at=stamp(self.clock())
        body={'kind':kind,'sid':sid,'recorded':at,'payload':payload}
        c.execute('INSERT INTO rehearsal_events(kind,sid,recorded,payload,checksum) VALUES (?,?,?,?,?)',
                  (kind,sid,at,canonical_json(payload),digest(body)))
    def add(self,kind,sid,payload):
        with connect(self.path) as c:
            c.execute('BEGIN IMMEDIATE')
            self.replay(c); self._write(c,kind,sid,payload); self.replay(c)
    def state(self):
        if not self.path.exists(): raise RuntimeError('Run init before use')
        with closing(readonly(self.path)) as c:
            c.execute('BEGIN'); return self.replay(c)
    def replay(self,c):
        started=None; previous=None; states={}; active=None
        equity=peak=CAPITAL; maxdd=Decimal(0); trades=[]; halted=False
        for row in c.execute('SELECT * FROM rehearsal_events ORDER BY seq'):
            kind,sid,at=row['kind'],row['sid'],ts(row['recorded']); d=json.loads(row['payload'])
            if digest({'kind':kind,'sid':sid,'recorded':row['recorded'],'payload':d})!=row['checksum']:
                raise RuntimeError('Rehearsal journal checksum mismatch')
            if previous and at<previous: raise RuntimeError('Clock moved backwards')
            previous=at
            if kind=='ACTIVATED':
                if started or sid or d!=protocol(): raise RuntimeError('Protocol mismatch')
                started=at; continue
            if started is None: raise RuntimeError('Missing activation')
            if kind=='PLAN':
                p=d['plan']
                if sid in states or p['signal_id']!=sid: raise RuntimeError('Duplicate or mismatched plan')
                validate_enrollment(p,started,at)
                if not ts(p['registered'])<=ts(d['shadow_enrolled_at'])<=at: raise RuntimeError('Source enrollment mismatch')
                states[sid]={'plan':p,'shadow_enrolled_at':d['shadow_enrolled_at'],'status':'WAITING_FOR_ENTRY',
                             'entry':None,'exit':None,'skip':None,'trade':None}
                continue
            if sid not in states: raise RuntimeError('Unknown plan')
            s=states[sid]; p=s['plan']
            if kind=='SKIP':
                if s['status']!='WAITING_FOR_ENTRY' or at<ts(p['entry']): raise RuntimeError('Invalid skip')
                reason=d['reason']
                if reason=='RISK_BLOCK':
                    if active or halted or not sign(p) or d['risk']!=risk(p,d['evidence'],equity,peak) or d['risk']['passed'] or ts(d['evidence']['download_completed_utc'])>at:
                        raise RuntimeError('Invalid risk skip')
                elif reason=='FLAT_SIGNAL':
                    if sign(p): raise RuntimeError('Nonflat signal')
                elif reason=='SOURCE_ENTRY_MISSED':
                    if at<=ts(p['entry'])+ENTRY_WINDOW: raise RuntimeError('Premature source miss')
                elif reason=='OVERLAPPING_POSITION':
                    if not active or ts(p['entry'])>=ts(states[active]['plan']['exit']):
                        raise RuntimeError('Overlap not demonstrated')
                elif reason=='UNRESOLVED_EXIT_HALT':
                    if not halted: raise RuntimeError('Halt not established')
                else: raise RuntimeError('Unknown skip')
                s['status']='SKIPPED'; s['skip']=d; continue
            if kind=='ENTRY':
                if s['status']!='WAITING_FOR_ENTRY' or active or halted or not sign(p) or at<ts(p['entry']):
                    raise RuntimeError('Invalid entry transition')
                preview=risk(p,d['evidence'],equity,peak)
                if not preview['passed'] or d['risk']!=preview or d['ticket']!=ticket(p,d['evidence'],'ENTRY'):
                    raise RuntimeError('Entry risk/evidence mismatch')
                # No later observation or outcome participates in the entry decision.
                if ts(d['evidence']['download_completed_utc'])>at: raise RuntimeError('Future evidence')
                s['entry']=d; s['status']='HOLDING_PROXY_POSITION'; active=sid
            elif kind=='EXIT':
                if active!=sid or s['status']!='HOLDING_PROXY_POSITION' or at<ts(p['exit']):
                    raise RuntimeError('Invalid exit transition')
                actual=close_trade(p,s['entry'],d['evidence'])
                if d['trade']!=actual or ts(d['evidence']['download_completed_utc'])>at:
                    raise RuntimeError('Exit evidence mismatch')
                equity+=num(actual['net_proxy_pnl_usd']); peak=max(peak,equity)
                maxdd=max(maxdd,1-equity/peak)
                s['exit']=d; s['trade']=actual; s['status']='CLOSED_PROXY_TRADE'; trades.append(actual); active=None
            elif kind=='EXIT_DATA_MISSING':
                if active!=sid or s['status']!='HOLDING_PROXY_POSITION' or at<=ts(p['exit'])+EXIT_WINDOW:
                    raise RuntimeError('Invalid missing exit')
                s['status']='UNRESOLVED_PROXY_EXIT'; halted=True
            else: raise RuntimeError('Unknown event')
        if not started: raise RuntimeError('Missing activation')
        return {'activated':started,'states':states,'active':active,'equity':equity,'peak':peak,
                'maxdd':maxdd,'trades':trades,'halted':halted}

def source_check(local,source):
    for sid,s in local['states'].items():
        if sid not in source or source[sid]['plan']!=s['plan'] or source[sid]['enrolled_at']!=s['shadow_enrolled_at']:
            raise RuntimeError('Locked source plan changed or missing')
        original=source[sid]
        for leg in ('entry','exit'):
            if s[leg] and s[leg]['evidence']!=original[leg]: raise RuntimeError('Locked source evidence changed')
        if s['skip'] and s['skip']['reason']=='RISK_BLOCK' and s['skip']['evidence']!=original['entry']:
            raise RuntimeError('Risk evidence changed')
        if s['skip'] and s['skip']['reason']=='SOURCE_ENTRY_MISSED' and original['terminal']!='ENTRY_MISSED':
            raise RuntimeError('Source miss changed')
        if s['status']=='UNRESOLVED_PROXY_EXIT' and original['terminal']!='EXIT_MISSED':
            raise RuntimeError('Source exit miss changed')

def enroll(j,source):
    local=j.state(); source_check(local,source)
    for sid,s in sorted(source.items(),key=lambda x:x[1]['plan']['entry']):
        p=s['plan']; now=j.clock()
        if sid in local['states'] or ts(p['entry'])-now<timedelta(minutes=1): continue
        validate_enrollment(p,local['activated'],now)
        j.add('PLAN',sid,{'plan':p,'shadow_enrolled_at':s['enrolled_at']})

def advance(j,source):
    """Deterministic scheduled event ordering; exit first at equal boundaries.
    Never use the next interval's result to decide an earlier entry.
    If an earlier exit is unavailable, later entries wait or skip; no substitute.
    """
    while True:
        local=j.state(); source_check(local,source); now=j.clock()
        pending=sorted(((sid,s) for sid,s in local['states'].items()
                        if s['status']=='WAITING_FOR_ENTRY' and ts(s['plan']['entry'])<=now),
                       key=lambda x:(x[1]['plan']['entry'],x[1]['plan']['prediction_id']))
        active=local['active']
        if local['halted']:
            if not pending: return
            sid,_=pending[0]; j.add('SKIP',sid,{'reason':'UNRESOLVED_EXIT_HALT'}); continue
        if active:
            s=local['states'][active]; end=ts(s['plan']['exit']); src=source[active]
            if pending and ts(pending[0][1]['plan']['entry'])<end:
                sid,x=pending[0]
                reason='FLAT_SIGNAL' if not sign(x['plan']) else 'OVERLAPPING_POSITION'
                j.add('SKIP',sid,{'reason':reason}); continue
            if end>now: return
            if src['exit']:
                j.add('EXIT',active,{'evidence':src['exit'],'trade':close_trade(s['plan'],s['entry'],src['exit'])})
                continue
            if src['terminal']=='EXIT_MISSED':
                j.add('EXIT_DATA_MISSING',active,{'reason':'SOURCE_EXIT_MISSED'})
                continue
            return # need earlier exit evidence even if later entries available
        if not pending: return
        sid,s=pending[0]; p=s['plan']; src=source[sid]
        if not sign(p): j.add('SKIP',sid,{'reason':'FLAT_SIGNAL'}); continue
        if src['terminal']=='ENTRY_MISSED':
            j.add('SKIP',sid,{'reason':'SOURCE_ENTRY_MISSED'}); continue
        if not src['entry']: return
        e=src['entry']; check=risk(p,e,local['equity'],local['peak'])
        if not check['passed']:
            j.add('SKIP',sid,{'reason':'RISK_BLOCK','risk':check,'evidence':e})
        else:
            j.add('ENTRY',sid,{'evidence':e,'risk':check,'ticket':ticket(p,e,'ENTRY')})

def report(j):
    local=j.state(); rows=[]; counts={}
    for s in sorted(local['states'].values(),key=lambda x:x['plan']['entry']):
        p=s['plan']; st=s['status']; counts[st]=counts.get(st,0)+1
        row={'prediction_id':p['prediction_id'],'contract':p['contract'],'direction':p['direction'],
             'entry_time_utc':p['entry'],'exit_time_utc':p['exit'],'status':st,
             'risk':(s['entry'] or s['skip'] or {}).get('risk'),
             'skip_reason':s['skip']['reason'] if s['skip'] else None,
             'entry_ticket':s['entry']['ticket'] if s['entry'] else None,
             'trade':s['trade']}
        rows.append(row)
    trades=local['trades']; gross=sum((num(t['gross_proxy_pnl_usd']) for t in trades),Decimal(0))
    fees=sum((num(t['assumed_fees_usd']) for t in trades),Decimal(0))
    return {'mode':MODE,'activated_at_utc':stamp(local['activated']),'enrolled_predictions':len(rows),
            'counts':counts,'closed_proxy_trades':len(trades),'gross_closed_proxy_pnl_usd':str(gross),
            'assumed_closed_fees_usd':str(fees),'net_closed_proxy_pnl_usd':str(gross-fees),
            'closed_equity_usd':str(local['equity']),
            'closed_return_pct':str((local['equity']/CAPITAL-1)*100) if trades else None,
            'closed_performance_observations_available':bool(trades),
            'max_closed_equity_drawdown_pct':str(local['maxdd']*100) if trades else None,
            'active_proxy_position':local['active'] is not None,'halted_unresolved_exit':local['halted'],
            'unrealized_pnl_usd':None,'plans':rows,'limitations':LIMITATIONS,**FLAGS}

def cycle(j,shadow,directory=RUN):
    with supervisor_lock(directory):
        started=j.clock(); error=None
        try:
            _,source=shadow.state(); enroll(j,source); advance(j,source)
            result=report(j)
            outcome='UNRESOLVED_PROXY_EXIT' if result['halted_unresolved_exit'] else 'OK'
        except Exception as exc:
            outcome='BLOCKED'; error=type(exc).__name__
        data={'mode':MODE,'started_at_utc':stamp(started),'completed_at_utc':stamp(j.clock()),
              'outcome':outcome,'error_type':error,**FLAGS}
        heartbeat(Path(directory),data); return data

def status(j,directory=RUN):
    r=report(j); path=Path(directory)/'heartbeat.json'
    h=json.loads(path.read_text()) if path.exists() else None
    if h and (h.get('mode')!=MODE or any(h.get(k)!=v for k,v in FLAGS.items())): raise RuntimeError('Invalid heartbeat')
    age=(j.clock()-ts(h['completed_at_utc'])).total_seconds() if h else None
    r.update(heartbeat=h,heartbeat_age_seconds=age,
             scheduler_health='NO_CYCLE' if age is None else 'STALE' if not 0<=age<=360 else h['outcome'])
    return r

def launch_config(python,root,directory):
    return {'Label':LABEL,'ProgramArguments':[str(python),'-u','-m','broker.strategy_rehearsal','once'],
            'WorkingDirectory':str(root),'RunAtLoad':True,'StartInterval':POLL,
            'StandardOutPath':str(directory/'stdout.log'),'StandardErrorPath':str(directory/'stderr.log'),
            'EnvironmentVariables':{'PYTHONUNBUFFERED':'1'}}

def configure():
    if sys.platform!='darwin': raise RuntimeError('macOS required')
    Journal().state(); ShadowJournal().state()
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
    a.add_argument('command',choices=['init','once','status','configure'])
    cmd=a.parse_args().command; j=Journal(); shadow=ShadowJournal()
    if cmd=='configure': configure(); return
    if cmd=='init':
        shadow.state()
        with supervisor_lock(RUN): j.init()
        print('REHEARSAL INITIALIZED; no historical enrollment or broker orders.'); return
    if cmd=='status': print(json.dumps(status(j),indent=2,allow_nan=False)); return
    j.state()
    out=cycle(j,shadow); print(json.dumps(out,indent=2,allow_nan=False))
    if out['outcome']!='OK': raise SystemExit(2)

if __name__=='__main__': main()
