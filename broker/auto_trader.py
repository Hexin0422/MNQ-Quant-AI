"""Autonomous LOCAL quote-proxy simulator. No broker order submission path."""
import argparse
import fcntl
import json
import re
import subprocess
import time
from contextlib import contextmanager
from datetime import datetime, timezone, timedelta
from decimal import Decimal
from pathlib import Path
from zoneinfo import ZoneInfo

from broker.broker_ledger import ROOT, connect, digest, canonical_json

DB = ROOT / 'data/broker/auto_local.db'
MODE = 'AUTONOMOUS_LOCAL_QUOTE_PROXY'
CAPITAL = Decimal('35000')
FEE = Decimal('1.25') # assumed per-side, not IBKR commission
MULT = Decimal('2')
TICK = Decimal('0.25')
MIN_EQUITY = Decimal('5000')
MAX_LEVERAGE = Decimal('3')
RISK_BUDGET = Decimal('0.03')
MAX_DD = Decimal('0.15')
ENTRY_WINDOW = timedelta(minutes=60)
MAX_SPREAD = Decimal('5') # experiment-only cap in points


def now_utc():
    return datetime.now(timezone.utc)


def ts(value):
    result = datetime.fromisoformat(value)
    if result.tzinfo is None:
        raise ValueError('Timezone required')
    return result.astimezone(timezone.utc)


def num(value):
    result = Decimal(str(value))
    if not result.is_finite():
        raise ValueError('Nonfinite value')
    return result


def contract_month(symbol):
    m = re.fullmatch(r'MNQ([HMUZ])(\d{2})\.CME', symbol)
    if not m:
        raise ValueError('Unexpected contract symbol')
    return '20'+m[2]+{'H':'03','M':'06','U':'09','Z':'12'}[m[1]]


def validate_plan(plan):
    entry, exit_, reg = (ts(plan[k]) for k in ('entry','exit','registered'))
    if (entry-reg).total_seconds() <= 60 or exit_ <= entry:
        raise ValueError('Invalid prospective interval')
    if type(plan['prediction_id']) is not int or plan['prediction_id'] <= 0:
        raise ValueError('Invalid prediction identity')
    expected = digest({'experiment':'MNQ_FORWARD_V2','prediction_id':plan['prediction_id'],'strategy':'Expanding_Single'})
    if plan['signal_id'] != expected:
        raise ValueError('Signal identity mismatch')
    f = num(plan['forecast'])
    if plan['direction'] != ('LONG' if f>0 else 'SHORT' if f<0 else 'FLAT'):
        raise ValueError('Forecast direction mismatch')
    if not 0 < num(plan['volatility']) < 1:
        raise ValueError('Invalid frozen volatility')
    contract_month(plan['contract'])
    expiry = datetime.fromisoformat(plan['expiration']).date()
    if exit_.astimezone(ZoneInfo('America/Chicago')).date() >= expiry:
        raise ValueError('Interval reaches expiration')


def get_plans():
    result = subprocess.run([str(ROOT/'.venv/bin/python'),'-m','broker.auto_research'],cwd=ROOT,capture_output=True,text=True,timeout=90)
    if result.returncode:
        raise RuntimeError('Research verification failed: '+result.stderr[-1200:])
    for line in reversed(result.stdout.splitlines()):
        if line.startswith('AUTO_PLANS_JSON='):
            return json.loads(line.split('=',1)[1])
    raise RuntimeError('No research output')


def get_quote(symbol):
    # Existing read-only client retains its placeOrder/cancelOrder guards.
    from broker.paper_preflight import PreflightBroker
    broker = PreflightBroker()
    broker.client_id = 64
    try:
        broker.connect()
        broker.verify_account() # original whitelist and ACTIVE kill switch
        q = broker.get_mnq_quote(contract_month(symbol))
        return q
    finally:
        broker.disconnect()


def broker_probe(symbol):
    """Account/position/quote diagnostics; no order methods invoked."""
    from broker.paper_preflight import PreflightBroker
    broker=PreflightBroker(); broker.client_id=64
    try:
        broker.connect(); broker.verify_account()
        snapshot=broker.get_snapshot()
        if not snapshot['connected'] or not snapshot['positions_verified'] or not snapshot['open_orders_verified']:
            raise RuntimeError('Account snapshot incomplete')
        funds=broker.get_account_summary()
        with broker._client.state_lock:
            errors=list(broker._client.api_errors)
        if errors:
            raise RuntimeError('Account probe returned API errors: '+str(errors))
        q=validated_quote(broker.get_mnq_quote(contract_month(symbol)),symbol,now_utc())
        return {'account_whitelist_verified':True,'original_kill_switch_active':True,
                'positions':len(snapshot['positions']),'open_orders':len(snapshot['open_orders']),
                'account_flat':not snapshot['positions'] and not snapshot['open_orders'],
                'available_funds_usd':[r['value'] for r in funds if r['metric']=='AvailableFunds' and r['currency']=='USD'],
                'quote':q,'broker_order_submission_enabled':False}
    finally:
        broker.disconnect()


def validated_quote(raw, symbol, now):
    if raw.get('connected') is not True or raw.get('verified_for_execution') is not False:
        raise ValueError('Unverified read-only quote source')
    kind = raw['market_data_type']
    if kind not in ('LIVE','DELAYED'):
        raise ValueError('Frozen or unavailable quote')
    for err in raw.get('api_errors',[]):
        if not (kind=='DELAYED' and err.get('request_id')==4001 and err.get('code')==10167):
            raise ValueError('Unexpected market data error')
    m = re.fullmatch(r'MNQ([HMUZ])(\d{2})\.CME',symbol)
    if not m or raw['contract'] not in ('MNQ'+m[1]+m[2][-1], 'MNQ'+m[1]+m[2]):
        raise ValueError('Quote contract mismatch')
    if type(raw['con_id']) is not int or raw['con_id']<=0:
        raise ValueError('Invalid contract ID')
    values = []
    for side in ('bid','ask'):
        item=raw['prices'][('delayed_' if kind=='DELAYED' else '')+side]
        p=num(item['price'])
        age=(now-ts(item['received_at_utc'])).total_seconds()
        if not 0<=age<=15 or p<=0 or p%TICK:
            raise ValueError('Invalid price or stale callback')
        values.append(p)
    bid,ask=values
    if ask<bid or ask-bid>MAX_SPREAD:
        raise ValueError('Crossed or wide quote')
    return {'bid':str(bid),'ask':str(ask),'con_id':raw['con_id'],'contract':symbol,'quote_type':kind,'observed_at':now.isoformat(),'source':'IBKR_READ_ONLY_QUOTE_PROXY','exchange_timestamp_verified':False}


class Engine:
    def __init__(self,path=DB,clock=now_utc,plan_source=get_plans,quote_source=get_quote):
        self.path=Path(path); self.clock=clock; self.plan_source=plan_source; self.quote_source=quote_source
        # A dedicated experiment database; no writes to the original stores.
        if self.path.resolve() in {(ROOT/'data/broker'/n).resolve() for n in ('paper_ledger.db','paper_safety.db','sandbox.db','sandbox_accounting.db','signal_bridge.db')}:
            raise ValueError('Original database forbidden')
        with connect(self.path) as c:
            c.executescript('''CREATE TABLE IF NOT EXISTS auto_events (
              seq INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT NOT NULL,
              signal_id TEXT, payload TEXT NOT NULL, checksum TEXT NOT NULL,
              recorded_at TEXT NOT NULL);
              CREATE UNIQUE INDEX IF NOT EXISTS auto_one_open ON auto_events(signal_id) WHERE kind='OPEN';
              CREATE UNIQUE INDEX IF NOT EXISTS auto_one_close ON auto_events(signal_id) WHERE kind='CLOSE';
              CREATE UNIQUE INDEX IF NOT EXISTS auto_one_skip ON auto_events(signal_id) WHERE kind='SKIP';
              CREATE TRIGGER IF NOT EXISTS auto_no_update BEFORE UPDATE ON auto_events BEGIN SELECT RAISE(ABORT,'append only'); END;
              CREATE TRIGGER IF NOT EXISTS auto_no_delete BEFORE DELETE ON auto_events BEGIN SELECT RAISE(ABORT,'append only'); END;''')

    @contextmanager
    def lock(self):
        with open(str(self.path)+'.lock','a') as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            try: yield
            finally: fcntl.flock(f,fcntl.LOCK_UN)

    def event(self,c,kind,payload,signal_id=None):
        stamp=self.clock().isoformat()
        body={'kind':kind,'signal_id':signal_id,'payload':payload,'recorded_at':stamp}
        c.execute('INSERT INTO auto_events(kind,signal_id,payload,checksum,recorded_at) VALUES (?,?,?,?,?)',(kind,signal_id,canonical_json(payload),digest(body),stamp))

    def state(self,c):
        state={'enabled':False,'enabled_at':None,'active':None,'cash':CAPITAL,'peak':CAPITAL,'closed':0,'done':set(),'net':Decimal(0),'last_mark':None,'reason':'Not enabled'}
        for row in c.execute('SELECT * FROM auto_events ORDER BY seq'):
            p=json.loads(row['payload']); k=row['kind']; sid=row['signal_id']
            if digest({'kind':k,'signal_id':sid,'payload':p,'recorded_at':row['recorded_at']})!=row['checksum']:
                raise RuntimeError('Event checksum mismatch')
            if k=='ENABLE':
                state.update(enabled=True,enabled_at=ts(row['recorded_at']),reason='Local simulation enabled')
            elif k=='HALT': state.update(enabled=False,reason=p['reason'])
            elif k=='SKIP': state['done'].add(sid)
            elif k=='OPEN':
                if state['active'] or sid in state['done'] or p['plan']['signal_id']!=sid: raise RuntimeError('Position invariant failed')
                state['active']=p; state['cash']-=FEE; state['last_mark']=None
            elif k=='MARK':
                if not state['active'] or state['active']['plan']['signal_id']!=sid: raise RuntimeError('Mark invariant failed')
                state['peak']=max(state['peak'],num(p['equity'])); state['last_mark']=p
            elif k=='CLOSE':
                if not state['active'] or state['active']['plan']['signal_id']!=sid: raise RuntimeError('Close invariant failed')
                gross=num(p['gross']); net=num(p['net'])
                if net!=gross-2*FEE: raise RuntimeError('Accounting invariant failed')
                state['cash']+=gross-FEE; state['net']+=net; state['closed']+=1
                state['peak']=max(state['peak'],state['cash']); state['active']=None; state['done'].add(sid); state['last_mark']=None
            else: raise RuntimeError('Unknown event kind')
        return state

    def enable(self):
        with self.lock(),connect(self.path) as c:
            c.execute('BEGIN IMMEDIATE'); s=self.state(c)
            if s['active']: raise RuntimeError('Resolve local position before enabling')
            if s['cash']<MIN_EQUITY or 1-s['cash']/s['peak']>=MAX_DD: raise RuntimeError('Risk halt cannot be reset automatically')
            if not s['enabled']: self.event(c,'ENABLE',{})

    def halt(self):
        with self.lock(),connect(self.path) as c:
            c.execute('BEGIN IMMEDIATE'); self.event(c,'HALT',{'reason':'Manual local halt; next valid quote closes local position'})

    def report(self):
        with connect(self.path) as c: s=self.state(c)
        return {'mode':MODE,'local_entries_enabled':s['enabled'],'reason':s['reason'],'closed_trades':s['closed'],'cash_after_realized_fees_usd':str(s['cash']),'closed_net_pnl_usd':str(s['net']),'peak_observed_equity_usd':str(s['peak']),'active_local_position':s['active'],'last_local_mark':s['last_mark'],'processed_signals':len(s['done']),'broker_orders_submitted':0,'official_strategy_performance':False,'actual_broker_fills':False,'fees_assumed_per_side_usd':str(FEE)}

    def cycle(self):
        with self.lock(),connect(self.path) as c:
            c.execute('BEGIN IMMEDIATE'); s=self.state(c); now=self.clock(); active=s['active']
            if active:
                p=active['plan']; sid=p['signal_id']
                if now.astimezone(ZoneInfo('America/Chicago')).date()>=datetime.fromisoformat(p['expiration']).date():
                    raise RuntimeError('Local contract expired; unresolved position requires audit, no fabricated exit')
                q=validated_quote(self.quote_source(p['contract']),p['contract'],self.clock())
                if q['con_id']!=active['quote']['con_id']: raise RuntimeError('Contract ID changed')
                price=num(q['bid'] if p['direction']=='LONG' else q['ask'])
                gross=(price-num(active['price']))*MULT*(1 if p['direction']=='LONG' else -1)
                equity=s['cash']+gross-FEE; peak=max(s['peak'],equity)
                self.event(c,'MARK',{'equity':str(equity),'gross_unrealized':str(gross),'quote':q},sid)
                risk=equity<MIN_EQUITY or 1-equity/peak>=MAX_DD
                if risk or not s['enabled'] or self.clock()>=ts(p['exit']):
                    reason='RISK' if risk else 'HALT' if not s['enabled'] else 'SCHEDULED_EXIT'
                    if risk: self.event(c,'HALT',{'reason':'Local risk threshold breached'})
                    self.event(c,'CLOSE',{'price':str(price),'gross':str(gross),'net':str(gross-2*FEE),'reason':reason,'quote':q},sid)
                    return 'LOCAL_CLOSE_'+reason
                return 'LOCAL_POSITION_MARKED'
            if not s['enabled']: return 'LOCAL_HALTED'
            plans=self.plan_source()
            for p in sorted(plans,key=lambda x:(x['entry'],x['prediction_id'])):
                validate_plan(p); sid=p['signal_id']; entry=ts(p['entry']); exit_=ts(p['exit']); now=self.clock()
                if sid in s['done'] or now<entry+timedelta(minutes=1): continue
                if entry<=s['enabled_at'] or now>entry+ENTRY_WINDOW or now>=exit_ or p['direction']=='FLAT':
                    self.event(c,'SKIP',{'reason':'Not prospective, outside entry window, or flat','plan':p},sid); continue
                q=validated_quote(self.quote_source(p['contract']),p['contract'],self.clock())
                now=self.clock()
                if now>entry+ENTRY_WINDOW or now>=exit_:
                    self.event(c,'SKIP',{'reason':'Quote arrived after entry deadline','plan':p},sid); continue
                price=num(q['ask'] if p['direction']=='LONG' else q['bid'])
                equity=s['cash']; notional=price*MULT; vol=num(p['volatility'])
                if equity<MIN_EQUITY or 1-equity/s['peak']>=MAX_DD:
                    self.event(c,'HALT',{'reason':'Local equity/drawdown threshold'}); return 'RISK_HALTED'
                if notional/equity>MAX_LEVERAGE or notional*vol>equity*RISK_BUDGET:
                    self.event(c,'SKIP',{'reason':'Risk budget or leverage failed','plan':p},sid); continue
                self.event(c,'OPEN',{'plan':p,'price':str(price),'quantity':1,'quote':q,'risk':{'equity':str(equity),'notional':str(notional),'daily_risk':str(notional*vol)}},sid)
                return 'LOCAL_OPEN'
            return 'NO_ELIGIBLE_ENTRY'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['probe','enable-local','halt','once','start','status'])
    args=parser.parse_args(); engine=Engine()
    if args.command=='probe':
        plans=get_plans(); print(json.dumps(plans,indent=2)); print('LOCKED RESEARCH READ: PASS')
        if plans:
            print(json.dumps(broker_probe(plans[0]['contract']),indent=2)); print('READ-ONLY BROKER PROBE: PASS')
        else: print('No future plan; quote probe not performed')
        return
    if args.command=='enable-local': engine.enable()
    elif args.command=='halt': engine.halt()
    elif args.command=='once': print(engine.cycle())
    elif args.command=='start':
        print('LOCAL SIMULATION ONLY; no IBKR orders. Ctrl+C stops polling.',flush=True)
        while True:
            try: print(now_utc().isoformat(),engine.cycle(),flush=True)
            except KeyboardInterrupt: break
            except Exception as exc: print(now_utc().isoformat(),'BLOCKED:',str(exc),flush=True)
            try: time.sleep(60)
            except KeyboardInterrupt: break
        return
    print(json.dumps(engine.report(),indent=2,allow_nan=False))

if __name__=='__main__': main()
