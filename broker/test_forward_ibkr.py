"""Offline tests only: no SDK/socket/market data, original files untouched."""
import sys
import types
import tempfile
import unittest
from datetime import datetime,timedelta,timezone
from pathlib import Path
from unittest.mock import patch
from broker import forward_ibkr as f
from broker.broker_ledger import digest, connect

ENTRY=datetime(2027,1,5,23,tzinfo=timezone.utc)
EXIT=ENTRY+timedelta(days=1)

def plan(i=11,entry=ENTRY,exit_=EXIT,forecast='.001'):
    return {'signal_id':digest({'experiment':'MNQ_FORWARD_V2','prediction_id':i,'strategy':'Expanding_Single'}),
            'prediction_id':i,'entry':f.stamp(entry),'exit':f.stamp(exit_),
            'registered':f.stamp(ENTRY-timedelta(days=2)),'direction':'LONG' if f.num(forecast)>0 else 'SHORT' if f.num(forecast)<0 else 'FLAT',
            'forecast':forecast,'volatility':'.02','contract':'MNQH27.CME','expiration':'2027-03-19'}

DETAILS={'ConId':840227399,'Symbol':'MNQ','LocalSymbol':'MNQH7','Exchange':'CME',
         'Expiration':'20270319','Currency':'USD','Multiplier':'2','MinimumTick':.25,'Timezone':'US/Central'}

def row(t=ENTRY,price='28000'):
    return {'bar_time_utc':f.stamp(t),'open':price,'high':str(f.num(price)+1),
            'low':str(f.num(price)-1),'close':price,'volume':'250'}

class TestEvidence(unittest.TestCase):
    def evidence(self,rows,details=DETAILS,start=None,end=None):
        return f.exact_evidence(rows,details,'MNQH27.CME',ENTRY,start or ENTRY+f.MINUTE,end or ENTRY+f.MINUTE,'2027-03-19')
    def test_valid(self):
        e=self.evidence([row(ENTRY-timedelta(minutes=1)),row()])
        self.assertEqual(e['ohlcv']['open'],'28000'); self.assertFalse(e['verified_fill'])
    def test_no_substitute(self):
        with self.assertRaisesRegex(f.DataUnavailable,'EXACT_MINUTE_UNAVAILABLE'):
            self.evidence([row(ENTRY+f.MINUTE)])
    def test_zero_volume(self):
        with self.assertRaisesRegex(f.DataUnavailable,'INVALID_TRADE_VOLUME'): self.evidence([dict(row(),volume='0')])
    def test_negative_volume(self):
        with self.assertRaises(f.DataUnavailable): self.evidence([dict(row(),volume='-1')])
    def test_duplicate(self):
        with self.assertRaisesRegex(f.DataUnavailable,'DUPLICATE'): self.evidence([row(),row()])
    def test_invalid_tick(self):
        with self.assertRaisesRegex(f.DataUnavailable,'INVALID_TICK'): self.evidence([dict(row(),open='28000.1')])
    def test_invalid_ohlc(self):
        with self.assertRaisesRegex(f.DataUnavailable,'INVALID_OHLC'): self.evidence([dict(row(),high='27999')])
    def test_contract_mismatch(self):
        with self.assertRaises(f.DataUnavailable): self.evidence([row()],dict(DETAILS,LocalSymbol='MNQM7'))
    def test_expiration_mismatch(self):
        with self.assertRaises(f.DataUnavailable): self.evidence([row()],dict(DETAILS,Expiration='20270320'))
    def test_incomplete_bar(self):
        with self.assertRaises(f.DataUnavailable): self.evidence([row()],start=ENTRY,end=ENTRY)
    def test_wrong_source(self):
        e=dict(self.evidence([row()]),source='YAHOO')
        with self.assertRaises(ValueError): f.validate_evidence(e,plan(),'ENTRY',ENTRY+f.MINUTE)
    def test_outside_capture_window(self):
        e=self.evidence([row()])
        with self.assertRaises(ValueError): f.validate_evidence(e,plan(),'ENTRY',ENTRY+f.ENTRY_WINDOW+timedelta(seconds=1))

class Clock:
    def __init__(self): self.t=ENTRY-timedelta(days=1)
    def __call__(self): return self.t

class TestLifecycle(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup); self.root=Path(tmp.name)
        self.clock=Clock(); self.j=f.Journal(self.root/'shadow.db',self.clock); self.j.initialize()
        self.calls=[]; self.p=plan()
    def provider(self,symbol,target,expiration):
        self.calls.append((symbol,target))
        return f.exact_evidence([row(target,'28000' if target==ENTRY else '28028')],
            DETAILS,symbol,target,self.clock(),self.clock(),expiration)
    def start(self):
        f.enroll(self.j,[self.p])
        self.clock.t=ENTRY+timedelta(minutes=15)
    def test_idempotent_init_enroll(self):
        f.enroll(self.j,[self.p]); self.j.initialize(); f.enroll(self.j,[self.p])
        self.assertEqual(f.report(self.j)['enrolled_predictions'],1)
    def test_no_retroactive_enroll(self):
        self.clock.t=ENTRY+f.MINUTE; f.enroll(self.j,[self.p])
        self.assertEqual(f.report(self.j)['enrolled_predictions'],0)
    def test_no_query_before_entry(self):
        f.enroll(self.j,[self.p]); f.due(self.j,self.provider); self.assertFalse(self.calls)
    def test_complete_roundtrip_observation_after_restart(self):
        self.start(); f.due(self.j,self.provider); f.due(self.j,self.provider)
        self.assertEqual(len(self.calls),1)
        self.j=f.Journal(self.j.path,self.clock)
        self.clock.t=EXIT+f.MINUTE; f.due(self.j,self.provider)
        r=f.report(self.j); self.assertEqual(r['settled_observations'],1)
        self.assertAlmostEqual(r['rmse_pct'],0); self.assertEqual(r['direction_accuracy_pct'],100)
        self.assertEqual(r['observations'][0]['status'],'OBSERVATION_SETTLED')
        self.assertFalse(r['actual_broker_fills']); self.assertEqual(r['broker_orders_sent'],0)
        f.due(self.j,self.provider); self.assertEqual(len(self.calls),2)
    def test_missing_entry_window(self):
        f.enroll(self.j,[self.p]); self.clock.t=ENTRY+f.ENTRY_WINDOW+timedelta(seconds=1)
        f.due(self.j,self.provider); self.assertFalse(self.calls)
        self.assertEqual(f.report(self.j)['counts'],{'ENTRY_MISSED':1})
    def test_missing_exit_window(self):
        self.start(); f.due(self.j,self.provider); self.clock.t=EXIT+f.EXIT_WINDOW+timedelta(seconds=1)
        f.due(self.j,self.provider)
        r=f.report(self.j); self.assertEqual(r['counts'],{'EXIT_MISSED':1}); self.assertEqual(r['settled_observations'],0)
    def test_retry_zero_volume_then_success(self):
        self.start()
        def provider(*args): raise f.DataUnavailable('INVALID_TRADE_VOLUME')
        f.due(self.j,provider); r=f.report(self.j)
        self.assertEqual(r['observations'][0]['last_data_error']['reason'],'INVALID_TRADE_VOLUME')
        self.clock.t+=f.MINUTE; f.due(self.j,self.provider)
        r=f.report(self.j); self.assertEqual(r['counts'],{'ENTRY_CAPTURED':1}); self.assertEqual(r['observations'][0]['attempt_failures'],1)
    def test_capture_deadline_crossed(self):
        self.start()
        def provider(*args):
            e=self.provider(*args); self.clock.t=ENTRY+f.ENTRY_WINDOW+timedelta(seconds=1); return e
        f.due(self.j,provider); self.assertEqual(f.report(self.j)['counts'],{'WAITING_FOR_ENTRY':1})
        f.due(self.j,self.provider); self.assertEqual(f.report(self.j)['counts'],{'ENTRY_MISSED':1})
    def test_other_conid_exit_rejected(self):
        self.start(); f.due(self.j,self.provider); self.clock.t=EXIT+f.MINUTE
        def other(symbol,target,expiration):
            return f.exact_evidence([row(target)],dict(DETAILS,ConId=123),symbol,target,self.clock(),self.clock(),expiration)
        f.due(self.j,other); self.assertEqual(f.report(self.j)['counts'],{'ENTRY_CAPTURED':1})
    def test_plan_mutation_rejected(self):
        f.enroll(self.j,[self.p])
        with self.assertRaisesRegex(RuntimeError,'Locked plan changed'): f.enroll(self.j,[dict(self.p,forecast='.002')])
    def test_append_only(self):
        with self.assertRaises(Exception):
            with connect(self.j.path) as c: c.execute("DELETE FROM ibkr_shadow_events")
    def test_invalid_transition_rolls_back(self):
        f.enroll(self.j,[self.p])
        with self.assertRaises(RuntimeError): self.j.add('ENTRY_MISSED',self.p['signal_id'],{})
        self.assertEqual(f.report(self.j)['counts'],{'WAITING_FOR_ENTRY':1})
    def test_read_only_status_does_not_create(self):
        p=self.root/'absent.db'; j=f.Journal(p,self.clock)
        with self.assertRaises(RuntimeError): f.report(j)
        self.assertFalse(p.exists())
    def test_original_db_rejected(self):
        with self.assertRaises(ValueError): f.Journal(f.ROOT/'data/broker/paper_safety.db',self.clock)
    def test_replay_hash(self):
        f.enroll(self.j,[self.p])
        with connect(self.j.path) as c:
            c.execute('DROP TRIGGER ibkr_shadow_no_update')
            c.execute("UPDATE ibkr_shadow_events SET payload='{}' WHERE kind='PLAN'")
        with self.assertRaisesRegex(RuntimeError,'checksum'): f.report(self.j)
    def test_existing_observation_managed_before_refresh_failure(self):
        self.start()
        def fail(): raise RuntimeError('Synthetic bridge failure')
        r=f.cycle(self.j,self.root/'run',self.provider,lambda:[],fail)
        self.assertEqual(r['outcome'],'BLOCKED'); self.assertEqual(r['error_stage'],'REFRESH_SIGNALS')
        self.assertEqual(f.report(self.j)['counts'],{'ENTRY_CAPTURED':1})
        self.assertTrue((self.root/'run/heartbeat.json').exists())
    def test_launch_config_no_trading(self):
        cfg=f.launch_config('/x/python','/x/project',self.root)
        self.assertEqual(cfg['ProgramArguments'][-2:],['broker.forward_ibkr','once'])
        self.assertEqual(cfg['StartInterval'],120)
    def test_no_orders_called(self):
        self.start(); f.due(self.j,self.provider)
        self.assertEqual(f.report(self.j)['broker_orders_sent'],0)

class TestSDKWiring(unittest.TestCase):
    def setUp(self):
        from broker import risk_engine
        tmp=tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        self.db=Path(tmp.name)/'safety.db'
        with connect(self.db) as c:
            c.execute('CREATE TABLE safety_state(id INTEGER,account_ref TEXT,halted INTEGER)')
            c.execute('INSERT INTO safety_state VALUES(1,?,1)',(risk_engine.account_reference('DU_SYNTHETIC'),))
        patcher=patch.object(risk_engine,'SAFETY_DB',self.db)
        patcher.start(); self.addCleanup(patcher.stop)
        self.clock=patch.object(f,'now_utc',return_value=ENTRY+timedelta(minutes=15))
        self.clock.start(); self.addCleanup(self.clock.stop)
        self.calls=[]; self.cancelled=[]; self.disconnected=[]; self.mode='ok'
        owner=self
        class Client:
            def reqHistoricalData(self,rid,contract,*args):
                owner.calls.append((rid,contract,args))
                if owner.mode=='error':
                    self.error(rid,0,162,'Synthetic permission error'); return
                bar=types.SimpleNamespace(date=str(int(ENTRY.timestamp())),open=28000,high=28001,low=27999,close=28000.25,volume=123)
                self.historicalData(7,bar) # foreign request ignored
                self.historicalData(rid,bar)
                if owner.mode=='no_end': self.done.set()
                else: self.historicalDataEnd(rid,'start','end')
            def cancelHistoricalData(self,rid): owner.cancelled.append(rid)
        class Broker:
            def connect(self): pass
            def get_accounts(self): return ('DU_SYNTHETIC',)
            def resolve_mnq(self,month): return DETAILS
            def is_connected(self): return True
            def disconnect(self): owner.disconnected.append(True)
        adapter=types.ModuleType('broker.ibkr_adapter')
        adapter.IBKRClient=Client; adapter.IBKRPaperBroker=Broker
        api=types.ModuleType('ibapi'); api.__path__=[]
        contract=types.ModuleType('ibapi.contract'); contract.Contract=type('Contract',(),{})
        patches=patch.dict(sys.modules,{'broker.ibkr_adapter':adapter,'ibapi':api,'ibapi.contract':contract})
        patches.start(); self.addCleanup(patches.stop)
    def call(self): return f.fetch_exact('MNQH27.CME',ENTRY,'2027-03-19')
    def test_readonly_wiring(self):
        e=self.call()
        self.assertEqual(e['ohlcv']['volume'],'123'); self.assertEqual(e['con_id'],840227399)
        rid,c,args=self.calls[0]
        self.assertEqual(rid,f.HIST_ID); self.assertEqual(c.conId,840227399)
        self.assertEqual(args,('20270105 23:10:00 UTC','7200 S','1 min','TRADES',0,2,False,[]))
        self.assertEqual(self.disconnected,[True])
    def test_permission_error_blocks(self):
        self.mode='error'
        with self.assertRaises(f.DataUnavailable) as e: self.call()
        self.assertEqual(e.exception.codes,['162'])
        self.assertEqual(self.cancelled,[f.HIST_ID]); self.assertEqual(self.disconnected,[True])
    def test_no_end_callback_rejected(self):
        self.mode='no_end'
        with self.assertRaisesRegex(f.DataUnavailable,'HISTORY_INCOMPLETE'): self.call()
        self.assertEqual(self.cancelled,[f.HIST_ID])
    def test_kill_switch_required(self):
        with connect(self.db) as c: c.execute('UPDATE safety_state SET halted=0')
        with self.assertRaises(PermissionError): self.call()
        self.assertFalse(self.calls)

if __name__=='__main__': unittest.main()
