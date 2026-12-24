"""Offline tests: synthetic quotes only; never opens a network connection."""
import tempfile
import unittest
from pathlib import Path
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from broker.auto_trader import Engine, validated_quote, contract_month
from broker.broker_ledger import digest, connect


class TestAuto(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.path=Path(self.tmp.name)/'test.db'
        self.now=datetime(2026,12,16,22,0,tzinfo=timezone.utc)
        self.entry=self.now+timedelta(hours=1); self.exit=self.entry+timedelta(hours=24)
        self.direction='LONG'; self.bid=Decimal('26000'); self.ask=Decimal('26000.25'); self.kind='DELAYED'; self.vol='0.015'; self.fail=False; self.calls=0
        self.plans=[self.plan(5,self.entry,self.exit)]
        self.engine=self.restart()
        self.engine.enable()

    def plan(self,i,entry,exit_,direction='LONG',vol='0.015'):
        return {'signal_id':digest({'experiment':'MNQ_FORWARD_V2','prediction_id':i,'strategy':'Expanding_Single'}),'prediction_id':i,'entry':entry.isoformat(),'exit':exit_.isoformat(),'registered':(entry-timedelta(days=1)).isoformat(),'direction':direction,'forecast':{'LONG':'0.001','SHORT':'-0.001','FLAT':'0'}[direction],'volatility':vol,'contract':'MNQH27.CME','expiration':'2027-03-19'}

    def quote(self,symbol):
        self.calls+=1
        if self.fail: raise ConnectionError('offline fixture')
        prefix='delayed_' if self.kind.startswith('DELAYED') else ''
        return {'connected':True,'verified_for_execution':False,'market_data_type':self.kind,'contract':'MNQH7','con_id':123,'api_errors':[],'prices':{prefix+'bid':{'price':str(self.bid),'received_at_utc':self.now.isoformat()},prefix+'ask':{'price':str(self.ask),'received_at_utc':self.now.isoformat()}}}

    def restart(self): return Engine(self.path,lambda:self.now,lambda:self.plans,self.quote)
    def enter(self):
        self.now=self.entry+timedelta(minutes=2)
        self.assertEqual(self.engine.cycle(),'LOCAL_OPEN')

    def test_long_round_trip_and_restart(self):
        self.assertEqual(self.engine.cycle(),'NO_ELIGIBLE_ENTRY'); self.assertEqual(self.calls,0)
        self.enter(); self.engine=self.restart()
        self.assertEqual(self.engine.cycle(),'LOCAL_POSITION_MARKED')
        self.now=self.exit+timedelta(seconds=5); self.bid=Decimal('26020.50'); self.ask=Decimal('26020.75')
        self.assertEqual(self.engine.cycle(),'LOCAL_CLOSE_SCHEDULED_EXIT')
        self.assertEqual(self.engine.report()['closed_net_pnl_usd'],'38.00')
        self.assertEqual(self.engine.report()['cash_after_realized_fees_usd'],'35038.00')
        self.assertEqual(self.engine.cycle(),'NO_ELIGIBLE_ENTRY'); self.assertEqual(self.engine.report()['closed_trades'],1)

    def test_short(self):
        self.plans=[self.plan(5,self.entry,self.exit,'SHORT')]; self.enter()
        self.now=self.exit; self.bid=Decimal('25980'); self.ask=Decimal('25980.25'); self.engine.cycle()
        self.assertEqual(self.engine.report()['closed_net_pnl_usd'],'37.00')

    def test_missed_window(self):
        self.now=self.entry+timedelta(minutes=61); self.assertEqual(self.engine.cycle(),'NO_ELIGIBLE_ENTRY'); self.assertEqual(self.calls,0); self.assertEqual(self.engine.report()['processed_signals'],1)

    def test_risk_block(self):
        self.plans=[self.plan(5,self.entry,self.exit,vol='0.08')]; self.now=self.entry+timedelta(minutes=2); self.engine.cycle()
        self.assertIsNone(self.engine.report()['active_local_position']); self.assertEqual(self.engine.report()['processed_signals'],1)

    def test_connection_failure_recovery(self):
        self.enter(); self.now=self.exit; self.fail=True
        with self.assertRaises(ConnectionError): self.engine.cycle()
        self.assertIsNotNone(self.restart().report()['active_local_position']); self.fail=False
        self.assertEqual(self.restart().cycle(),'LOCAL_CLOSE_SCHEDULED_EXIT'); self.assertEqual(self.engine.report()['closed_trades'],1)

    def test_halt_and_close(self):
        self.enter(); self.engine.halt(); self.assertEqual(self.restart().cycle(),'LOCAL_CLOSE_HALT'); self.assertFalse(self.engine.report()['local_entries_enabled'])

    def test_drawdown(self):
        self.enter(); self.bid=Decimal('23000'); self.ask=Decimal('23000.25'); self.assertEqual(self.engine.cycle(),'LOCAL_CLOSE_RISK'); self.assertFalse(self.engine.report()['local_entries_enabled'])
        with self.assertRaises(RuntimeError): self.engine.enable()

    def test_consecutive_intervals(self):
        self.plans.append(self.plan(6,self.exit,self.exit+timedelta(days=1))); self.enter(); self.now=self.exit+timedelta(minutes=2)
        self.assertEqual(self.engine.cycle(),'LOCAL_CLOSE_SCHEDULED_EXIT'); self.assertEqual(self.engine.cycle(),'LOCAL_OPEN'); self.assertEqual(self.engine.report()['active_local_position']['plan']['prediction_id'],6)

    def test_frozen_and_stale(self):
        self.kind='DELAYED_FROZEN'; self.now=self.entry+timedelta(minutes=2)
        with self.assertRaises(ValueError): self.engine.cycle()
        self.kind='DELAYED'; raw=self.quote('MNQH27.CME'); raw['prices']['delayed_bid']['received_at_utc']=(self.now-timedelta(seconds=60)).isoformat()
        with self.assertRaises(ValueError): validated_quote(raw,'MNQH27.CME',self.now)
        self.assertIsNone(self.engine.report()['active_local_position'])

    def test_append_only_and_lock(self):
        with connect(self.path) as c:
            with self.assertRaises(Exception): c.execute('DELETE FROM auto_events')
        with self.engine.lock():
            with self.assertRaises(BlockingIOError): self.restart().cycle()

    def test_contract_month(self): self.assertEqual(contract_month('MNQH27.CME'),'202703')

    def test_default_disabled(self):
        e=Engine(Path(self.tmp.name)/'fresh.db',lambda:self.now,lambda:self.plans,self.quote)
        self.now=self.entry+timedelta(minutes=2); self.assertEqual(e.cycle(),'LOCAL_HALTED'); self.assertEqual(self.calls,0)

    def test_no_broker_orders(self):
        self.enter(); self.assertEqual(self.engine.report()['broker_orders_submitted'],0); self.assertFalse(self.engine.report()['actual_broker_fills'])

if __name__=='__main__': unittest.main(verbosity=2)
