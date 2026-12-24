import json
import tempfile
import unittest
from pathlib import Path
from datetime import datetime, timezone, timedelta
from broker.auto_supervisor import cycle, status, supervisor_lock, launch_config, load_heartbeat
from broker.auto_trader import Engine
from broker.broker_ledger import digest


class TestSupervisor(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.path=Path(self.tmp.name)/'local.db'; self.run=Path(self.tmp.name)/'run'
        self.now=datetime(2026,12,16,22,tzinfo=timezone.utc); self.entry=self.now+timedelta(hours=1); self.exit=self.entry+timedelta(hours=24)
        self.refreshed=0; self.fail=False; self.quote_fail=False
        self.plan={'prediction_id':5,'signal_id':digest({'experiment':'MNQ_FORWARD_V2','prediction_id':5,'strategy':'Expanding_Single'}),'entry':self.entry.isoformat(),'exit':self.exit.isoformat(),'registered':(self.now-timedelta(hours=1)).isoformat(),'forecast':'0.001','direction':'LONG','volatility':'0.015','contract':'MNQH27.CME','expiration':'2027-03-19'}
        self.engine=self.restart()
    def clock(self): return self.now
    def restart(self): return Engine(self.path,self.clock,lambda:[self.plan],self.quote)
    def quote(self,symbol):
        if self.quote_fail: raise ConnectionError('fixture')
        return {'connected':True,'verified_for_execution':False,'market_data_type':'DELAYED','contract':'MNQH7','con_id':123,'api_errors':[],'prices':{'delayed_bid':{'price':'26000','received_at_utc':self.now.isoformat()},'delayed_ask':{'price':'26000.25','received_at_utc':self.now.isoformat()}}}
    def refresh(self):
        self.refreshed+=1
        if self.fail: raise RuntimeError('fixture')
    def tick(self): return cycle(self.engine,self.run,self.clock,self.refresh)
    def enter(self):
        self.engine.enable(); self.now=self.entry+timedelta(minutes=2)
        self.assertEqual(self.tick()['outcome'],'LOCAL_OPEN')
    def test_default_halted_and_no_refresh(self):
        self.assertEqual(self.tick()['outcome'],'LOCAL_HALTED'); self.assertEqual(self.refreshed,0)
    def test_refresh_throttled_and_persisted(self):
        self.engine.enable(); self.tick(); self.engine=self.restart(); self.tick(); self.assertEqual(self.refreshed,1)
        self.now+=timedelta(seconds=301); self.tick(); self.assertEqual(self.refreshed,2)
    def test_refresh_failure_blocks_entry(self):
        self.engine.enable(); self.now=self.entry+timedelta(minutes=2); self.fail=True
        self.assertEqual(self.tick()['outcome'],'BLOCKED'); self.assertIsNone(self.engine.report()['active_local_position'])
        self.fail=False; self.assertEqual(self.tick()['outcome'],'LOCAL_OPEN')
    def test_exit_prioritized_on_refresh_failure(self):
        self.enter(); self.fail=True; self.now=self.exit; self.engine=self.restart()
        self.assertEqual(self.tick()['outcome'],'LOCAL_CLOSE_SCHEDULED_EXIT'); self.assertEqual(self.refreshed,1)
    def test_outage_retry_and_health(self):
        self.enter(); self.now=self.exit; self.quote_fail=True
        self.assertEqual(self.tick()['outcome'],'BLOCKED'); self.assertEqual(self.tick()['consecutive_blocked_cycles'],2)
        self.assertEqual(status(self.run,self.path,self.clock)['health'],'BLOCKED')
        self.now+=timedelta(seconds=241); self.assertEqual(status(self.run,self.path,self.clock)['health'],'STALE_HEARTBEAT')
        self.quote_fail=False; self.engine=self.restart(); self.assertEqual(self.tick()['outcome'],'LOCAL_CLOSE_SCHEDULED_EXIT')
        self.assertEqual(self.tick()['consecutive_blocked_cycles'],0)
    def test_halt_closes_position_without_refresh(self):
        self.enter(); self.engine.halt(); self.fail=True
        self.assertEqual(self.tick()['outcome'],'LOCAL_CLOSE_HALT')
    def test_status_read_only_and_isolated(self):
        self.enter(); r=status(self.run,self.path,self.clock); self.assertFalse(r['actual_broker_fills']); self.assertFalse(r['broker_order_submission_enabled'])
        self.assertEqual(r['local_ledger']['recent_events'][0]['event'],'OPEN')
        missing=self.path.parent/'missing.db'; self.assertIsNone(status(self.run,missing,self.clock)['local_ledger']); self.assertFalse(missing.exists())
        json.dumps(r,allow_nan=False)
    def test_process_lock_and_launch_config(self):
        with supervisor_lock(self.run):
            with self.assertRaises(BlockingIOError): self.tick()
        c=launch_config('/tmp/venv/bin/python','/tmp/project',self.run)
        self.assertEqual(c['ProgramArguments'][-1],'once'); self.assertEqual(c['StartInterval'],60)
        self.assertNotIn('KeepAlive',c)

if __name__=='__main__': unittest.main()
