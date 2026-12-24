"""Offline only: synthetic captured-bar fixtures; no account, SDK or orders."""
import tempfile
import unittest
from pathlib import Path
from datetime import timedelta
from broker import strategy_rehearsal as r
from broker import forward_ibkr as f
from broker.test_forward_ibkr import plan, Clock, ENTRY, EXIT, DETAILS, row
from broker.broker_ledger import connect

class TestRehearsal(unittest.TestCase):
    def setUp(self):
        t=tempfile.TemporaryDirectory(); self.addCleanup(t.cleanup)
        self.root=Path(t.name); self.clock=Clock()
        self.s=f.Journal(self.root/'source.db',self.clock); self.s.initialize()
        self.j=r.Journal(self.root/'rehearsal.db',self.clock); self.j.init()
        self.p=dict(plan(),volatility='.01')
    def enroll(self,*plans):
        f.enroll(self.s,list(plans or [self.p]))
        r.enroll(self.j,self.s.state()[1])
    def source_bar(self,target,price='28000'):
        return f.exact_evidence([row(target,price)],DETAILS,'MNQH27.CME',target,self.clock(),self.clock(),'2027-03-19')
    def capture(self,p,leg,price='28000'):
        target=f.ts(p['entry' if leg=='ENTRY' else 'exit'])
        self.clock.t=target+timedelta(minutes=16)
        self.s.add(leg+'_CAPTURED',p['signal_id'],self.source_bar(target,price))
    def advance(self): r.advance(self.j,self.s.state()[1])
    def report(self): return r.report(self.j)
    def start(self,p=None,price='28000'):
        p=p or self.p; self.enroll(p); self.capture(p,'ENTRY',price); self.advance()
    def test_no_retroactive_enrollment(self):
        f.enroll(self.s,[self.p]); self.clock.t=ENTRY+timedelta(seconds=1)
        r.enroll(self.j,self.s.state()[1])
        self.assertEqual(self.report()['enrolled_predictions'],0)
    def test_waiting(self):
        self.enroll(); self.advance()
        self.assertEqual(self.report()['counts'],{'WAITING_FOR_ENTRY':1})
        self.assertIsNone(self.report()['closed_return_pct'])
    def test_long_roundtrip(self):
        self.start(); self.assertTrue(self.report()['active_proxy_position'])
        self.capture(self.p,'EXIT','28010'); self.advance()
        d=self.report(); self.assertEqual(d['closed_proxy_trades'],1)
        self.assertEqual(r.num(d['net_closed_proxy_pnl_usd']),r.num('16.5'))
        self.assertEqual(r.num(d['closed_equity_usd']),r.num('35016.5'))
        self.assertFalse(d['actual_broker_fills'])
    def test_short_roundtrip(self):
        p=dict(plan(forecast='-.001'),volatility='.01')
        self.start(p); self.capture(p,'EXIT','27990'); self.advance()
        self.assertEqual(r.num(self.report()['net_closed_proxy_pnl_usd']),r.num('16.5'))
    def test_no_double_count_restart(self):
        self.start(); self.capture(self.p,'EXIT','28010'); self.advance()
        self.j=r.Journal(self.j.path,self.clock); self.advance(); self.enroll(self.p)
        self.assertEqual(self.report()['closed_proxy_trades'],1)
    def test_risk_limit(self):
        p=dict(self.p,volatility='.019658881563873024')
        self.start(p,'28116.75'); d=self.report()
        self.assertEqual(d['plans'][0]['skip_reason'],'RISK_BLOCK')
        self.assertIn('DAILY_RISK_BUDGET',d['plans'][0]['risk']['blockers'])
        self.assertEqual(d['closed_proxy_trades'],0)
    def test_flat(self):
        p=plan(forecast='0'); self.enroll(p)
        self.clock.t=ENTRY; self.advance()
        self.assertEqual(self.report()['plans'][0]['skip_reason'],'FLAT_SIGNAL')
    def test_entry_missed(self):
        self.enroll(); self.clock.t=ENTRY+f.ENTRY_WINDOW+timedelta(seconds=1)
        f.due(self.s,lambda *_:self.fail('expired query'))
        self.advance()
        self.assertEqual(self.report()['plans'][0]['skip_reason'],'SOURCE_ENTRY_MISSED')
    def test_exit_missed_halts(self):
        self.start(); self.clock.t=EXIT+f.EXIT_WINDOW+timedelta(seconds=1)
        f.due(self.s,lambda *_:self.fail('expired query')); self.advance()
        d=self.report(); self.assertTrue(d['halted_unresolved_exit']); self.assertTrue(d['active_proxy_position'])
        self.assertEqual(d['closed_proxy_trades'],0); self.assertIsNone(d['unrealized_pnl_usd'])
    def test_overlap_skip(self):
        p2=dict(plan(i=12,entry=ENTRY+timedelta(hours=1),exit_=EXIT+timedelta(hours=1)),volatility='.01')
        self.enroll(self.p,p2); self.capture(self.p,'ENTRY'); self.advance()
        self.capture(p2,'ENTRY'); self.advance()
        self.assertEqual(self.report()['plans'][1]['skip_reason'],'OVERLAPPING_POSITION')
    def test_adjacent_exit_first(self):
        p2=dict(plan(i=12,entry=EXIT,exit_=EXIT+timedelta(days=1)),volatility='.01')
        self.enroll(self.p,p2); self.capture(self.p,'ENTRY'); self.advance()
        self.capture(p2,'ENTRY','28010'); self.advance()
        self.assertEqual(self.report()['plans'][1]['status'],'WAITING_FOR_ENTRY')
        self.capture(self.p,'EXIT','28010'); self.advance()
        d=self.report(); self.assertEqual(d['closed_proxy_trades'],1)
        self.assertEqual(d['plans'][1]['status'],'HOLDING_PROXY_POSITION')
        self.assertEqual(r.num(d['plans'][1]['risk']['strategy_closed_equity_usd']),r.num('35016.5'))
    def test_pre_enroll_only_new(self):
        self.start(); self.capture(self.p,'EXIT','28010'); self.advance()
        self.assertEqual(self.report()['enrolled_predictions'],1)
    def test_loss(self):
        self.start(); self.capture(self.p,'EXIT','27990'); self.advance()
        d=self.report(); self.assertEqual(r.num(d['net_closed_proxy_pnl_usd']),r.num('-23.5'))
        self.assertGreater(r.num(d['max_closed_equity_drawdown_pct']),0)
    def test_does_not_use_future_exit(self):
        self.enroll(); self.capture(self.p,'ENTRY'); self.capture(self.p,'EXIT','28999')
        self.advance()
        d=self.report()
        self.assertEqual(d['closed_proxy_trades'],1)
        self.assertEqual(r.num(d['plans'][0]['risk']['strategy_closed_equity_usd']),r.CAPITAL)
    def test_tampering_source(self):
        self.start(); _,source=self.s.state()
        source[self.p['signal_id']]['entry']['ohlcv']['open']='28000.25'
        with self.assertRaises(RuntimeError): r.advance(self.j,source)
    def test_append_only(self):
        self.enroll()
        with self.assertRaises(Exception):
            with connect(self.j.path) as c: c.execute('DELETE FROM rehearsal_events')
    def test_no_write_to_original(self):
        self.enroll(); before=self.s.path.read_bytes(); self.advance()
        self.assertEqual(before,self.s.path.read_bytes())
    def test_idempotent_init(self):
        self.enroll(); self.j.init()
        self.assertEqual(self.report()['enrolled_predictions'],1)
    def test_flags(self):
        d=self.report()
        for k,v in r.FLAGS.items(): self.assertEqual(d[k],v)
    def test_scheduler(self):
        self.enroll(); h=r.cycle(self.j,self.s,self.root/'run')
        self.assertEqual(h['outcome'],'OK')
        self.assertEqual(r.status(self.j,self.root/'run')['scheduler_health'],'OK')
        self.clock.t+=timedelta(minutes=7)
        self.assertEqual(r.status(self.j,self.root/'run')['scheduler_health'],'STALE')
    def test_min_equity_and_drawdown(self):
        self.capture_after_enroll()
        _,src=self.s.state(); e=src[self.p['signal_id']]['entry']
        a=r.risk(self.p,e,r.num('35000'),r.num('50000'))
        self.assertIn('CLOSED_EQUITY_DRAWDOWN_LIMIT',a['blockers'])
        a=r.risk(self.p,e,r.num('4000'),r.num('35000'))
        self.assertIn('MIN_EQUITY',a['blockers'])
    def capture_after_enroll(self):
        self.enroll(); self.capture(self.p,'ENTRY')

if __name__=='__main__': unittest.main()
