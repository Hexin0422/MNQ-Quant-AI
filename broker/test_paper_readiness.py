"""Deterministic readiness tests, no network, no production databases."""
import json
import tempfile
import unittest
from datetime import timedelta
from pathlib import Path
from broker import paper_readiness as r
from broker import forward_ibkr as f
from broker.test_forward_ibkr import plan, Clock, ENTRY, EXIT
from broker.broker_ledger import connect
from broker.paper_quote import QuoteUnavailable

def ctx(**updates):
    d={'reconciliation':'CONSISTENT','broker_positions':0,'broker_open_orders':0,
       'local_and_original_oms_isolated':True,'strategy_pending_or_active':False,
       'used_signals':[],'usd_funds_verified':True,'equity':'35000','peak':'35000',
       'account_whitelist_verified':True}
    d.update(updates); return d

def quote(now,kind='DELAYED',price='28000'):
    return {'bid':price,'ask':str(r.num(price)+r.num('.25')),'con_id':840227399,
            'contract':'MNQH27.CME','quote_type':kind,'observed_at':f.stamp(now),
            'exchange_timestamp_verified':False}

class TestDecision(unittest.TestCase):
    def setUp(self):
        self.p=plan(); self.now=ENTRY+timedelta(minutes=2)
    def check(self,context=None,q=None,p=None,now=None):
        now=now or self.now
        return r.decision(p or self.p,now,context or ctx(),q or quote(now))
    def test_delayed_and_risk(self):
        d=self.check()
        self.assertIn('DAILY_RISK_BUDGET',d['blockers'])
        self.assertIn('LIVE_QUOTE_UNAVAILABLE',d['blockers'])
        self.assertEqual(d['risk_preview']['daily_risk_budget_usd'],'1050.00')
        self.assertFalse(d['execution_authorized'])
    def test_live_good_risk_stays_locked(self):
        d=self.check(p=dict(self.p,volatility='.01'),q=quote(self.now,'LIVE'))
        self.assertTrue(d['risk_preview']['risk_preview_passed'])
        self.assertNotIn('LIVE_QUOTE_UNAVAILABLE',d['blockers'])
        for x in r.LOCKED: self.assertIn(x,d['blockers'])
        self.assertEqual(d['broker_orders_sent'],0)
    def test_negative(self):
        p=plan(forecast='-.001')
        d=self.check(p=p)
        self.assertEqual(d['risk_preview']['direction'],'SHORT')
        self.assertEqual(d['risk_preview']['indicative_limit_price'],'28000')
    def test_flat(self):
        d=self.check(p=plan(forecast='0'))
        self.assertIn('FLAT_SIGNAL',d['blockers'])
    def test_before(self):
        self.assertIn('BEFORE_ENTRY_WINDOW',self.check(now=ENTRY)['blockers'])
    def test_expired(self):
        self.assertIn('ENTRY_WINDOW_EXPIRED',self.check(now=ENTRY+timedelta(hours=2))['blockers'])
    def test_boundary(self):
        self.assertEqual(r.window(self.p,ENTRY+timedelta(minutes=1)),'IN_WINDOW')
        self.assertEqual(r.window(self.p,ENTRY+timedelta(hours=1)),'IN_WINDOW')
        self.assertEqual(r.window(self.p,ENTRY+timedelta(hours=1,seconds=1)),'EXPIRED')
    def test_stale_rejected(self):
        with self.assertRaises(ValueError): self.check(q=quote(self.now-timedelta(seconds=16)))
    def test_identity(self):
        with self.assertRaises(ValueError): self.check(q=dict(quote(self.now),contract='MNQM27.CME'))
    def test_frozen_rejected(self):
        with self.assertRaises(ValueError): self.check(q=quote(self.now,'FROZEN'))
    def test_not_flat(self):
        self.assertIn('ACCOUNT_NOT_FLAT',self.check(ctx(broker_positions=1))['blockers'])
    def test_unresolved(self):
        self.assertIn('STRATEGY_INTENT_UNRESOLVED',self.check(ctx(strategy_pending_or_active=True))['blockers'])
    def test_isolation(self):
        self.assertIn('OTHER_EXECUTION_NOT_ISOLATED',self.check(ctx(local_and_original_oms_isolated=False))['blockers'])
    def test_used(self):
        self.assertIn('SIGNAL_ALREADY_USED',self.check(ctx(used_signals=[self.p['signal_id']]))['blockers'])
    def test_funds(self):
        self.assertIn('USD_FUNDS_UNVERIFIED',self.check(ctx(usd_funds_verified=False))['blockers'])
    def test_accounting(self):
        d=self.check(ctx(equity=None,peak=None))
        self.assertIsNone(d['risk_preview'])
        self.assertIn('ACCOUNTING_UNVERIFIED_OR_NONPOSITIVE',d['blockers'])
    def test_drawdown(self):
        self.assertIn('DRAWDOWN_LIMIT',self.check(ctx(equity='35000',peak='50000'))['blockers'])
    def test_reconciliation(self):
        self.assertIn('ACCOUNT_RECONCILIATION_BLOCKED',self.check(ctx(reconciliation='BLOCKED_UNKNOWN_SUBMISSION'))['blockers'])

class TestMonitor(unittest.TestCase):
    def setUp(self):
        td=tempfile.TemporaryDirectory(); self.addCleanup(td.cleanup)
        self.root=Path(td.name); self.j=r.Journal(self.root/'readiness.db')
        self.clock=Clock(); self.shadow=f.Journal(self.root/'shadow.db',self.clock)
        self.shadow.initialize(); self.p=plan(); f.enroll(self.shadow,[self.p])
        self.calls=0
    def provider(self,p):
        self.calls+=1
        return r.decision(p,self.clock(),ctx(),quote(self.clock()))
    def cycle(self,probe=False,provider=None):
        return r.run_cycle(self.j,self.shadow,self.root/'run',probe,self.clock,provider or self.provider)
    def status(self):
        return r.status(self.j,self.shadow,self.clock,self.root/'run')
    def test_first_preview_and_idle(self):
        self.cycle(); self.assertEqual(self.calls,1)
        self.clock.t+=timedelta(minutes=2); self.cycle()
        self.assertEqual(self.calls,1); self.assertEqual(len(self.j.rows()),1)
        self.assertEqual(self.status()['scheduler_health'],'OK')
    def test_probe_refresh(self):
        self.cycle(); self.cycle(probe=True)
        self.assertEqual(self.calls,2)
    def test_window_restart(self):
        self.cycle()
        self.clock.t=ENTRY+timedelta(minutes=2); self.cycle()
        self.j=r.Journal(self.j.path)
        self.assertEqual(self.status()['plans'][0]['checks_in_entry_window'],1)
        self.clock.t=ENTRY+timedelta(hours=2); self.cycle()
        self.assertEqual(self.calls,2)
        self.assertEqual(self.status()['plans'][0]['decision_status'],'WINDOW_ENDED_CHECKED')
    def test_no_window_check(self):
        self.cycle(); self.clock.t=ENTRY+timedelta(hours=2); self.cycle()
        self.assertEqual(self.status()['plans'][0]['decision_status'],'WINDOW_ENDED_WITHOUT_CHECK')
    def test_failure_retry(self):
        self.clock.t=ENTRY+timedelta(minutes=2)
        def fail(p): raise TimeoutError()
        self.assertEqual(self.cycle(provider=fail)['outcome'],'CHECK_ERROR')
        self.clock.t+=timedelta(minutes=2); self.cycle()
        self.assertEqual(self.status()['plans'][0]['checks_in_entry_window'],2)
        self.assertEqual(self.status()['scheduler_health'],'OK')
    def test_future_failure_retries(self):
        def fail(p): raise TimeoutError()
        self.cycle(provider=fail)
        self.clock.t+=timedelta(minutes=2); self.cycle()
        self.assertEqual(self.calls,1)
        self.assertEqual(self.status()['scheduler_health'],'OK')
    def test_stale_health(self):
        self.cycle(); self.clock.t+=timedelta(minutes=7)
        self.assertEqual(self.status()['scheduler_health'],'STALE')
    def test_append_only(self):
        self.cycle()
        with self.assertRaises(Exception):
            with connect(self.j.path) as c: c.execute('DELETE FROM readiness_cycles')
    def test_source_locked(self):
        self.cycle()
        with self.assertRaises(RuntimeError): r.aggregate({},self.j.rows(),self.clock())
    def test_error_quote(self):
        self.clock.t=ENTRY+timedelta(minutes=2)
        def fail(p): raise QuoteUnavailable({'reason':'FROZEN','api_codes':[]})
        result=self.cycle(provider=fail)['checks'][0]['result']
        self.assertEqual(result['quote_diagnostic']['reason'],'FROZEN')
        self.assertFalse(result['execution_authorized'])
    def test_no_write_to_shadow(self):
        before=self.shadow.path.read_bytes(); self.cycle()
        self.assertEqual(before,self.shadow.path.read_bytes())
    def test_no_order_flags(self):
        d=self.cycle()
        for item in [d,d['checks'][0]['result'],self.status()]:
            for k,v in r.FLAGS.items(): self.assertEqual(item[k],v)
    def test_config(self):
        cfg=r.launch_config('/fake/venv/bin/python','/fake/MNQ',self.root)
        self.assertEqual(cfg['StartInterval'],120)
        self.assertEqual(cfg['ProgramArguments'][-2:],['broker.paper_readiness','once'])

if __name__=='__main__': unittest.main()
