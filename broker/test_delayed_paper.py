"""Offline synthetic callbacks only. Never imports IBAPI or connects to TWS."""
import tempfile
import unittest
from datetime import timedelta
from pathlib import Path
from broker import delayed_paper_core as c
from broker import delayed_paper as d
from broker.test_forward_ibkr import plan, Clock, ENTRY, EXIT
from broker.broker_ledger import connect

ACCOUNT='a'*64
MARGIN={'status':'PreSubmitted','warning':'','commission_currency':'USD','initMarginAfter':6000,
        'maintMarginAfter':5000,'initMarginChange':6000,'estimated_commission':.61}

class Fake:
    def __init__(self,clock):
        self.clock=clock; self.pos={}; self.orders=[]; self.execs=[]; self.completed=[]; self.statuses=[]
        self.fees={}; self.sent=[]; self.calls=0; self.oid=0; self.price='28000'; self.kind='DELAYED'
        self.fail_send=False; self.auto_fill=False; self.margin_ok=True
    def view(self):
        return {'account_ref':ACCOUNT,'positions':dict(self.pos),'open_orders':list(self.orders),
                'executions':list(self.execs),'completed':list(self.completed),'statuses':list(self.statuses),
                'fees':dict(self.fees),'fee_conflicts':set(),'observed_at_utc':c.stamp(self.clock())}
    def verify_account(self): return 'DU_TEST'
    def quote(self,p):
        return {'contract':p['contract'],'con_id':840227399,'quote_type':self.kind,'bid':self.price,
                'ask':str(c.num(self.price)+c.TICK),'observed_at':c.stamp(self.clock()),
                'exchange_timestamp_verified':False}
    def number(self,s): self.oid+=1; return self.oid
    def funds(self): return c.num('1000000')
    def margin(self,j,q,action,price,equity,funds):
        self.calls+=1
        m=dict(MARGIN)
        if not self.margin_ok: m['warning']='rejected'
        d.margin_check(m,equity,funds); return m
    def send(self,j,i):
        assert j.state()['pending']==i['ref']
        self.sent.append(i)
        if self.fail_send: raise ConnectionError('lost acknowledgement')
        self.orders=[self.order(i)]
        if self.auto_fill: self.fill(i)
    def order(self,i):
        return {k:v for k,v in {'order_ref':i['ref'],'account_ref':ACCOUNT,'client_id':c.CLIENT_ID,
                    'order_id':i['order_id'],'permanent_id':100+i['order_id'],'con_id':i['con_id'],
                    'symbol':'MNQ','action':i['action'],'quantity':'1','tif':'DAY',
                    'limit_price':i['limit_price'],'status':'Submitted'}.items()}
    def fill(self,i,fee=True):
        e={'source':'IBKR_API','order_ref':i['ref'],'account_ref':ACCOUNT,'client_id':c.CLIENT_ID,
           'order_id':i['order_id'],'con_id':i['con_id'],'symbol':'MNQ','side':'BOT' if i['action']=='BUY' else 'SLD',
           'execution_id':'synthetic-'+str(i['order_id']),'execution_time':'synthetic',
           'permanent_id':100+i['order_id'],'quantity':'1','cumulative_quantity':'1','price':i['limit_price']}
        self.execs.append(e); self.completed.append(dict(self.order(i),status='Filled'))
        self.pos={str(i['con_id']):'1' if i['action']=='BUY' else '-1'} if i['leg']=='ENTRY' else {}
        self.orders=[]
        if fee: self.fees[e['execution_id']]={'amount':'.61','currency':'USD'}
    def cancel(self,j,i):
        assert j.state()['intents'][i['ref']]['cancel_requested']
        self.zero_cancel(i)
    def zero_cancel(self,i):
        self.orders=[]; self.completed.append(dict(self.order(i),status='Cancelled'))
        self.statuses.append({'client_id':c.CLIENT_ID,'order_id':i['order_id'],'permanent_id':100+i['order_id'],
                              'status':'Cancelled','filled':'0','remaining':'1','average_fill_price':'0','last_fill_price':'0','received_at_utc':c.stamp(self.clock())})

class TestDelayed(unittest.TestCase):
    def setUp(self):
        t=tempfile.TemporaryDirectory(); self.addCleanup(t.cleanup); self.root=Path(t.name)
        self.clock=Clock(); self.j=c.Journal(self.root/'paper.db',self.clock); self.j.init()
        self.p=dict(plan(),volatility='.01')
        self.j.add('PLAN',self.p); self.b=Fake(self.clock)
    def arm(self,scope='ONE_TRADE'):
        d.arm(self.j,self.b,scope,lambda *_:True)
    def due(self):
        self.clock.t=ENTRY+timedelta(minutes=2)
    def entry(self,fee=True):
        self.arm(); self.due()
        self.assertEqual(d.step(self.j,self.b),'ENTRY_SUBMISSION_ATTEMPTED')
        self.b.fill(self.b.sent[-1],fee)
        self.assertEqual(d.step(self.j,self.b),'FILL')
    def exit(self,fee=True):
        self.clock.t=EXIT+timedelta(minutes=1); self.b.price='28010'
        self.assertEqual(d.step(self.j,self.b),'EXIT_SUBMISSION_ATTEMPTED')
        self.b.fill(self.b.sent[-1],fee)
        self.assertEqual(d.step(self.j,self.b),'FILL')
    def test_default_disarmed(self):
        self.due(); self.assertEqual(d.step(self.j,self.b),'DISARMED')
        self.assertFalse(self.b.sent)
    def test_first_roundtrip(self):
        self.entry(); self.exit(); a=c.ledger(self.j.state())
        self.assertEqual(a['closed_trades'],1); self.assertTrue(a['fees_verified'])
        self.assertEqual(c.num(a['net_pnl_usd']),c.num('14.28'))
        self.assertEqual(d.step(self.j,self.b),'ENTRIES_DISABLED_OR_SCOPE_EXHAUSTED')
    def test_continuous_requires_verified_first(self):
        with self.assertRaises(RuntimeError): self.arm('CONTINUOUS')
        self.entry(); self.exit(); self.arm('CONTINUOUS')
        self.assertTrue(c.allowed_entry(self.j.state(),self.clock()))
    def test_failed_attestation(self):
        with self.assertRaises(PermissionError): d.arm(self.j,self.b,'ONE_TRADE',lambda *_:False)
        self.assertIsNone(self.j.state()['authorization'])
    def test_risk_block(self):
        # Seed a second independent journal with high volatility.
        self.j=c.Journal(self.root/'risk.db',self.clock); self.j.init()
        self.j.add('PLAN',dict(self.p,volatility='.02'))
        self.arm(); self.due(); out=d.step(self.j,self.b)
        self.assertIn('DAILY_RISK_BUDGET',out); self.assertEqual(self.b.calls,0); self.assertFalse(self.b.sent)
    def test_future(self):
        self.arm(); self.assertEqual(d.step(self.j,self.b),'NO_ELIGIBLE_ENTRY')
        self.assertFalse(self.b.sent)
    def test_frozen(self):
        self.arm(); self.due(); self.b.kind='FROZEN'
        with self.assertRaises(ValueError): d.step(self.j,self.b)
        self.assertFalse(self.b.sent)
    def test_margin_rejected(self):
        self.arm(); self.due(); self.b.margin_ok=False
        with self.assertRaises(RuntimeError): d.step(self.j,self.b)
        self.assertFalse(self.b.sent); self.assertIsNone(self.j.state()['pending'])
    def test_unknown_ack_no_repeat(self):
        self.arm(); self.due(); self.b.fail_send=True
        with self.assertRaises(ConnectionError): d.step(self.j,self.b)
        self.j=c.Journal(self.j.path,self.clock)
        self.assertEqual(d.step(self.j,self.b),'SUBMISSION_UNKNOWN_NO_RETRY')
        self.assertEqual(len(self.b.sent),1)
    def test_restart_verified_fill(self):
        self.arm(); self.due(); d.step(self.j,self.b)
        self.b.fill(self.b.sent[-1]); self.j=c.Journal(self.j.path,self.clock)
        self.assertEqual(d.step(self.j,self.b),'FILL')
        self.assertEqual(d.step(self.j,self.b),'HOLDING_OWNED_PAPER_POSITION')
        self.exit(); self.assertEqual(c.ledger(self.j.state())['closed_trades'],1)
    def test_pending_working(self):
        self.arm(); self.due(); d.step(self.j,self.b)
        self.assertEqual(d.step(self.j,self.b),'WORKING'); self.assertEqual(len(self.b.sent),1)
    def test_cancelled_entry_no_repeat(self):
        self.arm(); self.due(); d.step(self.j,self.b)
        self.b.zero_cancel(self.b.sent[-1])
        self.assertEqual(d.step(self.j,self.b),'CANCELLED')
        self.assertEqual(d.step(self.j,self.b),'ENTRIES_DISABLED_OR_SCOPE_EXHAUSTED')
    def test_cancelled_exit_retry(self):
        self.entry(); self.clock.t=EXIT+timedelta(minutes=1); d.step(self.j,self.b)
        self.b.zero_cancel(self.b.sent[-1]); self.assertEqual(d.step(self.j,self.b),'CANCELLED')
        self.assertEqual(d.step(self.j,self.b),'EXIT_SUBMISSION_ATTEMPTED')
        self.assertEqual(self.b.sent[-1]['attempt'],2)
    def test_cancel_missing_status_no_retry(self):
        self.entry(); self.clock.t=EXIT+timedelta(minutes=1); d.step(self.j,self.b)
        self.b.zero_cancel(self.b.sent[-1]); self.b.statuses.clear()
        self.assertEqual(d.step(self.j,self.b),'SUBMISSION_UNKNOWN_NO_RETRY')
        self.assertEqual(len(self.b.sent),2)
    def test_stale_cancel_status_no_retry(self):
        self.entry(); self.clock.t=EXIT+timedelta(minutes=1); d.step(self.j,self.b)
        self.b.zero_cancel(self.b.sent[-1]); self.clock.t+=timedelta(minutes=3)
        self.assertEqual(d.step(self.j,self.b),'SUBMISSION_UNKNOWN_NO_RETRY')
        self.assertEqual(len(self.b.sent),2)
    def test_exit_attempt_limit(self):
        self.entry(); self.clock.t=EXIT+timedelta(minutes=1)
        for _ in range(c.MAX_EXIT_ATTEMPTS):
            self.assertEqual(d.step(self.j,self.b),'EXIT_SUBMISSION_ATTEMPTED')
            self.b.zero_cancel(self.b.sent[-1]); self.assertEqual(d.step(self.j,self.b),'CANCELLED')
        self.assertEqual(d.step(self.j,self.b),'EXIT_ATTEMPTS_EXHAUSTED_MANUAL_REVIEW')
    def test_pause_owned_exit(self):
        self.entry(); self.j.add('PAUSE',{'reason':'test'})
        self.assertEqual(d.step(self.j,self.b),'EXIT_SUBMISSION_ATTEMPTED')
        self.assertEqual(self.b.sent[-1]['exit_reason'],'PAUSED')
    def test_missing_fees_does_not_block_exit(self):
        self.entry(fee=False); self.exit(fee=False)
        self.assertFalse(c.ledger(self.j.state())['fees_verified'])
        self.assertIsNone(c.ledger(self.j.state())['net_pnl_usd'])
        with self.assertRaises(RuntimeError): self.arm('CONTINUOUS')
    def test_late_fees(self):
        self.entry(fee=False); self.exit(fee=False)
        for e in self.b.execs: self.b.fees[e['execution_id']]={'amount':'.61','currency':'USD'}
        d.step(self.j,self.b); self.assertTrue(c.ledger(self.j.state())['fees_verified'])
    def test_unexpected_position(self):
        self.arm(); self.due(); self.b.pos={'840227399':'1'}
        with self.assertRaises(RuntimeError): d.step(self.j,self.b)
        self.assertFalse(self.b.sent)
    def test_wrong_fill(self):
        self.arm(); self.due(); d.step(self.j,self.b); self.b.fill(self.b.sent[-1])
        self.b.execs[0]['con_id']=123
        with self.assertRaises(RuntimeError): d.step(self.j,self.b)
        self.assertIsNotNone(self.j.state()['pending'])
    def test_short(self):
        self.j=c.Journal(self.root/'short.db',self.clock); self.j.init()
        self.j.add('PLAN',dict(plan(forecast='-.001'),volatility='.01'))
        self.arm(); self.due(); d.step(self.j,self.b)
        self.assertEqual(self.b.sent[-1]['action'],'SELL'); self.b.fill(self.b.sent[-1]); d.step(self.j,self.b)
        self.exit(); self.assertEqual(self.b.sent[-1]['action'],'BUY')
    def test_append_only(self):
        with self.assertRaises(Exception):
            with connect(self.j.path) as conn: conn.execute('DELETE FROM dp_events')
    def test_expiry(self):
        self.arm(); self.clock.t+=timedelta(days=8)
        self.assertFalse(c.allowed_entry(self.j.state(),self.clock()))
    def test_fee_conflict(self):
        self.entry(); self.b.fees[self.b.execs[0]['execution_id']]['amount']='9'
        self.assertEqual(d.step(self.j,self.b),'EXIT_SUBMISSION_ATTEMPTED')
        self.assertFalse(self.j.state()['entries_enabled'])
    def test_unowned_execution(self):
        self.arm(); self.due()
        self.b.execs.append({'execution_id':'alien','account_ref':ACCOUNT,'order_ref':'external'})
        with self.assertRaises(RuntimeError): d.step(self.j,self.b)
    def test_no_retroactive_plan(self):
        self.due()
        with self.assertRaises(ValueError): self.j.add('PLAN',dict(plan(i=22),volatility='.01'))

if __name__=='__main__': unittest.main()
