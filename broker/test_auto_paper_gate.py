import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone, timedelta
from pathlib import Path
from decimal import Decimal
from broker.broker_ledger import digest, connect
from broker.auto_paper_gate import evaluate, IntentJournal

NOW=datetime(2026,12,16,23,5,tzinfo=timezone.utc)

def plan(i=5,vol='0.025769030222418197',direction='LONG'):
    return {'prediction_id':i,'signal_id':digest({'experiment':'MNQ_FORWARD_V2','prediction_id':i,'strategy':'Expanding_Single'}),
        'entry':(NOW-timedelta(minutes=5)).isoformat(),'exit':(NOW+timedelta(hours=24)).isoformat(),
        'registered':(NOW-timedelta(days=1)).isoformat(),'direction':direction,
        'forecast':{'LONG':'0.001','SHORT':'-0.001','FLAT':'0'}[direction], 'volatility':vol,
        'contract':'MNQH27.CME','expiration':'2027-03-19'}

def quote(kind='DELAYED'):
    return {'bid':'26299.25','ask':'26299.75','contract':'MNQH27.CME','con_id':840227399,'quote_type':kind,'observed_at':NOW.isoformat()}

def intent(i=5,leg='ENTRY',action='BUY',order_id=1):
    return {'signal_id':plan(i)['signal_id'],'leg':leg,'account_ref':'a'*64,'con_id':840227399,'action':action,'quantity':1,'limit_price':'26299.75','client_id':65,'order_id':order_id}

def fill(ref,p,exec_id='sim-1'):
    return {'source':'SYNTHETIC','execution_id':exec_id,'order_ref':ref,'account_ref':p['account_ref'],'con_id':p['con_id'],'client_id':p['client_id'],'order_id':p['order_id'],'side':'BOT' if p['action']=='BUY' else 'SLD','quantity':'1','cumulative_quantity':'1','price':'26299.75','permanent_id':100+p['order_id']}

class TestPreflight(unittest.TestCase):
    def test_actual_risk(self):
        a=evaluate(plan(),quote(),now=NOW)
        self.assertEqual(Decimal(a['estimated_daily_risk_usd']),Decimal('1355.43810518408595310150'))
        self.assertIn('DAILY_RISK_BUDGET',a['blockers']); self.assertIn('LIVE_QUOTE_UNAVAILABLE',a['blockers']); self.assertFalse(a['risk_preview_passed'])
        self.assertFalse(a['execution_authorized'])
    def test_good_risk_still_locked(self):
        a=evaluate(plan(vol='0.01'),quote('LIVE'),now=NOW)
        self.assertTrue(a['risk_preview_passed']); self.assertEqual(a['blockers'],['TRANSPORT_NOT_AUTHORIZED'])
    def test_future_window(self):
        p=plan(); p['entry']=(NOW+timedelta(minutes=5)).isoformat()
        self.assertIn('BEFORE_ENTRY_WINDOW',evaluate(p,quote(),now=NOW)['blockers'])
    def test_stale_quote(self):
        with self.assertRaises(ValueError): evaluate(plan(),quote(),now=NOW+timedelta(seconds=16))
    def test_short(self):
        a=evaluate(plan(direction='SHORT'),quote(),now=NOW)
        self.assertEqual(a['indicative_limit_price'],'26299.25')
        self.assertEqual(a['notional_usd'],'52599.50')

class TestJournal(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.path=Path(self.tmp.name)/'test.db'; self.j=IntentJournal(self.path)
    def tearDown(self): self.tmp.cleanup()
    def test_duplicate_reservation(self):
        p=intent(); ref,created=self.j.reserve(p); self.assertTrue(created); self.assertEqual(self.j.reserve(p),(ref,False))
        with self.assertRaises(RuntimeError): self.j.reserve({**p,'limit_price':'26300.00'})
    def test_concurrent_claim(self):
        ref,_=self.j.reserve(intent())
        with ThreadPoolExecutor(max_workers=6) as ex: results=list(ex.map(lambda _:self.j.claim(ref),range(12)))
        self.assertEqual(sum(x is not None for x in results),1)
    def test_lost_ack_restart(self):
        ref,_=self.j.reserve(intent()); calls=[]
        def send(*args): calls.append(args); raise ConnectionError('synthetic lost acknowledgement')
        with self.assertRaises(ConnectionError): self.j.simulate_send(ref,send)
        restarted=IntentJournal(self.path); self.assertEqual(restarted.status(ref),'SUBMISSION_UNKNOWN'); self.assertFalse(restarted.simulate_send(ref,send)); self.assertEqual(len(calls),1)
        with self.assertRaises(RuntimeError): restarted.reserve(intent(6,order_id=2))
    def test_roundtrip(self):
        p=intent(); ref,_=self.j.reserve(p); self.j.claim(ref); f=fill(ref,p)
        self.assertTrue(self.j.reconcile_fill(ref,f,1,[])); self.assertFalse(self.j.reconcile_fill(ref,f,1,[]))
        p2=intent(leg='EXIT',action='SELL',order_id=2); r2,_=self.j.reserve(p2); self.j.claim(r2)
        self.assertTrue(self.j.reconcile_fill(r2,fill(r2,p2,'sim-2'),0,[]))
        self.assertTrue(self.j.reserve(intent(6,order_id=3))[1])
    def test_wrong_fill(self):
        p=intent(); r,_=self.j.reserve(p); self.j.claim(r); f=fill(r,p)
        for wrong in ({**f,'account_ref':'b'*64},{**f,'price':'26300.00'},{**f,'quantity':'2'},{**f,'order_id':9}):
            with self.assertRaises(RuntimeError): self.j.reconcile_fill(r,wrong,1,[])
        with self.assertRaises(RuntimeError): self.j.reconcile_fill(r,f,0,[])
        with self.assertRaises(RuntimeError): self.j.reconcile_fill(r,f,1,['unresolved'])
        self.assertEqual(self.j.status(r),'SUBMISSION_UNKNOWN')
    def test_exit_requires_owned_position(self):
        with self.assertRaises(RuntimeError): self.j.reserve(intent(leg='EXIT',action='SELL',order_id=2))
        p=intent(); r,_=self.j.reserve(p); self.j.claim(r); self.j.reconcile_fill(r,fill(r,p),1,[])
        with self.assertRaises(RuntimeError): self.j.reserve(intent(leg='EXIT',action='BUY',order_id=2))
    def test_append_only(self):
        r,_=self.j.reserve(intent())
        with self.assertRaises(Exception):
            with connect(self.path) as c: c.execute('DELETE FROM paper_intents WHERE ref=?',(r,))

if __name__=='__main__': unittest.main()
