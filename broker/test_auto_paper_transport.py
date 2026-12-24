import tempfile
import unittest
from pathlib import Path
from decimal import Decimal
from broker.auto_paper_transport import (approved, ARM_REASON, entry_blockers,
    accounting, margin_check, save_plan, load_plan, claim_and_send,
    TRANSPORT_RELEASED, arm)
from broker.auto_paper_gate import IntentJournal
from broker.test_auto_paper_gate import plan, quote, intent, NOW
from broker.broker_ledger import connect

class TestTransport(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.db=Path(self.tmp.name)/'test.db'; self.j=IntentJournal(self.db)
    def tearDown(self): self.tmp.cleanup()
    def test_release_locked(self):
        self.assertFalse(TRANSPORT_RELEASED)
        with self.assertRaises(PermissionError): arm()
    def test_stop_and_explicit_authorization(self):
        good={'halted':0,'reason':ARM_REASON,'account_ref':'a'*64}
        self.assertTrue(approved(good,'a'*64))
        self.assertFalse(approved({**good,'halted':1},'a'*64))
        self.assertFalse(approved({**good,'reason':'Risk preview enabled; orders disabled'},'a'*64))
        self.assertFalse(approved(good,'b'*64))
    def test_real_risk_and_delayed_block(self):
        self.assertEqual(set(entry_blockers(plan(),quote(),35000,35000,NOW)),{'DAILY_RISK_BUDGET','LIVE_QUOTE_UNAVAILABLE'})
    def test_live_eligible_entry(self):
        self.assertEqual(entry_blockers(plan(vol='0.01'),quote('LIVE'),35000,35000,NOW),[])
    def test_fees_and_equity(self):
        a,eq,peak=accounting([],{}); self.assertEqual(eq,Decimal('35000')); self.assertEqual(peak,eq)
    def test_margin(self):
        m={'status':'PreSubmitted','warning':'','commission_currency':'USD','initMarginAfter':6000,'maintMarginAfter':5000,'initMarginChange':6000,'estimated_commission':0.61}
        margin_check(m,Decimal('35000'),Decimal('1000000'))
        for change in ({'warning':'Insufficient funds'},{'initMarginAfter':36000},{'commission_currency':'EUR'},{'estimated_commission':None},{'initMarginChange':2000000}):
            with self.assertRaises(Exception): margin_check({**m,**change},Decimal('35000'),Decimal('1000000'))
    def test_durable_plan(self):
        p=plan(); save_plan(p,self.db); save_plan(p,self.db); self.assertEqual(load_plan(p['signal_id'],self.db),p)
        with self.assertRaises(RuntimeError): save_plan({**p,'volatility':'0.01'},self.db)
        with self.assertRaises(Exception):
            with connect(self.db) as c: c.execute('DELETE FROM transport_plans')
    def test_check_before_reservation(self):
        def stop(): raise PermissionError('stop')
        with self.assertRaises(PermissionError): claim_and_send(self.j,intent(),stop,lambda *_:self.fail('sent'))
        with connect(self.db) as c: self.assertEqual(c.execute('SELECT COUNT(*) FROM paper_intents').fetchone()[0],0)
    def test_claim_before_send_and_no_repeat(self):
        calls=[]
        def send(ref,p):
            self.assertEqual(self.j.status(ref),'SUBMISSION_UNKNOWN'); calls.append(ref)
        ref=claim_and_send(self.j,intent(),lambda:None,send)
        with self.assertRaises(RuntimeError): claim_and_send(self.j,intent(),lambda:None,send)
        self.assertEqual(calls,[ref])
    def test_stop_between_claim_and_send(self):
        calls=[]
        def check():
            calls.append(1)
            if len(calls)>1: raise PermissionError('halted')
        with self.assertRaises(PermissionError): claim_and_send(self.j,intent(),check,lambda *_:self.fail('sent'))
        with connect(self.db) as c: ref=c.execute('SELECT ref FROM paper_intents').fetchone()[0]
        self.assertEqual(self.j.status(ref),'SUBMISSION_UNKNOWN')
    def test_lost_ack_no_retry(self):
        def send(*_): raise ConnectionError('lost acknowledgement')
        with self.assertRaises(ConnectionError): claim_and_send(self.j,intent(),lambda:None,send)
        with self.assertRaises(RuntimeError): claim_and_send(self.j,intent(),lambda:None,lambda *_:self.fail('sent twice'))

if __name__=='__main__': unittest.main()
