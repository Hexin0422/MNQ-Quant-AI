import tempfile
import unittest
from pathlib import Path
from broker.auto_paper_gate import IntentJournal
from broker.auto_paper_recovery import history, classify, summarize, archive_fees, load_fees
from broker.test_auto_paper_gate import intent, fill, NOW

ACCOUNT='a'*64

def snapshot(quantity=0, orders=None):
    return {'timestamp_utc':NOW.isoformat(),'requested_mode':'PAPER','connected':True,
        'positions_verified':True,'open_orders_verified':True,'order_submission_enabled':False,
        'positions':[] if not quantity else [{'con_id':840227399,'symbol':'MNQ','security_type':'FUT','currency':'USD','quantity':str(quantity)}],
        'open_orders':[] if orders is None else orders}

class TestRecovery(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.path=Path(self.tmp.name)/'intent.db'; self.fee=Path(self.tmp.name)/'fees.db'; self.j=IntentJournal(self.path)
    def tearDown(self): self.tmp.cleanup()
    def classify(self,s=None,executions=None,completed=None):
        return classify(history(self.path),ACCOUNT,s or snapshot(),executions or [],completed or [],NOW,source='SYNTHETIC')
    def add(self,p,price=None,qty=1):
        ref,_=self.j.reserve(p); self.j.claim(ref); f=fill(ref,p,'sim-'+str(p['order_id']))
        if price is not None: f['price']=price
        self.j.reconcile_fill(ref,f,qty,[]); return f
    def test_empty_and_foreign_position(self):
        self.assertEqual(self.classify()['status'],'CONSISTENT')
        self.assertEqual(self.classify(snapshot(1))['status'],'BLOCKED_UNEXPECTED_BROKER_STATE')
    def test_lost_ack_recovery(self):
        p=intent(); r,_=self.j.reserve(p); self.j.claim(r)
        self.j=IntentJournal(self.path)
        self.assertEqual(self.classify()['status'],'BLOCKED_UNKNOWN_SUBMISSION')
        self.assertFalse(self.classify()['resubmit_allowed'])
        f=fill(r,p)
        self.assertEqual(self.classify(snapshot(1),[f,f])['status'],'VERIFIED_FILL_RECOVERABLE')
        self.assertEqual(self.j.status(r),'SUBMISSION_UNKNOWN') # audit never changes journal
        self.assertEqual(self.classify(snapshot(),[f])['status'],'BLOCKED_FILL_POSITION_MISMATCH')
    def test_cancel_without_execution_not_retried(self):
        p=intent(); r,_=self.j.reserve(p); self.j.claim(r)
        self.assertEqual(self.classify(completed=[{'order_ref':r,'account_ref':ACCOUNT,'status':'Cancelled'}])['status'],'BLOCKED_COMPLETED_WITHOUT_FILL')
    def test_open_order_blocks(self):
        p=intent(); r,_=self.j.reserve(p); self.j.claim(r)
        self.assertEqual(self.classify(snapshot(0,[{'order_id':p['order_id']}]))['status'],'BLOCKED_OPEN_ORDER_REVIEW')
    def test_wrong_account(self):
        p=intent(); r,_=self.j.reserve(p); self.j.claim(r)
        with self.assertRaises(RuntimeError): self.classify(snapshot(1),[{**fill(r,p),'account_ref':'b'*64}])
    def test_unknown_automated_reference(self):
        with self.assertRaises(RuntimeError): self.classify(executions=[{'account_ref':ACCOUNT,'order_ref':'MNQA-unknown'}])
    def test_manual_sandbox_not_counted(self):
        self.assertEqual(self.classify(executions=[{'account_ref':ACCOUNT,'order_ref':'MNQSB-test'}])['status'],'CONSISTENT')
        self.assertEqual(summarize(history(self.path),source='SYNTHETIC')['closed_trades'],0)
    def test_multiple_roundtrips_and_missing_fees(self):
        e1=self.add(intent(),price='26299.50'); x1=self.add(intent(leg='EXIT',action='SELL',order_id=2),price='26300.00',qty=0)
        e2=self.add(intent(6,action='SELL',order_id=3),price='26300.00',qty=-1); x2=self.add(intent(6,leg='EXIT',action='BUY',order_id=4),price='26299.50',qty=0)
        rows=history(self.path)
        s=summarize(rows,source='SYNTHETIC'); self.assertEqual(s['gross_closed_pnl_usd'],'2.00'); self.assertIsNone(s['net_closed_pnl_usd'])
        ids={f['execution_id'] for f in (e1,x1,e2,x2)}
        fees={i:{'currency':'USD','amount':'0.61'} for i in ids}
        archive_fees(fees,ids,self.fee); archive_fees(fees,ids,self.fee)
        s=summarize(rows,load_fees(self.fee),source='SYNTHETIC'); self.assertEqual(s['net_closed_pnl_usd'],'-0.44'); self.assertEqual(s['closed_trade_equity_usd'],'34999.56')
    def test_conflicting_fee(self):
        archive_fees({'one':{'currency':'USD','amount':'0.61'}},{'one'},self.fee)
        with self.assertRaises(RuntimeError): archive_fees({'one':{'currency':'USD','amount':'1.25'}},{'one'},self.fee)
    def test_synthetic_not_accepted_as_ibkr(self):
        self.add(intent())
        with self.assertRaises(RuntimeError): summarize(history(self.path))
    def test_changed_historical_execution(self):
        f=self.add(intent())
        with self.assertRaises(RuntimeError): self.classify(snapshot(1),[{**f,'price':'26299.50'}])
    def test_stale_or_incomplete_snapshot(self):
        with self.assertRaises(RuntimeError): self.classify({**snapshot(),'positions_verified':False})
        with self.assertRaises(RuntimeError): self.classify({**snapshot(),'timestamp_utc':'2020-01-01T00:00:00+00:00'})

if __name__=='__main__': unittest.main()
