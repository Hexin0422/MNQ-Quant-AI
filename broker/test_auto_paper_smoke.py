"""Synthetic workflow tests only; no SDK, sockets, or real order calls."""
import tempfile
import unittest
from pathlib import Path
from decimal import Decimal
from datetime import timedelta
from broker import auto_paper_smoke as s


class FakeClock:
    def __init__(self): self.t=0
    def __call__(self): return self.t
    def sleep(self,x): self.t+=x


class Venue:
    def __init__(self):
        self.p={}; self.o=[]; self.rows=[]; self.sent=[]; self.fees_enabled=True
        self.fill=True; self.connections=0; self.change_account=False; self.completed=[]
    def factory(self):
        self.connections+=1
        return FakeBroker(self)


class FakeBroker:
    def __init__(self,venue): self.v=venue; self.attested_ref=None
    def connect(self): pass
    def disconnect(self): pass
    def verify_account(self): return 'DU_SYNTHETIC'
    def ref(self): return 'other' if self.v.change_account and self.v.connections>1 else 'fake-account-ref'
    def approve(self):
        if self.attested_ref!=self.ref(): raise PermissionError('No attestation')
    def snapshot(self): return dict(self.v.p),list(self.v.o)
    def executions(self): return list(self.v.rows)
    def completed(self): return list(self.v.completed)
    def quote(self):
        return {'contract':s.SYMBOL,'con_id':s.CON_ID,'quote_type':'DELAYED','bid':'26000.00','ask':'26000.50','observed_at':s.now_utc().isoformat()}
    def preview(self,price): return {'test_only':True}
    def next_id(self): return len(self.v.sent)+1
    def send(self,p,j):
        self.approve(); assert j.rows()[p['leg']+'_INTENT']==p
        self.v.sent.append(p)
        if not self.v.fill: return
        e={'source':'IBKR_API','execution_id':'synthetic-'+str(p['order_id']), 'order_ref':p['ref'], 'order_id':p['order_id'], 'client_id':p['client_id'], 'permanent_id':100+p['order_id'], 'account_ref':p['account_ref'],'con_id':p['con_id'],'symbol':'MNQ','side':'BOT' if p['action']=='BUY' else 'SLD','quantity':'1','cumulative_quantity':'1','price':'26000.50' if p['action']=='BUY' else '26000.00','execution_time':'synthetic'}
        self.v.rows.append(e)
        self.v.p={s.CON_ID:Decimal(1)} if p['action']=='BUY' else {}
    def fees(self,ids):
        return {eid:{'amount':'0.61','currency':'USD'} for eid in ids} if self.v.fees_enabled else {}


class SmokeTest(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.j=s.Journal(Path(self.tmp.name)/'test.db'); self.v=Venue(); self.c=FakeClock()
    def run_workflow(self,accept=True):
        return s.run_once(self.j,self.v.factory,lambda _:accept,self.c.sleep,self.c,hold=300)
    def test_complete_roundtrip(self):
        r=self.run_workflow(); self.assertEqual(r['status'],'ROUND_TRIP_VERIFIED')
        self.assertEqual(Decimal(r['net_pnl_usd']),Decimal('-2.22'))
        self.assertEqual([p['action'] for p in self.v.sent],['BUY','SELL']); self.assertEqual(self.v.p,{})
        self.assertGreaterEqual(self.c.t,300)
        self.assertEqual(len(self.j.rows()),8)
    def test_repeated_run_blocked(self):
        self.run_workflow()
        with self.assertRaises(RuntimeError): self.run_workflow()
        self.assertEqual(len(self.v.sent),2)
    def test_attestation_required(self):
        with self.assertRaises(PermissionError): self.run_workflow(False)
        self.assertEqual(self.v.sent,[]); self.assertEqual(self.j.rows(),{})
    def test_unknown_entry_never_resent(self):
        self.v.fill=False
        with self.assertRaises(RuntimeError): self.run_workflow()
        self.assertEqual(len(self.v.sent),1); self.assertIn('ENTRY_INTENT',self.j.rows())
        self.assertNotIn('EXIT_INTENT',self.j.rows())
        with self.assertRaises(RuntimeError): self.run_workflow()
        self.assertEqual(len(self.v.sent),1)
    def test_nonflat_refused(self):
        self.v.p={s.CON_ID:Decimal(1)}
        with self.assertRaises(RuntimeError): self.run_workflow()
        self.assertEqual(self.v.sent,[])
    def test_wrong_account_exit_refused(self):
        self.v.change_account=True
        with self.assertRaises(RuntimeError): self.run_workflow()
        self.assertEqual(len(self.v.sent),1); self.assertNotIn('EXIT_INTENT',self.j.rows())
    def test_missing_fees_not_zero(self):
        self.v.fees_enabled=False; r=self.run_workflow()
        self.assertIsNone(r['net_pnl_usd']); self.assertFalse(r['fees_verified']); self.assertEqual(self.v.p,{})
    def test_wrong_execution_rejected(self):
        self.run_workflow(); rows=self.j.rows(); e=dict(rows['ENTRY_FILL'],quantity='2')
        with self.assertRaises(RuntimeError): s.match_fill(rows['ENTRY_INTENT'],[e])
    def test_quote_caps(self):
        q=FakeBroker(self.v).quote(); q['ask']='30000.25'; q['bid']='30000.00'
        with self.assertRaises(RuntimeError): s.quote_limit(q,'BUY')
        q=FakeBroker(self.v).quote(); q['observed_at']=(s.now_utc()-timedelta(seconds=20)).isoformat()
        with self.assertRaises(RuntimeError): s.quote_limit(q,'BUY')
    def test_append_only(self):
        self.j.add('AUTHORIZED',{'a':1})
        with self.assertRaises(Exception): self.j.add('AUTHORIZED',{'a':2})
        with self.assertRaises(Exception):
            with s.connect(self.j.path) as c: c.execute('DELETE FROM smoke_events')
        self.assertEqual(self.j.rows()['AUTHORIZED'],{'a':1})

    def authorize_only(self):
        self.j.add('AUTHORIZED',{'account_ref':'fake-account-ref','paper_operator_attestation':True,
            'baseline':list(self.v.rows),'at':s.utc_now()})
    def resume(self,accept=True):
        return s.run_once(self.j,self.v.factory,lambda _:accept,self.c.sleep,self.c,hold=300,resume=True)
    def test_resume_authorization_only(self):
        self.authorize_only(); original=self.j.rows()['AUTHORIZED']
        self.assertEqual(self.resume()['status'],'ROUND_TRIP_VERIFIED')
        self.assertEqual(self.j.rows()['AUTHORIZED'],original)
        self.assertIn('REAUTHORIZED',self.j.rows()); self.assertEqual(len(self.v.sent),2)
        with self.assertRaises(RuntimeError): self.resume()
        self.assertEqual(len(self.v.sent),2)
    def test_resume_typo_no_changes(self):
        self.authorize_only()
        with self.assertRaises(PermissionError): self.resume(False)
        self.assertEqual(set(self.j.rows()),{'AUTHORIZED'}); self.assertEqual(self.v.sent,[])
    def test_resume_intent_blocked(self):
        self.authorize_only(); self.j.add('ENTRY_INTENT',{})
        with self.assertRaises(RuntimeError): self.resume()
        self.assertEqual(self.v.sent,[])
    def test_resume_completed_order_blocked(self):
        self.authorize_only(); self.v.completed=[{'client_id':s.CLIENT_ID,'order_ref':'MNQSM-unknown'}]
        with self.assertRaises(RuntimeError): self.resume()
        self.assertEqual(self.v.sent,[])
    def test_resume_baseline_changed(self):
        self.authorize_only(); self.v.rows=[{'execution_id':'unknown'}]
        with self.assertRaises(RuntimeError): self.resume()
        self.assertEqual(self.v.sent,[])
    def test_resume_baseline_missing(self):
        self.v.rows=[{'execution_id':'baseline'}]; self.authorize_only(); self.v.rows=[]
        with self.assertRaises(RuntimeError): self.resume()
        self.assertEqual(self.v.sent,[])
    def test_resume_wrong_account(self):
        self.j.add('AUTHORIZED',{'account_ref':'different','paper_operator_attestation':True,'baseline':[]})
        with self.assertRaises(RuntimeError): self.resume()
        self.assertEqual(self.v.sent,[])
    def test_resume_reauthorization_already_recorded(self):
        self.authorize_only(); self.j.add('REAUTHORIZED',{})
        with self.assertRaises(RuntimeError): self.resume()
        self.assertEqual(self.v.sent,[])

    def prior_reauthorization(self):
        self.authorize_only()
        self.j.add('REAUTHORIZED',{'account_ref':'fake-account-ref','paper_operator_attestation':True,
            'prior_authorization_hash':s.digest(self.j.rows()['AUTHORIZED']),'at':s.utc_now()})
    def test_second_resume_allowed_before_intent(self):
        self.prior_reauthorization(); old=self.j.rows()
        self.assertEqual(self.resume()['status'],'ROUND_TRIP_VERIFIED')
        self.assertIn('REAUTHORIZED_2',self.j.rows())
        for k,v in old.items(): self.assertEqual(self.j.rows()[k],v)
        self.assertEqual(len(self.v.sent),2)
    def test_second_resume_requires_attestation(self):
        self.prior_reauthorization(); old=self.j.rows()
        with self.assertRaises(PermissionError): self.resume(False)
        self.assertEqual(self.j.rows(),old); self.assertEqual(self.v.sent,[])
    def test_second_resume_rejects_any_intent(self):
        self.prior_reauthorization(); self.j.add('ENTRY_INTENT',{})
        with self.assertRaises(RuntimeError): self.resume()
        self.assertEqual(self.v.sent,[])
    def test_second_resume_rejects_margin_record(self):
        self.prior_reauthorization(); self.j.add('MARGIN_PREVIEW',{})
        with self.assertRaises(RuntimeError): self.resume()
        self.assertEqual(self.v.sent,[])
    def test_second_resume_rejects_changed_broker(self):
        self.prior_reauthorization(); self.v.completed=[{'client_id':s.CLIENT_ID,'order_ref':'MNQSM-unknown'}]
        with self.assertRaises(RuntimeError): self.resume()
        self.assertEqual(self.v.sent,[])
    def test_second_resume_limit(self):
        self.prior_reauthorization(); self.j.add('REAUTHORIZED_2',{})
        with self.assertRaises(RuntimeError): self.resume()
        self.assertEqual(self.v.sent,[])
    def test_handshake_id_allocator(self):
        self.assertEqual(s.allocate_order_id(True,100,0),100)
        self.assertEqual(s.allocate_order_id(True,100,100),101)
        self.assertEqual(s.allocate_order_id(True,100,150),151)
        for ready,value in ((False,100),(True,None),(True,-1),(True,True)):
            with self.assertRaises(RuntimeError): s.allocate_order_id(ready,value,0)

class DayBroker(FakeBroker):
    day_order=True
    def next_id(self): return 10+len(self.v.sent)
    def send(self,p,j):
        super().send(p,j)
        if not self.v.fill:
            self.v.o=[{'order_id':p['order_id'],'client_id':p['client_id'],'con_id':p['con_id'],'action':p['action'],'quantity':'1'}]
    def cancel_owned(self,p,j):
        self.v.cancel_count+=1
        self.v.o=[]
        self.v.completed.append(terminal_for(p))
        return True


def terminal_for(p):
    return {'order_id':p['order_id'],'client_id':p['client_id'],'order_ref':p['ref'],'con_id':p['con_id'],'action':p['action'],'quantity':'1','account_ref':p['account_ref'],'permanent_id':765,'status':'Cancelled','completed_status':'Cancelled by System:\nPartial Decimal Quantity'}


class DayTest(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.prior=s.Journal(Path(self.tmp.name)/'old.db'); self.j=s.Journal(Path(self.tmp.name)/'new.db')
        from unittest.mock import patch
        patcher=patch.object(s,'ARCHIVE_PATH',Path(self.tmp.name)/'absent.html'); patcher.start(); self.addCleanup(patcher.stop)
        self.v=Venue(); self.v.cancel_count=0; self.clock=FakeClock()
        a={'account_ref':'fake-account-ref','paper_operator_attestation':True,'baseline':[]}
        self.prior.add('AUTHORIZED',a)
        for k in ('REAUTHORIZED','REAUTHORIZED_2'):
            self.prior.add(k,{'account_ref':a['account_ref'],'paper_operator_attestation':True,'prior_authorization_hash':s.digest(a)})
        self.prior.add('MARGIN_PREVIEW',{})
        self.intent={'ref':'MNQSM-original','account_ref':a['account_ref'],'client_id':s.CLIENT_ID,'order_id':4,'con_id':s.CON_ID,'leg':'ENTRY','action':'BUY','quantity':1,'limit_price':'26001.50'}
        self.prior.add('ENTRY_INTENT',self.intent); self.v.completed=[terminal_for(self.intent)]
    def factory(self):
        self.v.connections+=1; return DayBroker(self.v)
    def run_day(self,accept=True):
        return s.run_once(self.j,self.factory,lambda _:accept,self.clock.sleep,self.clock,hold=300,prior=self.prior)
    def test_new_day_attempt_preserves_old(self):
        old=self.prior.rows(); result=self.run_day()
        self.assertEqual(result['status'],'ROUND_TRIP_VERIFIED'); self.assertEqual(old,self.prior.rows())
        self.assertEqual([p['tif'] for p in self.v.sent],['DAY','DAY'])
        self.assertIn('prior_cancelled_attempt',self.j.rows()['AUTHORIZED'])
        with self.assertRaises(RuntimeError): self.run_day()
        self.assertEqual(len(self.v.sent),2)
    def test_missing_old_terminal_blocks(self):
        self.v.completed=[]
        with self.assertRaises(RuntimeError): self.run_day()
        self.assertFalse(self.v.sent)
    def test_wrong_old_identity_blocks(self):
        self.v.completed[0]['permanent_id']=0
        with self.assertRaises(RuntimeError): self.run_day()
        self.assertFalse(self.v.sent)
    def test_new_completed_order_blocks(self):
        self.v.completed.append(dict(self.v.completed[0],order_id=9,order_ref='MNQSM-other'))
        with self.assertRaises(RuntimeError): self.run_day()
        self.assertFalse(self.v.sent)
    def test_fresh_confirmation_required(self):
        with self.assertRaises(PermissionError): self.run_day(False)
        self.assertFalse(self.v.sent); self.assertEqual(self.j.rows(),{})
    def test_timeout_cancel_no_resubmission(self):
        self.v.fill=False
        with self.assertRaisesRegex(RuntimeError,'cancelled without visible fill'): self.run_day()
        self.assertEqual(self.v.cancel_count,1); self.assertEqual(len(self.v.sent),1)
        self.assertIn('ENTRY_CANCELLED',self.j.rows()); self.assertNotIn('EXIT_INTENT',self.j.rows())
    def test_open_position_blocks(self):
        self.v.p={s.CON_ID:Decimal(1)}
        with self.assertRaises(RuntimeError): self.run_day()
        self.assertFalse(self.v.sent)
    def test_order_cancel_notice_scoped(self):
        self.assertTrue(s.owned_cancel_notice(4,202,4))
        self.assertFalse(s.owned_cancel_notice(3001,202,4))
        self.assertFalse(s.owned_cancel_notice(4,321,4))
        self.assertFalse(s.owned_cancel_notice(4,202,None))
    def test_other_cancellation_reason_not_eligible(self):
        self.v.completed[0]['completed_status']='Other reason'
        with self.assertRaises(RuntimeError): self.run_day()
        self.assertFalse(self.v.sent)
    def test_late_fill_blocks(self):
        self.v.rows=[{'execution_id':'late-fill'}]
        with self.assertRaises(RuntimeError): self.run_day()
        self.assertFalse(self.v.sent)


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        from unittest.mock import patch
        self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.prior=s.Journal(Path(self.tmp.name)/'old.db'); self.j=s.Journal(Path(self.tmp.name)/'new.db')
        self.v=Venue(); self.v.cancel_count=0; self.clock=FakeClock()
        self.report=Path(self.tmp.name)/'report.html'; self.report.write_bytes(b'fixture')
        import copy, hashlib
        ev=copy.deepcopy(s.ARCHIVE_EVIDENCE); ev['report_sha256']=hashlib.sha256(b'fixture').hexdigest()
        ev['terminal']['account_ref']='fake-account-ref'
        for e in ev['fills']: e['account_ref']='fake-account-ref'
        self.ev=ev
        for p in (patch.object(s,'ARCHIVE_PATH',self.report),patch.object(s,'ARCHIVE_EVIDENCE',ev)):
            p.start(); self.addCleanup(p.stop)
        self.baseline=[dict(e,source='IBKR_API',execution_time='fixture') for e in ev['fills']]
        self.intent={k:ev['terminal'][k] for k in ('order_id','client_id','account_ref','con_id','action','limit_price')}
        self.intent.update(ref=ev['terminal']['order_ref'],leg='ENTRY',quantity=1)
        a={'account_ref':'fake-account-ref','paper_operator_attestation':True,'baseline':self.baseline}
        self.prior.add('AUTHORIZED',a)
        for k in ('REAUTHORIZED','REAUTHORIZED_2'):
            self.prior.add(k,{'account_ref':a['account_ref'],'paper_operator_attestation':True,'prior_authorization_hash':s.digest(a)})
        self.prior.add('MARGIN_PREVIEW',{}); self.prior.add('ENTRY_INTENT',self.intent)
    def check(self): return s.verify_cancelled_attempt(self.prior,DayBroker(self.v))
    def test_missing_history_verified_from_exact_export(self):
        e=self.check(); self.assertEqual(e['terminal']['cumulative_quantity'],'0'); self.assertTrue(e['history_gap_not_independently_verified'])
    def test_wrong_hash(self):
        self.report.write_bytes(b'changed')
        with self.assertRaisesRegex(RuntimeError,'checksum'): self.check()
    def test_wrong_order(self):
        self.ev['terminal']['order_id']=999
        with self.assertRaisesRegex(RuntimeError,'identity'): self.check()
    def test_conflicting_fill(self):
        self.ev['fills'][0]['price']='1'
        with self.assertRaisesRegex(RuntimeError,'values'): self.check()
    def test_positive_cumulative_quantity(self):
        self.ev['terminal']['cumulative_quantity']='1'
        with self.assertRaisesRegex(RuntimeError,'zero-fill'): self.check()
    def test_unexpected_current_execution(self):
        self.v.rows=[{'execution_id':'unknown'}]
        with self.assertRaisesRegex(RuntimeError,'Unexpected'): self.check()
    def test_conflicting_completed_order(self):
        self.v.completed=[dict(terminal_for(self.intent),status='Filled')]
        with self.assertRaisesRegex(RuntimeError,'conflicts'): self.check()
    def test_position_blocks(self):
        self.v.p={s.CON_ID:Decimal(1)}
        with self.assertRaisesRegex(RuntimeError,'flat'): self.check()
    def test_reappearing_old_history_allowed(self):
        self.v.rows=list(self.baseline); self.assertTrue(self.check()['history_gap_not_independently_verified'])
    def test_workflow_uses_independent_journal(self):
        old=self.prior.rows(); r=s.run_once(self.j,lambda:DayBroker(self.v),lambda _:True,self.clock.sleep,self.clock,hold=300,prior=self.prior)
        self.assertEqual(r['status'],'ROUND_TRIP_VERIFIED'); self.assertEqual(self.prior.rows(),old); self.assertEqual(len(self.v.sent),2)
        self.assertEqual(self.j.rows()['AUTHORIZED']['prior_cancelled_attempt']['report_sha256'],self.ev['report_sha256'])

class DayQuoteRecoveryTests(unittest.TestCase):
    setUp=ArchiveTests.setUp
    check=ArchiveTests.check
    def authorize_only_day(self):
        evidence=self.check()
        self.j.add('AUTHORIZED',{'account_ref':'fake-account-ref','paper_operator_attestation':True,
                   'baseline':evidence['baseline'],'prior_cancelled_attempt':evidence,'at':s.utc_now()})
    def resume_day(self,accept=True,factory=None):
        return s.run_once(self.j,factory or (lambda:DayBroker(self.v)),lambda _:accept,self.clock.sleep,self.clock,hold=300,prior=self.prior,day_resume=True)
    def test_day_recover_authorized_only(self):
        self.authorize_only_day(); original=self.j.rows()['AUTHORIZED']; result=self.resume_day()
        self.assertEqual(result['status'],'ROUND_TRIP_VERIFIED'); self.assertEqual(self.j.rows()['AUTHORIZED'],original)
        self.assertIn('DAY_REAUTHORIZED',self.j.rows()); self.assertEqual(len(self.v.sent),2)
        with self.assertRaises(RuntimeError): self.resume_day()
    def test_day_frozen_quote_before_reauthorization(self):
        self.authorize_only_day(); original=self.j.rows()
        class Frozen(DayBroker):
            def quote(self): raise ValueError('Frozen or unavailable quote')
        with self.assertRaisesRegex(ValueError,'Frozen'): self.resume_day(factory=lambda:Frozen(self.v))
        self.assertEqual(self.j.rows(),original); self.assertFalse(self.v.sent)
    def test_new_day_frozen_quote_no_journal(self):
        class Frozen(DayBroker):
            def quote(self): raise ValueError('Frozen or unavailable quote')
        with self.assertRaisesRegex(ValueError,'Frozen'): s.run_once(self.j,lambda:Frozen(self.v),lambda _:True,self.clock.sleep,self.clock,hold=300,prior=self.prior)
        self.assertEqual(self.j.rows(),{}); self.assertFalse(self.v.sent)
    def test_day_margin_or_intent_prevents_recovery(self):
        self.authorize_only_day(); self.j.add('MARGIN_PREVIEW',{})
        with self.assertRaisesRegex(RuntimeError,'resume blocked'): self.resume_day()
        self.assertFalse(self.v.sent)
    def test_day_new_completed_order_blocks(self):
        self.authorize_only_day(); self.v.completed=[dict(terminal_for(self.intent),order_id=8,order_ref='MNQSM-unexpected')]
        with self.assertRaises(RuntimeError): self.resume_day()
        self.assertFalse(self.v.sent)
    def test_day_wrong_confirmation(self):
        self.authorize_only_day(); old=self.j.rows()
        with self.assertRaises(PermissionError): self.resume_day(False)
        self.assertEqual(self.j.rows(),old); self.assertFalse(self.v.sent)
    def test_day_recovery_chain_limit(self):
        self.authorize_only_day(); old=self.j.rows()['AUTHORIZED']
        for kind in ('DAY_REAUTHORIZED','DAY_REAUTHORIZED_2','DAY_REAUTHORIZED_3'):
            self.assertEqual(s.day_resume_kind(self.j.rows()),kind)
            self.j.add(kind,{'account_ref':old['account_ref'],'paper_operator_attestation':True,'prior_authorization_hash':s.digest(old)})
        with self.assertRaisesRegex(RuntimeError,'recovery limit'): self.resume_day()
        self.assertFalse(self.v.sent)
    def test_day_recovery_archive_evidence_mismatch(self):
        evidence=self.check(); evidence['report_sha256']='wrong'
        self.j.add('AUTHORIZED',{'account_ref':'fake-account-ref','paper_operator_attestation':True,
                  'baseline':evidence['baseline'],'prior_cancelled_attempt':evidence})
        with self.assertRaisesRegex(RuntimeError,'evidence mismatch'): self.resume_day()
        self.assertFalse(self.v.sent)

if __name__=='__main__': unittest.main()
