"""Offline callback and pre-intent behavior tests. No IBKR connection."""
import unittest
import time
from datetime import datetime, timezone, timedelta
from decimal import Decimal
from threading import Thread, Event
from unittest.mock import patch
from broker.paper_quote import QuoteBook, QuoteUnavailable, fetch_book, obtain_quote, ScopedQuoteClient
from broker import auto_paper_smoke as smoke
from broker import test_auto_paper_smoke as fixtures

class BookTest(unittest.TestCase):
    def setUp(self):
        self.t=10.; self.now=datetime(2026,12,18,tzinfo=timezone.utc)
        self.b=QuoteBook(lambda:self.t,lambda:self.now)
        self.r=self.b.begin()
    def status(self): return self.b._diagnose(True)['reason']
    def tick(self,k,p=26000): self.b.price(self.r,k,p)
    def live(self): self.b.data_type(self.r,1); self.tick(1); self.tick(2,26000.25)
    def delayed(self): self.b.data_type(self.r,3); self.tick(66); self.tick(67,26000.25)
    def test_last_is_not_a_book(self):
        self.b.data_type(self.r,3); self.tick(68); self.assertEqual(self.status(),'INCOMPLETE_BOOK')
    def test_one_side_not_enough(self):
        self.b.data_type(self.r,3); self.tick(66); self.assertEqual(self.status(),'INCOMPLETE_BOOK')
        self.tick(67,26000.25); self.assertEqual(self.status(),'READY')
    def test_ticks_before_type(self):
        self.tick(66); self.tick(67,26000.25); self.assertEqual(self.status(),'NO_TYPE_CALLBACK')
        self.b.data_type(self.r,3); self.assertEqual(self.status(),'READY')
    def test_live_and_delayed_not_mixed(self):
        self.b.data_type(self.r,3); self.tick(1); self.tick(67,26000.25); self.assertEqual(self.status(),'INCOMPLETE_BOOK')
    def test_type_transition_invalidates_old_pair(self):
        self.live(); self.assertEqual(self.status(),'READY'); self.b.data_type(self.r,3); self.assertEqual(self.status(),'INCOMPLETE_BOOK')
        self.tick(66); self.tick(67,26000.25); self.assertEqual(self.status(),'READY')
    def test_frozen_and_delayed_frozen_rejected(self):
        for k,reason in ((2,'FROZEN'),(4,'DELAYED_FROZEN')):
            self.b.data_type(self.r,k); self.tick(66); self.tick(67,26000.25); self.assertEqual(self.status(),reason)
    def test_stale_first_side_not_replaced_by_fresh_last(self):
        self.delayed(); self.t+=16; self.tick(68); self.tick(67,26000.25); self.assertEqual(self.status(),'STALE_BOOK')
    def test_observed_at_uses_older_side(self):
        self.b.data_type(self.r,1); self.tick(1); first=self.now; self.now+=timedelta(seconds=2); self.t+=2; self.tick(2,26000.25)
        self.assertEqual(self.b.wait(self.r,lambda:True,0)['observed_at'],first.isoformat())
    def test_bad_prices_remove_old_side(self):
        self.live(); self.tick(1,-1); self.assertEqual(self.status(),'INCOMPLETE_BOOK')
        self.tick(1,float('nan')); self.assertEqual(self.status(),'INCOMPLETE_BOOK')
    def test_crossed_wide_off_tick(self):
        self.live()
        for p in (25999,26006,26000.10):
            self.tick(2,p); self.assertEqual(self.status(),'INVALID_BOOK')
    def test_delayed_notice_not_fatal(self):
        self.delayed(); self.b.error(self.r,10167); self.assertEqual(self.status(),'READY')
    def test_live_conflicting_notice(self):
        self.live(); self.b.error(self.r,10167); self.assertEqual(self.status(),'CONFLICTING_TYPE_NOTICE')
    def test_permission_error_not_retryable(self):
        self.b.error(self.r,10197)
        with self.assertRaises(QuoteUnavailable) as e: self.b.wait(self.r,lambda:True,0)
        self.assertFalse(e.exception.retryable); self.assertEqual(e.exception.diagnostic['reason'],'PERMISSION_OR_SESSION')
    def test_disconnected_even_with_book(self):
        self.live(); self.assertEqual(self.b._diagnose(False)['reason'],'DISCONNECTED')
    def test_retired_and_foreign_callbacks_ignored(self):
        old=self.r; self.b.end(old); self.r=self.b.begin(); self.assertNotEqual(old,self.r)
        self.b.price(old,66,26000); self.b.data_type(old,3); self.b.error(old,354); self.b.price(1,67,26000.25)
        self.assertTrue(self.b.owns(old)); self.assertEqual(self.status(),'NO_TYPE_CALLBACK'); self.assertEqual(self.b.prices,{})
    def test_concurrent_begin_rejected(self):
        with self.assertRaises(RuntimeError): self.b.begin()
    def test_timeout_has_diagnostic(self):
        self.b.data_type(self.r,3); self.tick(68)
        with self.assertRaises(QuoteUnavailable) as e: self.b.wait(self.r,lambda:True,0)
        self.assertEqual(e.exception.diagnostic['received_fields'],['delayed_last'])
        self.assertTrue(e.exception.retryable)

class StubBase:
    def __init__(self): self.events=[]; self.cancelled=[]
    def marketDataType(self,*a): self.events.append(('base_type',a))
    def tickPrice(self,*a): self.events.append(('base_tick',a))
    def reqMarketDataType(self,k): self.events.append(('request_type',k))
    def reqMktData(self,r,*args):
        self.marketDataType(r,3); self.tickPrice(r,68,26000,None); self.tickPrice(r,66,26000,None); self.tickPrice(r,67,26000.25,None)
        self.route_paper_quote_error(r,10167)
    def cancelMktData(self,r): self.cancelled.append(r)
class StubClient(ScopedQuoteClient,StubBase): pass
class WiringTest(unittest.TestCase):
    def test_request_ids_and_cancellation(self):
        c=StubClient(); a=fetch_book(c,object(),lambda:True,0); b=fetch_book(c,object(),lambda:True,0)
        self.assertNotEqual(a['request_id'],b['request_id']); self.assertEqual(c.cancelled,[a['request_id'],b['request_id']]); self.assertEqual(b['reason'],'READY')
        self.assertEqual(c.events,[('request_type',3),('request_type',3)])
    def test_waits_for_both_sides_asynchronously(self):
        c=StubClient(); threads=[]; release=Event(); seen=Event()
        def request(r,*args):
            c.marketDataType(r,3); c.tickPrice(r,68,26000,None); c.tickPrice(r,66,26000,None)
            def complete():
                seen.set(); release.wait(1); c.tickPrice(r,67,26000.25,None)
            t=Thread(target=complete); t.start(); threads.append(t)
        c.reqMktData=request
        results=[]
        t=Thread(target=lambda:results.append(fetch_book(c,object(),lambda:True,2))); t.start()
        try:
            self.assertTrue(seen.wait(1)); self.assertFalse(results); release.set(); t.join(3)
            self.assertFalse(t.is_alive()); self.assertEqual(results[0]['reason'],'READY')
        finally:
            release.set(); t.join(3)
            for w in threads: w.join(2)
    def test_no_book_cancels_subscription(self):
        c=StubClient(); c.reqMktData=lambda *a:None
        with self.assertRaises(QuoteUnavailable): fetch_book(c,object(),lambda:True,0)
        self.assertEqual(len(c.cancelled),1); self.assertIsNone(c.paper_quotes.active)
    def test_other_callback_routes_to_base(self):
        c=StubClient(); c.marketDataType(4001,3); c.tickPrice(4001,66,1,None)
        self.assertEqual(len(c.events),2); self.assertFalse(c.route_paper_quote_error(4,202))
    def test_bounded_retry(self):
        errors=[]
        def f():
            errors.append(1)
            if len(errors)<2: raise QuoteUnavailable({'reason':'INCOMPLETE_BOOK'})
            return 'OK'
        self.assertEqual(obtain_quote(f,attempts=2,sleep=lambda _:None),'OK'); self.assertEqual(len(errors),2)
    def test_no_permission_retry(self):
        calls=[]
        def f(): calls.append(1); raise QuoteUnavailable({'reason':'PERMISSION_OR_SESSION'})
        with self.assertRaises(QuoteUnavailable): obtain_quote(f,attempts=3,sleep=lambda _:None)
        self.assertEqual(len(calls),1)

class PreIntentTest(unittest.TestCase):
    def test_quote_failure_after_preview_no_intent_or_margin_record(self):
        # Reuse test fixture without loading it as another suite.
        fixture=fixtures.SmokeTest('test_complete_roundtrip'); fixture.setUp(); self.addCleanup(fixture.doCleanups)
        b=fixtures.FakeBroker(fixture.v); b.attested_ref=b.ref(); fixture.authorize_only()
        real=b.quote; calls=[]
        def quote():
            calls.append(1)
            if len(calls)>1: raise QuoteUnavailable({'reason':'INCOMPLETE_BOOK'})
            return real()
        b.quote=quote
        with self.assertRaises(QuoteUnavailable): smoke.leg(b,fixture.j,'ENTRY',[],clock=fixture.c,sleep=fixture.c.sleep)
        self.assertEqual(list(fixture.j.rows()),['AUTHORIZED']); self.assertEqual(fixture.v.sent,[])
    def test_day_mode_never_reopens_intent(self):
        fixture=fixtures.DayTest()
        fixture.setUp(); self.addCleanup(fixture.doCleanups)
        self.assertEqual(smoke.day_mode(fixture.j),'NEW')
        fixture.j.add('AUTHORIZED',{'account_ref':'fake','paper_operator_attestation':True})
        self.assertEqual(smoke.day_mode(fixture.j),'PRE_INTENT_RESUME')
        fixture.j.add('ENTRY_INTENT',{})
        with self.assertRaises(RuntimeError): smoke.day_mode(fixture.j)

class ExitRecoveryTest(unittest.TestCase):
    def setUp(self):
        self.f=fixtures.SmokeTest('test_complete_roundtrip'); self.f.setUp(); self.addCleanup(self.f.doCleanups)
        self.f.j.add('ENTRY_FILL',{'verified':'fixture'}); self.entry=self.f.j.rows()['ENTRY_FILL']
    def call(self):
        return smoke.finish_exit(self.f.j,None,'test',[],self.entry,{},self.f.c,self.f.c.sleep)
    def test_pre_intent_reconnect_once(self):
        with patch.object(smoke,'exit_session',side_effect=[ConnectionError('disconnect'),'OK']) as m:
            self.assertEqual(self.call(),'OK'); self.assertEqual(m.call_count,2)
    def test_exit_intent_never_retried(self):
        self.f.j.add('EXIT_INTENT',{'sent_or_unknown':True})
        with patch.object(smoke,'exit_session',side_effect=TimeoutError('unknown')) as m:
            with self.assertRaises(TimeoutError): self.call()
            self.assertEqual(m.call_count,1)
    def test_permission_denied_exit_not_retried(self):
        with patch.object(smoke,'exit_session',side_effect=QuoteUnavailable({'reason':'PERMISSION_OR_SESSION'})) as m:
            with self.assertRaises(QuoteUnavailable): self.call()
            self.assertEqual(m.call_count,1)

if __name__=='__main__': unittest.main()
