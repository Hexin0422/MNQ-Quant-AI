"""Request-scoped top-of-book collection for the supervised PAPER smoke test.
No order methods, no invented exchange timestamp, no frozen fallback.
"""
import time
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from threading import Condition, Lock

TYPES={1:'LIVE',2:'FROZEN',3:'DELAYED',4:'DELAYED_FROZEN'}
FIELDS={1:'bid',2:'ask',4:'last',66:'delayed_bid',67:'delayed_ask',68:'delayed_last'}
PERMISSION={354,10089,10090,10168,10186,10197}
TRANSIENT={'NO_TYPE_CALLBACK','INCOMPLETE_BOOK','STALE_BOOK','INVALID_BOOK','FROZEN','DELAYED_FROZEN'}

class QuoteUnavailable(RuntimeError):
    def __init__(self, diagnostic):
        self.diagnostic=diagnostic
        self.retryable=diagnostic['reason'] in TRANSIENT
        super().__init__('Quote unavailable: '+diagnostic['reason']+'; '+str(diagnostic))

class QuoteBook:
    def __init__(self, clock=time.monotonic, utc=None):
        self.clock=clock; self.utc=utc or (lambda: datetime.now(timezone.utc))
        self.cv=Condition(); self.next_request=800000; self.active=None
        self.kind=None; self.prices={}; self.errors=[]; self.retired=set()
        self.started=None; self.changed=0
    def begin(self):
        with self.cv:
            if self.active is not None: raise RuntimeError('Concurrent quote request blocked')
            self.next_request+=1
            if self.next_request>=2147483647: raise RuntimeError('Quote ID exhausted')
            self.active=self.next_request; self.started=self.clock()
            self.kind=None; self.prices={}; self.errors=[]; self.changed=0
            return self.active
    def owns(self, rid):
        with self.cv: return (self.active is not None and rid==self.active) or rid in self.retired
    def end(self,rid):
        with self.cv:
            if self.active!=rid: raise RuntimeError('Wrong quote request to retire')
            self.retired.add(rid); self.active=None; self.cv.notify_all()
    def data_type(self,rid,kind):
        with self.cv:
            if rid!=self.active: return
            if self.kind is not None and kind!=self.kind:
                self.prices.clear(); self.changed+=1
            self.kind=kind; self.cv.notify_all()
    def price(self,rid,tick,value):
        with self.cv:
            if rid!=self.active or tick not in FIELDS: return
            name=FIELDS[tick]
            # Invalidating ticks must remove the old side, not leave a stale price.
            try: p=Decimal(str(value)); valid=p.is_finite() and p>0
            except (InvalidOperation,ValueError): valid=False
            if not valid: self.prices.pop(name,None)
            else: self.prices[name]=(p,self.clock(),self.utc())
            self.cv.notify_all()
    def error(self,rid,code):
        with self.cv:
            if rid!=self.active: return
            self.errors.append(code); self.cv.notify_all()
    def _diagnose(self,connected):
        kind=TYPES.get(self.kind,'UNKNOWN')
        d={'request_id':self.active,'quote_type':kind,'received_fields':sorted(self.prices),
           'api_codes':sorted(set(self.errors)),'type_switches':self.changed,'exchange_timestamp_verified':False}
        fatal=[c for c in self.errors if c!=10167]
        if not connected: reason='DISCONNECTED'
        elif fatal: reason='PERMISSION_OR_SESSION' if any(c in PERMISSION for c in fatal) else 'API_ERROR'
        elif self.kind not in TYPES: reason='NO_TYPE_CALLBACK'
        elif kind in ('FROZEN','DELAYED_FROZEN'): reason=kind
        elif kind=='LIVE' and 10167 in self.errors: reason='CONFLICTING_TYPE_NOTICE'
        else:
            prefix='delayed_' if kind=='DELAYED' else ''
            pair=[self.prices.get(prefix+x) for x in ('bid','ask')]
            if any(x is None for x in pair): reason='INCOMPLETE_BOOK'
            else:
                bid,ask=pair; ages=[self.clock()-x[1] for x in pair]
                if any(a<0 or a>15 for a in ages): reason='STALE_BOOK'
                elif bid[0]%Decimal('.25') or ask[0]%Decimal('.25') or not 0<bid[0]<=ask[0] or ask[0]-bid[0]>5: reason='INVALID_BOOK'
                else:
                    d.update(reason='READY',bid=str(bid[0]),ask=str(ask[0]),observed_at=min(bid[2],ask[2]).isoformat(),callback_age_seconds=round(max(ages),3))
                    return d
        d['reason']=reason; return d
    def wait(self,rid,connected,timeout=20):
        with self.cv:
            if rid!=self.active: raise RuntimeError('Wrong active quote request')
            deadline=self.clock()+timeout
            while True:
                d=self._diagnose(connected())
                if d['reason']=='READY': return d
                remaining=deadline-self.clock()
                if remaining<=0 or d['reason'] in ('DISCONNECTED','PERMISSION_OR_SESSION','API_ERROR','CONFLICTING_TYPE_NOTICE'):
                    raise QuoteUnavailable(d)
                self.cv.wait(min(remaining,.25))

class ScopedQuoteClient:
    """Mixin before the SDK client classes; all other callbacks retain old behavior."""
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs); self.paper_quotes=QuoteBook(); self.paper_quote_lock=Lock()
    def marketDataType(self,reqId,marketDataType):
        if self.paper_quotes.owns(reqId): self.paper_quotes.data_type(reqId,marketDataType)
        else: super().marketDataType(reqId,marketDataType)
    def tickPrice(self,reqId,tickType,price,attrib):
        if self.paper_quotes.owns(reqId): self.paper_quotes.price(reqId,tickType,price)
        else: super().tickPrice(reqId,tickType,price,attrib)
    def route_paper_quote_error(self,reqId,code):
        if self.paper_quotes.owns(reqId):
            self.paper_quotes.error(reqId,code)
            return True
        return False

def fetch_book(client,contract,connected,timeout=20):
    with client.paper_quote_lock:
        book=client.paper_quotes; rid=book.begin(); requested=False
        try:
            client.reqMarketDataType(3)
            requested=True
            client.reqMktData(rid,contract,'',False,False,[])
            return book.wait(rid,connected,timeout)
        finally:
            book.end(rid)
            if requested and connected(): client.cancelMktData(rid)

def obtain_quote(fetch,action='BUY',attempts=2,sleep=time.sleep):
    if attempts not in (1,2,3): raise ValueError('Bounded quote attempts required')
    for attempt in range(1,attempts+1):
        try: return fetch()
        except QuoteUnavailable as e:
            print('QUOTE DIAGNOSTIC:',action,'attempt',attempt,'of',attempts,str(e),flush=True)
            if not e.retryable or attempt==attempts: raise
            sleep(2)
