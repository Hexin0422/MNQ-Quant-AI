"""Read-only bridge from locked V2 research to the local automation experiment."""
import json
import sqlite3
import math
from contextlib import closing
from pathlib import Path
from decimal import Decimal
from datetime import datetime, timezone

from broker.broker_ledger import digest
from broker.signal_bridge import parse_timestamp, EXPERIMENT, STRATEGY

ROOT = Path(__file__).resolve().parents[1]


def readonly(path):
    conn = sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)
    conn.row_factory = sqlite3.Row
    conn.execute('PRAGMA query_only=ON')
    return conn


def plans(now=None):
    from forward_v2 import verify
    from forward_rollover import verify_rollover
    from forward_execution import frozen_volatility
    from forward_contracts import plan_contract

    now = now or datetime.now(timezone.utc)
    with closing(readonly(ROOT / 'data/broker/signal_bridge.db')) as conn:
        signals = conn.execute('SELECT * FROM signals ORDER BY prediction_id').fetchall()
    output = []
    with closing(readonly(ROOT / 'data/forward/forward_registry.db')) as conn:
        conn.execute('BEGIN')
        protocol = verify(conn)
        rollover = verify_rollover(conn)
        for row in signals:
            s = json.loads(row['payload_json'])
            if digest(s) != row['payload_hash'] or s['signal_id'] != row['signal_id'] or s['prediction_id'] != row['prediction_id']:
                raise RuntimeError('Signal integrity mismatch')
            if s['experiment'] != EXPERIMENT or s['strategy'] != STRATEGY or s['symbol'] != 'MNQ' or s['mode'] != 'SIGNAL_ONLY' or s['execution_authorized'] is not False or s['official_strategy_performance'] is not False:
                raise RuntimeError('Unexpected signal scope')
            entry = parse_timestamp(s['entry_time_utc'])
            exit_ = parse_timestamp(s['exit_time_utc'])
            if exit_ <= now:
                continue
            p = conn.execute('SELECT * FROM predictions WHERE experiment_id=? AND prediction_id=?', (EXPERIMENT, s['prediction_id'])).fetchone()
            if p is None or p['status'] != 'SHADOW_PENDING_VALIDATION':
                raise RuntimeError('Missing or invalid locked prediction')
            for a,b in [('feature_date','feature_date'),('entry_time_utc','entry_time_utc'),('exit_time_utc','exit_time_utc')]:
                if s[a] != p[b]:
                    raise RuntimeError('Signal schedule mismatch: '+a)
            registered = parse_timestamp(p['registered_at_utc'])
            if registered != parse_timestamp(s['registered_at_utc']) or registered > now or (entry-registered).total_seconds() <= 60:
                raise RuntimeError('Invalid prospective registration')
            if any((entry-parse_timestamp(r['created_at_utc'])).total_seconds() <= 60 for r in (protocol,rollover)):
                raise RuntimeError('Protocol was not locked before entry')
            pred = json.loads(p['prediction_json'])
            raw = float(pred['Expanding_Single'])
            if not math.isfinite(raw) or not math.isclose(raw*100, float(s['reported_prediction_pct']), rel_tol=1e-12, abs_tol=1e-14):
                raise RuntimeError('Raw forecast mismatch')
            direction = 'LONG' if raw>0 else 'SHORT' if raw<0 else 'FLAT'
            if direction != s['direction'] or s['requested_target_contracts'] != int(direction != 'FLAT'):
                raise RuntimeError('Signal direction mismatch')
            contract = plan_contract(p['entry_date'], p['exit_date'])
            output.append({'signal_id':s['signal_id'], 'prediction_id':s['prediction_id'], 'entry':entry.isoformat(), 'exit':exit_.isoformat(), 'registered':registered.isoformat(), 'direction':direction, 'forecast':str(raw), 'volatility':str(frozen_volatility(p)), 'contract':contract['entry_contract'], 'expiration':contract['contract_expiration']})
    return output


if __name__ == '__main__':
    print('AUTO_PLANS_JSON='+json.dumps(plans(),allow_nan=False))
