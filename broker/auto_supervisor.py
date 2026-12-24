"""Unattended LOCAL quote-proxy experiment, with persistent heartbeat.
Never transmits, modifies or cancels an IBKR order.
"""
import argparse
import fcntl
import json
import os
import plistlib
import subprocess
import sys
import tempfile
from contextlib import closing, contextmanager
from pathlib import Path
from datetime import timedelta

from broker.broker_ledger import ROOT
from broker.auto_trader import Engine, DB, now_utc, ts
from broker.auto_paper_gate import readonly

RUN_DIR = ROOT / 'data/broker/auto_supervisor'
LABEL = 'com.mnqquantai.autolocal'
INTERVAL = 60
REFRESH_INTERVAL = 300
STALE_AFTER = 240


def load_heartbeat(directory):
    path = directory / 'heartbeat.json'
    if not path.exists():
        return {}
    result = json.loads(path.read_text())
    if not isinstance(result, dict) or result.get('mode') != 'AUTONOMOUS_LOCAL_QUOTE_PROXY':
        raise ValueError('Invalid supervisor heartbeat')
    return result


def write_heartbeat(directory, result):
    directory.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=directory, prefix='.heartbeat-')
    try:
        with os.fdopen(fd, 'w') as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(name, directory / 'heartbeat.json')
    finally:
        if os.path.exists(name):
            os.unlink(name)


@contextmanager
def supervisor_lock(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / 'supervisor.lock').open('a') as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def refresh_signals():
    # Same validated signal bridge, no broker connection or orders.
    # Do not pass arbitrary shell commands or print raw subprocess output.
    r = subprocess.run([sys.executable, '-m', 'broker.signal_bridge', 'once'],
                       cwd=ROOT, capture_output=True, text=True, timeout=110)
    if r.returncode or 'SIGNAL BRIDGE: PASS' not in r.stdout:
        raise RuntimeError('Signal bridge refresh failed; run its once command for diagnostics')


def cycle(engine, directory=RUN_DIR, clock=now_utc, refresh=refresh_signals):
    """One supervisor iteration. Position management precedes signal updates."""
    directory = Path(directory)
    with supervisor_lock(directory):
        started = clock()
        try:
            previous = load_heartbeat(directory)
        except (ValueError, OSError):
            previous = {}  # telemetry is not an execution authorization
        last_refresh = previous.get('last_successful_signal_refresh_utc')
        error = None
        try:
            before = engine.report()
            if before['active_local_position'] is not None:
                # Do not allow a research/bridge failure to prevent managing an existing position.
                outcome = engine.cycle()
            elif not before['local_entries_enabled']:
                outcome = 'LOCAL_HALTED'
            else:
                age = (clock() - ts(last_refresh)).total_seconds() if last_refresh else None
                if age is None or not 0 <= age < REFRESH_INTERVAL:
                    refresh()
                    last_refresh = clock().isoformat()
                outcome = engine.cycle()
        except Exception as exc:
            outcome = 'BLOCKED'
            # No account IDs, API secrets, or raw exception payload in heartbeat/log.
            error = type(exc).__name__
        try:
            after = engine.report()
        except Exception as exc:
            after = None
            outcome = 'BLOCKED'
            error = type(exc).__name__
        result = {
            'mode': 'AUTONOMOUS_LOCAL_QUOTE_PROXY',
            'cycle_started_utc': started.isoformat(),
            'cycle_completed_utc': clock().isoformat(),
            'last_successful_signal_refresh_utc': last_refresh,
            'outcome': outcome,
            'error_type': error,
            'consecutive_blocked_cycles': (int(previous.get('consecutive_blocked_cycles', 0)) + 1 if outcome == 'BLOCKED' else 0),
            'local_entries_enabled': after['local_entries_enabled'] if after else None,
            'active_local_position': after['active_local_position'] is not None if after else None,
            'closed_trades': after['closed_trades'] if after else None,
            'broker_orders_submitted': 0,
            'actual_broker_fills': False,
            'official_strategy_performance': False,
        }
        write_heartbeat(directory, result)
        return result


def read_local(path=DB):
    """Read the existing ledger without creating/modifying its database."""
    if not Path(path).exists():
        return None
    with closing(readonly(path)) as conn:
        conn.execute('BEGIN')
        s = Engine.state(None, conn)
        last = []
        for row in conn.execute("SELECT kind, signal_id, payload, recorded_at FROM auto_events WHERE kind IN ('OPEN','CLOSE','SKIP','HALT') ORDER BY seq DESC LIMIT 8"):
            p = json.loads(row['payload'])
            last.append({'event': row['kind'], 'recorded_at_utc': row['recorded_at'],
                         'prediction_id': p.get('plan', {}).get('prediction_id'),
                         'reason': p.get('reason'), 'net_pnl_usd': p.get('net')})
        mark = s['last_mark']
        return {'local_entries_enabled': s['enabled'], 'reason': s['reason'],
                'closed_trades': s['closed'], 'cash_after_realized_fees_usd': str(s['cash']),
                'closed_net_pnl_usd': str(s['net']), 'peak_observed_equity_usd': str(s['peak']),
                'processed_signals': len(s['done']), 'active_local_position': s['active'],
                'last_local_mark': mark, 'recent_events': last,
                'actual_broker_fills': False, 'broker_orders_submitted': 0,
                'official_strategy_performance': False}


def status(directory=RUN_DIR, path=DB, clock=now_utc):
    h = load_heartbeat(Path(directory))
    age = (clock()-ts(h['cycle_completed_utc'])).total_seconds() if h else None
    health = ('NO_HEARTBEAT' if age is None else 'STALE_HEARTBEAT' if not 0<=age<=STALE_AFTER else 'BLOCKED' if h['outcome']=='BLOCKED' else 'RECENT_CYCLE')
    return {'mode': 'AUTONOMOUS_LOCAL_QUOTE_PROXY', 'health':health,
            'heartbeat_age_seconds': age, 'heartbeat':h or None, 'local_ledger':read_local(path),
            'broker_order_submission_enabled':False, 'actual_broker_fills':False,
            'official_strategy_performance':False}


def launch_config(python, root, directory):
    return {'Label':LABEL,'ProgramArguments':[str(python),'-u','-m','broker.auto_supervisor','once'],
            'WorkingDirectory':str(root),'RunAtLoad':True,'StartInterval':INTERVAL,
            'StandardOutPath':str(directory/'stdout.log'),'StandardErrorPath':str(directory/'stderr.log'),
            'EnvironmentVariables':{'PYTHONUNBUFFERED':'1'}}


def configure():
    if sys.platform != 'darwin':
        raise RuntimeError('LaunchAgent configuration is for macOS only')
    # Preserve the virtualenv executable path (do not resolve its symlink).
    python=Path.home()/'.venvs/mnq-broker/bin/python'
    if not python.is_file() or not (ROOT/'.venv/bin/python').is_file():
        raise RuntimeError('Required broker and research virtual environments missing')
    target=Path.home()/'Library/LaunchAgents'/f'{LABEL}.plist'
    cfg=launch_config(python, ROOT, RUN_DIR)
    RUN_DIR.mkdir(parents=True,exist_ok=True)
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():
        with target.open('rb') as f:
            if plistlib.load(f)!=cfg:
                raise RuntimeError('Existing LaunchAgent differs; refusing overwrite')
    else:
        with target.open('xb') as f:
            plistlib.dump(cfg,f)
    print('LaunchAgent configured:',target)
    print('No job loaded, no local entry permission changed, no broker orders.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['once','status','configure'])
    cmd=p.parse_args().command
    if cmd=='configure':
        configure(); return
    if cmd=='status':
        print(json.dumps(status(),indent=2,allow_nan=False)); return
    try:
        result=cycle(Engine())
    except BlockingIOError:
        print('Supervisor already running; no concurrent cycle.',flush=True)
        return
    print(json.dumps(result,allow_nan=False),flush=True)
    if result['outcome']=='BLOCKED':
        raise SystemExit(2)

if __name__=='__main__':
    main()
