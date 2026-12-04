"""Capped, resumable orchestration of the frozen scene-partition and receptive-support expansion.

Adapted from the production gpu_parallel.py scheduler; scientific workers are
unchanged. Only this queue's process groups are signaled. Existing runs are not
read for state or modified. CPU limits are sampled process-group averages.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import time
import psutil

GIB = 1024**3


def verify_freeze(run, runtime):
    """Reject changed protocol/configuration/source before any worker starts."""
    from builder import sha256
    frozen = json.loads((Path(run)/'freeze.json').read_text())
    if Path(frozen['runtime']) != Path(runtime) or Path(frozen['run']) != Path(run):
        raise ValueError('Frozen runtime/run paths differ from this invocation')
    changed = [name for name, checksum in frozen['files'].items()
               if not Path(name).is_file() or sha256(name) != checksum]
    for name, record in frozen['prepared_data'].items():
        path = Path(name)
        expected_link = record.get('symlink_target')
        actual_link = os.readlink(path) if path.is_symlink() else None
        if actual_link != expected_link:
            changed.append(name)
        if not path.is_file():
            changed.append(name)
        elif path.stat().st_size != record['bytes'] or path.stat().st_mtime_ns != record['mtime_ns']:
            if sha256(path) != record['sha256']:
                changed.append(name)
    if changed:
        raise ValueError(f'Frozen source, protocol, configs, or data changed: {changed}')
    return frozen


def worker_environment(threads, backend='mps'):
    return {**cpu_environment(threads), 'DEVICE': backend, 'FORCE_CPU': '1' if backend=='cpu' else '0',
            'PYTHONDONTWRITEBYTECODE': '1', 'REVISION_MPS_MEMORY_GIB': '4'}


def timing_summary(run, state, workers):
    rows = []
    for ident, record in state.get('jobs', {}).items():
        path = Path(run)/'jobs'/ident/'done.json'
        if record.get('status') == 'completed' and path.exists():
            done = json.loads(path.read_text())
            rows.append((record.get('finished_at', ''), ident, float(done['seconds'])))
    rows.sort()
    pending = sum(r['status'] in ('pending', 'running') for r in state.get('jobs', {}).values())
    if not rows:
        return dict(completed_timed_jobs=0, remaining_jobs=pending,
                    eta_seconds=None, note='ETA becomes available after the first completed job.')
    median = statistics.median(row[2] for row in rows)
    conditions = {}
    for _, ident, seconds in rows:
        condition = state['jobs'][ident].get('metadata', {}).get('condition', 'unspecified')
        conditions.setdefault(condition, []).append(seconds)
    medians = {key: statistics.median(values) for key, values in conditions.items()}
    def condition_of(record):
        return record.get('metadata', {}).get('condition', 'unspecified')
    remaining = [record for record in state['jobs'].values()
                 if record['status'] in ('pending', 'running')]
    untimed = sorted({condition_of(record) for record in remaining} - set(medians))
    # Approximate elapsed work in active jobs; queue pauses and new competition
    # can change throughput, so this is a scheduling estimate, not a guarantee.
    now = datetime.now(timezone.utc)
    expected = sum(medians.get(condition_of(record), median) for record in remaining)
    elapsed = sum(min(medians.get(condition_of(r), median),
                      max(0., (now-datetime.fromisoformat(r['started_at'])).total_seconds()))
                  for r in remaining if r['status'] == 'running')
    estimate = max(0., expected-elapsed)/max(1, min(workers, pending))
    return dict(completed_timed_jobs=len(rows), remaining_jobs=pending,
                first_completed_job=rows[0][1], first_job_seconds=rows[0][2],
                median_job_seconds=median, eta_seconds=estimate,
                median_job_seconds_by_condition=medians, untimed_conditions=untimed,
                note='Estimated from whole-job wall times within each size and current worker count. '
                     'Untimed sizes provisionally use the pooled median; estimates become more '
                     'informative after every size has finished a job. Concurrency, pauses, and '
                     'shared-machine load affect actual completion.')


def stamp():
    return datetime.now(timezone.utc).isoformat()


def alive(info):
    try:
        p = psutil.Process(info['pid'])
        return abs(p.create_time()-info['create_time']) < .001 and p.status() != psutil.STATUS_ZOMBIE
    except psutil.Error:
        return False


class ParallelQueue:
    def __init__(self, a):
        self.a = a
        self.root = Path(a.run)/'queue'
        self.root.mkdir(parents=True, exist_ok=True)
        for name in ('logs', 'gpu', 'scheduler_sessions'):
            (self.root/name).mkdir(exist_ok=True)
        self.jobs = read_manifest(Path(a.run)/'manifest.json')
        self.active = {}
        self.stop = False
        self.started = self.last = time.monotonic()
        self.credit, self.previous, self.cpu_total = a.cpu_cores*.2, {}, 0.
        self.launched = 0
        self.session_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'-'+str(os.getpid())

    def save(self):
        self.state.update(updated_at=stamp(), active_jobs=list(self.active),
                          active_job=next(iter(self.active), None))
        self.state['timing'] = timing_summary(self.a.run, self.state, self.a.workers)
        atomic_json(self.root/'status.json', self.state)

    def event(self, event, **kw):
        with (self.root/'events.jsonl').open('a') as f:
            f.write(json.dumps(dict(time=stamp(), event=event, session=self.session_id, **kw))+'\n')

    def stopping(self):
        return self.stop or (self.root/'stop.request').exists()

    def signal_stop(self, *_):
        self.stop = True

    def launch(self, job):
        ident = job['id']
        rec = self.state['jobs'][ident]
        progress = self.root/'gpu'/f'{ident}.json'
        progress.unlink(missing_ok=True)
        log = (self.root/'logs'/f'{ident}.log').open('a')
        env = {**worker_environment(self.a.threads, getattr(self.a,'backend','mps')), 'REVISION_PROGRESS_PATH': str(progress)}
        # CPU priority is lowered without putting Metal work in background QoS.
        command = ['/usr/bin/nice', '-n', '10', *job['command']]
        proc = None
        try:
            proc = subprocess.Popen(command, cwd=self.a.runtime, env=env,
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True, close_fds=True)
            group = ProcessGroup(proc.pid)
        except Exception:
            if proc is not None:
                try: ProcessGroup(proc.pid).terminate()
                except psutil.Error: pass
            raise
        finally:
            log.close()
        self.active[ident] = dict(process=proc, group=group, stopped=False)
        self.launched += 1
        rec.update(status='running', attempts=rec.get('attempts', 0)+1,
                   started_at=stamp(), finished_at=None, reason=None,
                   worker=dict(pid=proc.pid, create_time=group.created),
                   scheduler_session=self.session_id)
        self.save()
        self.event('started', job_id=ident, worker_pid=proc.pid)

    def finish(self, ident, reason=None, interrupted=False):
        w = self.active[ident]
        w['group'].terminate()
        rc = w['process'].wait(timeout=5)
        rec = self.state['jobs'][ident]
        status = 'pending' if interrupted else 'failed' if reason or rc != 0 else 'completed'
        rec.update(status=status, worker=None, finished_at=stamp(), returncode=rc,
                   reason=reason or (f'Exit {rc}' if rc else None))
        del self.active[ident]
        self.event('finished', job_id=ident, status=status, reason=rec['reason'])
        self.save()

    def sample(self, user_paused=False):
        now = time.monotonic()
        delta, rss_total, mps_total, current = 0., 0, 0, {}
        over = []
        for ident, w in self.active.items():
            rss, cpu = 0, 0.
            for p in w['group'].members():
                try:
                    key = (p.pid, p.create_time())
                    t = p.cpu_times()
                    current[key] = t.user+t.system
                    delta += max(0., current[key]-self.previous.get(key, 0.))
                    cpu += current[key]
                    rss += p.memory_info().rss
                except psutil.Error:
                    pass
            mps = 0
            path = self.root/'gpu'/f'{ident}.json'
            if path.exists():
                try: mps = json.loads(path.read_text()).get('driver_allocated_bytes', 0)
                except (ValueError, OSError): pass
            rss_total += rss
            mps_total += mps
            self.state['jobs'][ident]['resources'] = dict(rss_bytes=rss, cpu_seconds=cpu,
                mps_driver_bytes_last_reported=mps)
            self.state['jobs'][ident]['worker']['known_members'] = w['group'].known.copy()
            if rss > self.a.worker_memory_gib*GIB or mps > 4*GIB:
                over.append(ident)
        self.credit = min(self.a.cpu_cores*.2, self.credit+(now-self.last)*self.a.cpu_cores)-delta
        self.cpu_total += delta
        self.last, self.previous = now, current
        vm = psutil.virtual_memory()
        reasons = (['user'] if user_paused else []) + (['cpu_budget'] if self.credit < 0 else [])
        for w in self.active.values():
            if reasons and not w['stopped']:
                w['stopped'] = w['group'].send(signal.SIGSTOP)
            elif not reasons and w['stopped']:
                w['group'].send(signal.SIGCONT)
                w['stopped'] = False
        # Reserve RSS plus the full MPS allowance per active worker. This is
        # deliberately conservative because unified-memory accounting overlaps.
        reservation = len(self.active)*(self.a.worker_memory_gib+4)*GIB
        self.state['resources'] = dict(rss_bytes=rss_total,
            mps_driver_bytes_last_reported=mps_total, reserved_memory_bytes=reservation,
            cpu_seconds=self.cpu_total, average_cpu_cores=self.cpu_total/max(.2, now-self.started),
            cpu_cap_cores=self.a.cpu_cores, available_memory_bytes=vm.available,
            paused_for=reasons, admission_blocked_memory=vm.available < .25*vm.total)
        # A severe pressure event releases a worker, rather than pausing retained
        # allocations indefinitely. Its saved models remain reusable on restart.
        if vm.available < max(4*GIB, .10*vm.total) and self.active:
            largest = max(self.active, key=lambda k:self.state['jobs'][k]['resources']['rss_bytes'])
            self.finish(largest, 'Severe system memory pressure; restart to resume', interrupted=True)
            self.stop = True
        for ident in over:
            if ident in self.active:
                self.finish(ident, 'Per-worker RSS/MPS memory limit exceeded')

    def dispatch(self):
        if (self.root/'pause.request').exists():
            return
        vm = psutil.virtual_memory()
        if vm.available < .25*vm.total:
            return
        for job in self.jobs:
            if len(self.active) >= self.a.workers:
                break
            if self.a.max_jobs and self.launched >= self.a.max_jobs:
                break
            if (len(self.active)+1)*(self.a.worker_memory_gib+4) > self.a.memory_gib:
                break
            rec = self.state['jobs'][job['id']]
            if rec['status'] != 'pending':
                continue
            deps = [self.state['jobs'][k]['status'] for k in job.get('depends_on', [])]
            allow_failed = job.get('allow_failed_dependencies', False)
            if 'failed' in deps and not allow_failed:
                rec.update(status='failed', reason='Required dependency failed', finished_at=stamp())
            elif all(s == 'completed' or (s == 'failed' and allow_failed) for s in deps):
                self.launch(job)

    def run(self):
        verify_freeze(self.a.run, self.a.runtime)
        with (self.root/'.lock').open('a+') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            path = self.root/'status.json'
            if path.exists():
                self.state = json.loads(path.read_text())
                if self.state['manifest_sha256'] != digest(self.jobs):
                    raise ValueError('Frozen manifest changed')
            else:
                self.state = dict(manifest_sha256=digest(self.jobs), created_at=stamp(),
                    jobs={j['id']:dict(status='pending', attempts=0, metadata=j.get('metadata', {})) for j in self.jobs})
            retried = set()
            for ident, rec in self.state['jobs'].items():
                if rec['status'] == 'running':
                    info = rec.get('worker')
                    if info:
                        g = ProcessGroup(info['pid'], info['create_time'])
                        g.known.update({int(k):v for k,v in info.get('known_members', {}).items()})
                        g.terminate()
                    rec.update(status='pending', worker=None)
                elif self.a.retry_failed and rec['status'] == 'failed':
                    rec.update(status='pending', reason=None)
                    retried.add(ident)
            for job in self.jobs:
                if job.get('allow_failed_dependencies') and set(job.get('depends_on', [])) & retried:
                    self.state['jobs'][job['id']].update(status='pending', reason='Refresh after retry')
            limits = dict(workers=self.a.workers, cpu_cores=self.a.cpu_cores, threads=self.a.threads,
                worker_memory_gib=self.a.worker_memory_gib, mps_driver_memory_gib=4,
                aggregate_reserved_memory_gib=self.a.memory_gib, min_available_memory_fraction=.25,
                training_backend=getattr(self.a,'backend','mps'), analysis_backend='cpu', cpu_nice=10, metal_background_qos=False)
            self.state.update(queue_state='running', limits=limits, scheduler_session=self.session_id)
            self.session = dict(started_at=stamp(), limits=limits, max_jobs=self.a.max_jobs,
                source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                initial_counts=dict(Counter(r['status'] for r in self.state['jobs'].values())))
            atomic_json(self.root/'scheduler_sessions'/f'{self.session_id}.json', self.session)
            (self.root/'stop.request').unlink(missing_ok=True)
            atomic_json(self.root/'pid.json', dict(pid=os.getpid(), create_time=psutil.Process().create_time()))
            for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
                signal.signal(sig, self.signal_stop)
            self.save()
            last_save = 0.
            try:
                while not self.stopping():
                    self.sample((self.root/'pause.request').exists())
                    for ident, w in list(self.active.items()):
                        if w['process'].poll() is not None:
                            self.finish(ident)
                    if self.stopping():
                        break
                    self.dispatch()
                    self.state['queue_state'] = 'paused' if (self.root/'pause.request').exists() else 'running'
                    pending = any(r['status']=='pending' for r in self.state['jobs'].values())
                    if not self.active and (not pending or (self.a.max_jobs and self.launched>=self.a.max_jobs)):
                        break
                    if time.monotonic()-last_save > 5:
                        self.save()
                        last_save = time.monotonic()
                    time.sleep(.1)
            finally:
                for ident in list(self.active):
                    self.finish(ident, 'Supervisor stopped; saved models retained', interrupted=True)
                counts = dict(Counter(r['status'] for r in self.state['jobs'].values()))
                self.state['queue_state'] = 'stopped' if counts.get('pending') else 'completed_with_failures' if counts.get('failed') else 'completed'
                self.save()
                self.session.update(finished_at=stamp(), wall_seconds=time.monotonic()-self.started,
                    launched=self.launched, final_counts=counts, cpu_seconds=self.cpu_total)
                atomic_json(self.root/'scheduler_sessions'/f'{self.session_id}.json', self.session)
                (self.root/'pid.json').unlink(missing_ok=True)
            return int(bool(counts.get('failed')))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('action', choices=['run', 'start', 'status', 'pause', 'resume', 'stop'])
    p.add_argument('--run', required=True)
    p.add_argument('--runtime', required=True)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--cpu-cores', type=float, default=6)
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--worker-memory-gib', type=float, default=4)
    p.add_argument('--memory-gib', type=float, default=32)
    p.add_argument('--max-jobs', type=int, default=0)
    p.add_argument('--retry-failed', action='store_true')
    a = p.parse_args()
    if not 1 <= a.workers <= 4 or not 0 < a.cpu_cores <= 6 or not 1 <= a.threads <= 2 or not 0 < a.worker_memory_gib <= 4 or not a.workers*(a.worker_memory_gib+4) <= a.memory_gib <= 32 or a.max_jobs<0:
        p.error('Invalid worker count or resource budget')
    a.run, a.runtime = str(Path(a.run).resolve()), str(Path(a.runtime).resolve())
    a.backend=json.loads((Path(a.run)/'protocol.json').read_text())['training'].get('training_device','mps')
    sys.path.insert(0, a.runtime)
    global atomic_json, digest, ProcessGroup, cpu_environment, read_manifest
    from revision.common import atomic_json, digest
    from revision.resource_limits import ProcessGroup, cpu_environment
    from revision.queue import read_manifest
    root = Path(a.run)/'queue'
    root.mkdir(parents=True, exist_ok=True)
    if a.action == 'run':
        return ParallelQueue(a).run()
    if a.action == 'start':
        verify_freeze(a.run, a.runtime)
        pidfile = root/'pid.json'
        if pidfile.exists() and alive(json.loads(pidfile.read_text())):
            print('Supervisor already running'); return 0
        command = [sys.executable, str(Path(__file__).resolve()), 'run', '--run', a.run, '--runtime', a.runtime,
            '--workers', str(a.workers), '--cpu-cores', str(a.cpu_cores), '--threads', str(a.threads),
            '--worker-memory-gib', str(a.worker_memory_gib), '--memory-gib', str(a.memory_gib),
            '--max-jobs', str(a.max_jobs)]
        if a.retry_failed: command.append('--retry-failed')
        with (root/'supervisor.log').open('a') as log:
            proc = subprocess.Popen(command, cwd=a.runtime, env=worker_environment(a.threads,a.backend),
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True, close_fds=True)
        for _ in range(100):
            if proc.poll() is not None:
                raise RuntimeError(f'Supervisor exited with {proc.returncode}; inspect {root / "supervisor.log"}')
            if pidfile.exists() and json.loads(pidfile.read_text()).get('pid') == proc.pid:
                print('Started concurrent supervisor', proc.pid)
                return 0
            time.sleep(.1)
        raise RuntimeError(f'Supervisor startup not confirmed; inspect {root / "supervisor.log"}')
    elif a.action == 'status':
        if not (root/'status.json').exists():
            jobs = read_manifest(Path(a.run)/'manifest.json')
            print(json.dumps(dict(queue_state='not_started', counts={'pending': len(jobs)}), indent=2))
            return 0
        s = json.loads((root/'status.json').read_text())
        s['timing'] = timing_summary(a.run, s, s.get('limits', {}).get('workers', a.workers))
        print(json.dumps({**{k:v for k,v in s.items() if k not in ('jobs',)},
            'counts':dict(Counter(r['status'] for r in s['jobs'].values()))}, indent=2))
    elif a.action == 'resume':
        (root/'pause.request').unlink(missing_ok=True)
    else:
        (root/f'{a.action}.request').touch()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
