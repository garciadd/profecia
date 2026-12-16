"""Append one metrics line per completed epoch, preserving earlier output.

No batch progress, output clearing, notebook helpers or stream redirection.
"""
from collections import deque
import re
import time

_ANSI = re.compile(r'\x1b\[[0-?]*[ -/]*[@-~]')


class EpochProgress:
    def __init__(self, name, total):
        self.name = name
        self.total = total
        self.current = 0
        self.label = ''
        self.status = 'Checking searches and dependencies'
        self.last_epoch = ''
        self.pending = ''
        self.errors = deque(maxlen=50)
        self.started = time.monotonic()
        self.refresh()

    def refresh(self):
        heading = f'{self.name} · tarea {self.current}/{self.total}'
        if self.label:
            heading += ' · ' + self.label
        print(heading + ' | ' + self.status, flush=True)

    def phase(self, text):
        self.status = text
        self.refresh()

    def task(self, index, label):
        self._flush_pending()
        self.current = index
        self.label = label
        self.last_epoch = ''
        self.status = 'Starting fit; results after each epoch'
        self.refresh()

    def feed(self, text):
        self.pending += text
        parts = re.split(r'[\r\n]', self.pending)
        self.pending = parts.pop()
        for part in parts:
            self.line(part)

    def line(self, text):
        line = _ANSI.sub('', text).strip()
        if not line or re.search(r'\d{1,3}%\|', line):
            return
        self.errors.append(line)
        if 'MSE=' in line:
            self.last_epoch = line
            print(line, flush=True)
        elif 'checkpoint guardado' in line or 'Resuming ' in line or line.startswith(('Execution ·', 'Performance ·')):
            self.status = line
            print(line, flush=True)

    def _flush_pending(self):
        if self.pending:
            self.line(self.pending)
            self.pending = ''

    def finish(self, text='Completed'):
        self._flush_pending()
        self.status = text
        print(f'{self.name} · {text}', flush=True)

    def fail(self, message):
        self._flush_pending()
        self.status = message
        print(f'{self.name} · ERROR: {message}', flush=True)
