"""SQLite response journal; a paid response is durable before it is validated/exported."""
from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def process_lock(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.with_suffix(path.suffix+'.lock').open('a+b')
    handle.seek(0)
    handle.write(b'0')
    handle.flush()
    handle.seek(0)
    try:
        if __import__('os').name == 'nt':
            import msvcrt
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        raise RuntimeError('Another process owns this checkpoint. Use its completed output or wait for it to finish.') from None
    try:
        yield
    finally:
        handle.close()


class Checkpoint:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(path, check_same_thread=False)
        self.lock = threading.RLock()
        self.connection.execute('PRAGMA journal_mode=WAL')
        self.connection.execute('PRAGMA synchronous=FULL')
        self.connection.executescript('''
            CREATE TABLE IF NOT EXISTS requests (
                key TEXT PRIMARY KEY, state TEXT NOT NULL, response TEXT,
                context TEXT, usage TEXT, error TEXT);
            CREATE TABLE IF NOT EXISTS token_counts (key TEXT PRIMARY KEY, tokens INTEGER NOT NULL);
            CREATE TABLE IF NOT EXISTS remote_cache (
                key TEXT PRIMARY KEY, state TEXT NOT NULL, name TEXT, expires REAL, tokens INTEGER DEFAULT 0);
        ''')
        self.connection.commit()

    def request(self, key):
        with self.lock:
            row = self.connection.execute('SELECT state,response,context,usage,error FROM requests WHERE key=?', (key,)).fetchone()
            return dict(zip(('state', 'response', 'context', 'usage', 'error'), row)) if row else None

    def save_request(self, key, state, *, response=None, context=None, usage=None, error=None):
        with self.lock, self.connection:
            self.connection.execute('''INSERT INTO requests(key,state,response,context,usage,error)
                VALUES(?,?,?,?,?,?) ON CONFLICT(key) DO UPDATE SET state=excluded.state,
                response=COALESCE(excluded.response,requests.response), context=COALESCE(excluded.context,requests.context),
                usage=COALESCE(excluded.usage,requests.usage), error=excluded.error''',
                (key, state, json.dumps(response, ensure_ascii=False) if response is not None else None,
                 context, json.dumps(usage) if usage is not None else None, error))

    def count(self, key, value=None):
        with self.lock:
            if value is not None:
                with self.connection:
                    self.connection.execute('INSERT OR REPLACE INTO token_counts VALUES(?,?)', (key, value))
                return value
            row = self.connection.execute('SELECT tokens FROM token_counts WHERE key=?', (key,)).fetchone()
            return row[0] if row else None

    def remote(self, key, value=None):
        with self.lock:
            if value is not None:
                with self.connection:
                    self.connection.execute('INSERT OR REPLACE INTO remote_cache(key,state,name,expires,tokens) VALUES(?,?,?,?,?)',
                                            (key, value['state'], value.get('name'), value.get('expires', 0), value.get('tokens', 0)))
                return value
            row = self.connection.execute('SELECT state,name,expires,tokens FROM remote_cache WHERE key=?', (key,)).fetchone()
            return dict(zip(('state', 'name', 'expires', 'tokens'), row)) if row else None

    def close(self):
        self.connection.close()
