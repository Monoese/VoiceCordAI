"""One private SQLite file. A connection never leaves its own worker thread."""

import asyncio
import os
import sqlite3
import stat
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

type Migrations = tuple[tuple[str, ...] | None, ...]


async def joined[T](work: asyncio.Future[T]) -> T:
    cancelled = False
    while not work.done():
        try:
            await asyncio.shield(work)
        except asyncio.CancelledError:
            cancelled = True
    if cancelled:
        work.exception()
        raise asyncio.CancelledError
    return work.result()


class DatabaseBusy(sqlite3.OperationalError):
    pass


class Database:
    def __init__(self):
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="storage")
        self._db: sqlite3.Connection | None = None

    async def _submit[T](self, fn: Callable[[], T]) -> T:
        return await joined(
            asyncio.get_running_loop().run_in_executor(self._worker, fn)
        )

    @classmethod
    async def open(cls, folder: Path, migrations: Migrations) -> "Database":
        database = cls()
        try:
            await database._submit(lambda: database._open(folder, migrations))
        except BaseException as exc:
            await database.aclose()
            if isinstance(exc, sqlite3.OperationalError) and exc.sqlite_errorcode in (
                sqlite3.SQLITE_BUSY,
                sqlite3.SQLITE_LOCKED,
            ):
                raise DatabaseBusy from None
            raise
        return database

    def _open(self, folder: Path, migrations: Migrations) -> None:
        folder.mkdir(mode=0o700, exist_ok=True)
        info = folder.lstat()
        if (
            not stat.S_ISDIR(info.st_mode)
            or info.st_uid != os.getuid()
            or stat.S_IMODE(info.st_mode) != 0o700
        ):
            raise PermissionError
        path = folder / "bot.db"
        try:
            fd = os.open(
                path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600
            )
        except FileExistsError:
            info = path.lstat()
            if (
                not stat.S_ISREG(info.st_mode)
                or info.st_uid != os.getuid()
                or info.st_nlink != 1
                or stat.S_IMODE(info.st_mode) != 0o600
            ):
                raise PermissionError from None
            new = not info.st_size
        else:
            os.close(fd)
            new = True
        db = self._db = sqlite3.connect(
            path.as_uri() + "?mode=rw", uri=True, timeout=0, isolation_level=None
        )
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("PRAGMA locking_mode=EXCLUSIVE")
        db.execute("PRAGMA synchronous=FULL")
        db.execute("BEGIN EXCLUSIVE")
        version = db.execute("PRAGMA user_version").fetchone()[0]
        if (not new and version == 0) or not 0 <= version <= len(migrations):
            raise ValueError("Unsupported database")
        if db.execute("PRAGMA quick_check").fetchone()[0] != "ok":
            raise ValueError("Invalid database")
        if db.execute("PRAGMA journal_mode").fetchone()[0] != "delete":
            raise ValueError("Unexpected journal mode")
        with db:
            for i, statements in enumerate(migrations[version:], version + 1):
                if (
                    statements is None
                ):  # A migration that needs the complete guild list.
                    break
                for statement in statements:
                    db.execute(statement)
                db.execute(f"PRAGMA user_version={i}")

    async def run[T](self, fn: Callable[[sqlite3.Connection], T]) -> T:
        def work() -> T:
            assert self._db is not None
            return fn(self._db)

        return await self._submit(work)

    async def transaction[T](self, fn: Callable[[sqlite3.Connection], T]) -> T:
        def write(db: sqlite3.Connection) -> T:
            db.execute("BEGIN IMMEDIATE")
            with db:
                return fn(db)

        return await self.run(write)

    async def aclose(self) -> None:
        try:
            if self._db is not None:
                await self._submit(self._db.close)
                self._db = None
        finally:
            self._worker.shutdown(wait=False)
