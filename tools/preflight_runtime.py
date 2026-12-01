"""Read-only runtime/SQL readiness; safe to run even when the models are missing."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def probe_sql() -> dict:
    try:
        import pyodbc
        from app.config import get_sql_settings
        cfg = get_sql_settings()
        installed = pyodbc.drivers()
        drivers = [x for x in installed if "ODBC Driver" in x and "SQL Server" in x]
        if not drivers:
            return {"status": "missing_odbc_driver", "installed_drivers": installed}
        driver = drivers[-1]
        # Safe config-based driver connection; no password ever written to report.
        connection = f"DRIVER={{{driver}}};SERVER={{{cfg['server']}}};DATABASE={{{cfg['database']}}};"
        if cfg['trusted_connection']:
            connection += "Trusted_Connection=yes;"
        else:
            connection += f"UID={{{cfg['username']}}};PWD={{{cfg['password']}}};"
        # Local coursework setups may use a self-signed TLS cert.
        connection += "TrustServerCertificate=yes;Connection Timeout=3;"
        with pyodbc.connect(connection, timeout=3) as cn:
            val = cn.cursor().execute("SELECT 1").fetchone()
        return {"status": "connected" if val and val[0] == 1 else "query_failed", "driver": driver,
                "server": cfg['server'], "database": cfg['database']}
    except Exception as exc:
        # Sanitise to avoid leaking SQL credentials in errors, including ODBC connection errors.
        msg = str(exc)
        try:
            from app.config import get_sql_settings
            secret = get_sql_settings().get('password', '')
            if secret:
                msg = msg.replace(secret, "[REDACTED]")
        except Exception:
            pass
        return {"status": "not_connected", "error": msg[:400]}


def make_report(check_sql: bool = False) -> dict:
    from tools.audit_demo_release import report as base_report
    result = base_report()
    result['python'] = sys.version.split()[0]
    result['windows'] = sys.platform == 'win32'
    if check_sql:
        result['sql_readonly_probe'] = probe_sql()
    else:
        result['sql_readonly_probe'] = {"status": "not_requested"}
    result['warning'] = "Present model != model loads != model performs accurately. No synthetic plate characters."
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sql", action="store_true", help="Read-only SELECT 1 connection test")
    parser.add_argument("--output", default="outputs/FINAL_PREFLIGHT.json")
    args = parser.parse_args(argv)
    data = make_report(check_sql=args.sql)
    dest = Path(args.output)
    if not dest.is_absolute():
        dest = ROOT / dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    for name, item in data['weights'].items():
        print(f"[{'FOUND' if item['present'] else 'MISSING'}] {name}: {item['file']}")
    print("CUDA:", data['cuda'])
    print("SQL:", data['sql_readonly_probe']['status'])
    print("Report:", dest)
    return 0 if all(data['source_files'].values()) else 2


if __name__ == '__main__':
    raise SystemExit(main())
