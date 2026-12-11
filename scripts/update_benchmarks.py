# =====================================================================
# Total Returns Index (TRI) history from niftyindices.com, one calendar year per request.
#   raw pieces : data/benchmarks/raw/<name>/<name>_<YYYY>.csv   (date, close)  - never deleted
#   merged file: data/benchmarks/<name>.csv                     (date, close)  - read by Phase 1 and Phase 3
# Past years are downloaded once; the current year is refreshed on every run.
# =====================================================================
import argparse
import json
import sys
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline_common import DATA_DIR, LOG_DIR, assert_inside_project, atomic_write_csv, setup_logging, with_retry  # noqa: E402

BENCHMARK_DIR = DATA_DIR / "benchmarks"
RAW_BENCHMARK_DIR = BENCHMARK_DIR / "raw"


@dataclass(frozen=True)
class IndexSpec:
    name: str            # file / folder name used by Phase 1 and Phase 3
    index_name: str      # exact name on niftyindices.com
    first_year: int = 2016


INDICES = {
    "nifty100_ew_tri": IndexSpec("nifty100_ew_tri", "NIFTY100 EQUAL WEIGHT"),
    "nifty100_tri": IndexSpec("nifty100_tri", "NIFTY 100"),
}


class NiftyIndicesClient:
    """POSTs the same request the 'Historical Data -> Total Returns Index' page sends, one year at a time.
    The site needs a browser-like session (cookies from a first GET). Its reply has come in several
    shapes over time ({"d": "<json string>"}, {"d": [...]}, a plain JSON list); records() accepts all of them.
    If a reply cannot be parsed, it is saved to logs/niftyindices_last_response.txt for diagnosis."""

    HOME = "https://www.niftyindices.com/reports/historical-data"
    ENDPOINTS = (                                     # current path first; the old .aspx path is only a fallback
        "https://www.niftyindices.com/Backpage/getTotalReturnIndexString",
        "https://www.niftyindices.com/Backpage.aspx/getTotalReturnIndexString",
    )
    HEADERS = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
                      "Chrome/120.0 Safari/537.36",
        "Accept": "application/json, text/javascript, */*; q=0.01",
        "Content-Type": "application/json; charset=UTF-8",
        "X-Requested-With": "XMLHttpRequest",
        "Origin": "https://www.niftyindices.com",
        "Referer": HOME,
    }
    DUMP_FILE = LOG_DIR / "niftyindices_last_response.txt"

    def __init__(self, logger, timeout=30, pause=1.0, tries=3, session=None):
        self.logger, self.timeout, self.pause, self.tries = logger, timeout, pause, tries
        if session is None:
            import requests                                        # installed with nselib
            session = requests.Session()
        self.s = session
        self.s.headers.update(self.HEADERS)
        self._warm = False
        self._endpoint = None
        self._last_text = ""

    def _warm_up(self):
        if not self._warm:
            self.s.get(self.HOME, timeout=self.timeout)          # sets the session cookies
            self._warm = True

    @staticmethod
    def payload(index_name: str, start: date, end: date) -> dict:
        d = lambda x: x.strftime("%d-%b-%Y")                     # e.g. 01-Jan-2016
        cinfo = {"name": index_name, "startDate": d(start), "endDate": d(end), "indexName": index_name}
        return {"cinfo": json.dumps(cinfo, separators=(",", ":")).replace('"', "'")}

    @staticmethod
    def records(body) -> list:
        """Unwrap every reply shape the site has used into a list of row dicts."""
        for _ in range(4):
            if isinstance(body, list):
                return body
            if isinstance(body, dict):
                key = next((k for k in ("d", "data", "Data") if k in body), None)
                if key is None:
                    return [body]                                 # a single row
                body = body[key]
                continue
            if isinstance(body, (str, bytes)):
                text = body.decode() if isinstance(body, bytes) else body
                text = text.strip()
                if not text:
                    return []
                try:
                    body = json.loads(text)
                except json.JSONDecodeError:
                    body = json.loads(text.replace("'", '"'))     # single-quoted pseudo-JSON
                continue
            break
        raise ValueError(f"unexpected reply type {type(body).__name__}")

    @classmethod
    def parse(cls, body) -> pd.DataFrame:
        """reply -> DataFrame(date, close), close = Total Returns Index level."""
        df = pd.DataFrame.from_records(cls.records(body))
        if df.empty:
            return pd.DataFrame(columns=["date", "close"])
        cols = {c: str(c).replace(" ", "").replace("_", "").lower() for c in df.columns}
        dcol = next(c for c, k in cols.items() if "date" in k)
        num = {c: pd.to_numeric(df[c].astype(str).str.replace(",", "", regex=False).str.strip(), errors="coerce")
               for c in df.columns if c != dcol}
        pref = [c for c, k in cols.items() if c != dcol and any(t in k for t in ("totalreturn", "tri"))]
        pref += [c for c, k in cols.items() if c != dcol and "close" in k]
        vcol = next(c for c in pref + list(num) if num[c].notna().mean() > 0.9)
        out = pd.DataFrame({
            "date": pd.to_datetime(df[dcol].astype(str).str.strip(), format="mixed", dayfirst=True, errors="coerce"),
            "close": num[vcol],
        })
        return out.dropna().query("close > 0").drop_duplicates("date").sort_values("date").reset_index(drop=True)

    def _post(self, url, body):
        r = self.s.post(url, json=body, timeout=self.timeout)
        r.raise_for_status()
        self._last_text = r.text
        return r.text                                              # parsed by records(), whatever its shape

    def _dump(self, url, err):
        try:
            self.DUMP_FILE.parent.mkdir(parents=True, exist_ok=True)
            self.DUMP_FILE.write_text(f"{url}\n{type(err).__name__}: {err}\n\n{self._last_text[:20000]}", encoding="utf-8")
        except Exception:
            pass

    def fetch(self, index_name: str, start: date, end: date) -> pd.DataFrame:
        self._warm_up()
        body = self.payload(index_name, start, end)
        errors = []
        for url in ([self._endpoint] if self._endpoint else self.ENDPOINTS):
            try:
                text = with_retry(self._post, url, body, tries=self.tries,
                                  what=f"{index_name} {start.year}", logger=self.logger)
            except Exception as e:                                 # network / HTTP error -> next endpoint
                errors.append(f"{url.rsplit('/', 2)[-2]}: {type(e).__name__}: {e}")
                continue
            try:
                df = self.parse(text)
            except Exception as e:                                 # answered, but in an unknown format
                self._dump(url, e)
                errors.append(f"{url.rsplit('/', 2)[-2]}: cannot parse reply ({type(e).__name__}: {e}); "
                              f"raw reply saved to {self.DUMP_FILE}")
                continue
            self._endpoint = url                                   # stick to the endpoint that works
            time.sleep(self.pause)
            return df
        raise RuntimeError(f"niftyindices.com did not return {index_name} {start}..{end}: " + " | ".join(errors))


class TRIBenchmarkUpdater:
    """Yearly raw pieces -> validated merged file. Never deletes a raw piece."""

    MIN_ROWS_FULL_YEAR = 200        # NSE has ~245-250 sessions a year

    def __init__(self, spec: IndexSpec, client, logger, raw_root=RAW_BENCHMARK_DIR, out_dir=BENCHMARK_DIR):
        self.spec, self.client, self.logger = spec, client, logger
        self.raw = Path(raw_root) / spec.name
        self.out = Path(out_dir) / f"{spec.name}.csv"

    def piece(self, year: int) -> Path:
        return self.raw / f"{self.spec.name}_{year}.csv"

    def download(self, end: date, refresh_current: bool = True) -> list:
        assert_inside_project(self.raw).mkdir(parents=True, exist_ok=True)
        done = []
        for year in range(self.spec.first_year, end.year + 1):
            p = self.piece(year)
            if p.exists() and not (refresh_current and year == end.year):
                continue                                          # past years never change
            df = self.client.fetch(self.spec.index_name, date(year, 1, 1), min(date(year, 12, 31), end))
            if df.empty:
                self.logger.warning(f"{self.spec.name} {year}: no rows returned (check the index name on niftyindices.com)")
                continue
            atomic_write_csv(df, p, date_format="%Y-%m-%d")
            done.append(year)
            self.logger.info(f"{self.spec.name} {year}: {len(df)} rows -> {p.name}")
        return done

    def merge(self, end: date) -> pd.DataFrame:
        files = sorted(self.raw.glob("*.csv"))
        if not files:
            raise FileNotFoundError(f"no raw pieces in {self.raw}")
        parts = []
        for f in files:                                         # also accepts manual downloads from the website
            b = pd.read_csv(f, encoding="utf-8-sig")
            b.columns = [str(c).strip().lower() for c in b.columns]
            dcol = next(c for c in b.columns if "date" in c)
            num = {c: pd.to_numeric(b[c].astype(str).str.replace(",", "", regex=False), errors="coerce")
                   for c in b.columns if c != dcol}
            pref = [c for c in num if any(k in c for k in ("total return", "tri", "close", "value"))]
            vcol = next(c for c in pref + list(num) if num[c].notna().mean() > 0.9)
            parts.append(pd.DataFrame({"date": pd.to_datetime(b[dcol].astype(str).str.strip(), format="mixed",
                                                              dayfirst=True, errors="coerce"), "close": num[vcol]}))
        m = (pd.concat(parts).dropna().query("close > 0").sort_values("date")
             .drop_duplicates("date", keep="last").reset_index(drop=True))
        self.validate(m, end)
        atomic_write_csv(m, self.out, date_format="%Y-%m-%d")
        self.logger.info(f"{self.spec.name}: {len(m)} rows {m['date'].min().date()} -> {m['date'].max().date()} -> {self.out}")
        return m

    def validate(self, m: pd.DataFrame, end: date):
        per_year = m.groupby(m["date"].dt.year).size()
        thin = {int(y): int(n) for y, n in per_year.items()
                if self.spec.first_year <= y < end.year and n < self.MIN_ROWS_FULL_YEAR}
        missing = [y for y in range(self.spec.first_year, end.year + 1) if y not in per_year.index]
        jumps = m.loc[m["close"].pct_change().abs() > 0.10, "date"].dt.date.tolist()
        if missing:
            raise ValueError(f"{self.spec.name}: years missing {missing} - rerun, or drop the yearly CSV from "
                             f"niftyindices.com into {self.raw}")
        if thin:
            self.logger.warning(f"{self.spec.name}: years with few rows {thin} (partial download?)")
        if jumps:
            self.logger.warning(f"{self.spec.name}: daily moves > 10% on {jumps[:10]} - check (COVID Mar-2020 is genuine)")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Download NIFTY TRI history year by year into data/benchmarks/raw")
    ap.add_argument("--indices", nargs="+", default=list(INDICES), choices=list(INDICES))
    ap.add_argument("--end-date", default=None, help="YYYY-MM-DD (default today)")
    ap.add_argument("--merge-only", action="store_true", help="no download: merge the CSVs already in raw/")
    args = ap.parse_args(argv)
    logger = setup_logging("update_benchmarks")
    end = date.fromisoformat(args.end_date) if args.end_date else date.today()
    client = None if args.merge_only else NiftyIndicesClient(logger)
    ok = True
    for name in args.indices:
        up = TRIBenchmarkUpdater(INDICES[name], client, logger)
        try:
            if client is not None:
                up.download(end)
            up.merge(end)
        except Exception as e:
            ok = False
            logger.error(f"{name}: {type(e).__name__}: {e}")
    logger.info("BENCHMARK UPDATE " + ("PASSED" if ok else "FAILED (other phases still run; benchmark is optional)"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
