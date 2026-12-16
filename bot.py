# ============ code4 v6 : CODE finds the setups, MODELS only veto/rank, ONE trade at a time ============
# Self-contained (does NOT need code1). Needs: requests, numpy. Run in Jupyter, stop with the interrupt button.
#
#   Setup engine (pure code, closed candles only, hierarchy: regime -> level -> trigger -> cost-aware risk)
#     1 SWEEP_RECLAIM  liquidity sweep of a swing/prev-day level + close back inside (stop beyond the sweep, target = opposing liquidity)
#     2 TREND_PULLBACK 1h/4h trend + 15m pullback to EMA21 that holds EMA50 + momentum re-trigger
#     3 RANGE_REVERT   1h ranging (low ADX) + 15m close back inside the VWAP -2/+2 sigma band, target = VWAP
#   Every setup must pass: HTF regime, BTC shock filter, net R:R after fees+spread, stop sizing by ATR, score >= MIN_SCORE
#   Models:  SCOUT1-4 (review the code candidates, pick the best or NO_SIGNAL) -> FLOW1-4 (order flow on the picks)
#            + MARKET (BTC / correlation) -> JUDGE (chooses ONE or NO_TRADE; entry/SL/TP always come from code).
#   NO_SIGNAL is the normal outcome. Risk controls: loss streak pause, daily cap, per-symbol cooldown, breakeven stop at +1R.
import os, re, json, time, math, requests, threading
from collections import Counter
from datetime import datetime
from zoneinfo import ZoneInfo
from concurrent.futures import ThreadPoolExecutor, wait
import numpy as np

if "STOP" in globals():
    try: STOP.set()
    except Exception: pass
RUN_ID = globals().get("RUN_ID", 0) + 1          # older threads compare against this and exit
STOP = threading.Event()

# ---------------- settings ----------------
NVIDIA_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
DEFAULT_MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"
SCOUT_GROUPS = 4
FLOW_GROUPS  = 4
MARKET_ENABLED = True

MODELS = {
    "SCOUT1": "nvidia/nemotron-3-ultra-550b-a55b",
    "SCOUT2": "nvidia/nemotron-3-ultra-550b-a55b",
    "FLOW1":  "nvidia/nemotron-3.5-super-vl-120b-a12b",
    "FLOW2":  "nvidia/nemotron-3.5-super-vl-120b-a12b",
    "FLOW2B": "nvidia/nemotron-3.5-super-vl-120b-a12b",
    "JUDGE":  "nvidia/nemotron-3-ultra-550b-a55b",
    "MARKET": "nvidia/nemotron-3.5-lightning-30b-a3b",
}
REASONING_EFFORT = "medium"
ROLE_EFFORT = {"SCOUT": "high", "FLOW": "low", "MARKET": "low", "JUDGE": "high"}
MAX_TOKENS = 16384
ROLE_MAX_TOKENS = {"SCOUT": 16384, "FLOW": 5000, "MARKET": 5000, "JUDGE": 16384}
CONNECT_TO, READ_TO = 15, 240

DELTA   = "https://api.india.delta.exchange"
BINANCE = "https://fapi.binance.com"
IST = ZoneInfo("Asia/Kolkata")

EXCLUDE    = {"ETHUSD","BTCUSD","SOLUSD","INJUSD","BNBUSD","AAVEUSD","ZECUSD","DOTUSD","LTCUSD","HYPEUSD","DOGEUSD","XRPUSD","ADAUSD","MATICUSD","AVAXUSD","TRXUSD","ATOMUSD","EOSUSD","FTMUSD","ALGOUSD","XTZUSD","XAUTUSD","PAXGUSD"}
N_PAIRS    = 99                  # liquid universe scanned by CODE every cycle (cheap, no LLM)
REQUIRE_BINANCE = True           # drop pairs not listed on Binance futures (no flow data) - they are never scanned
SCAN_EVERY_SEC    = 90
MONITOR_EVERY_SEC = 30
MAX_ORDERS        = 2            # MORE-TRADES: two market trades at once (main version: 1)

# ---- strategy switches ----
ENABLE_SWEEP, ENABLE_PULLBACK, ENABLE_RANGE = True, True, True
ENABLE_BOUNCE, ENABLE_BREAK_RETEST, ENABLE_VWAP_RECLAIM = True, True, True   # extra setups (more trades, same quality rules)
MIN_SCORE         = 55           # code score needed to reach the models
MAX_CANDIDATES    = 6            # max pairs sent to the models
SWEEP_MIN_ATR     = 0.10         # wick must pierce the level by at least this many ATR
SWEEP_VOL_MULT    = 1.2          # sweep bar volume vs its 20-bar average
SL_BUFFER_ATR     = 0.25         # stop sits this far beyond the swept extreme / pullback low
TP_BUFFER_ATR     = 0.30         # LIVE4: target placed this far BEFORE the opposing level (was 0.10): longs exit a little under resistance, shorts a little above support, so it fills before the level turns price
MAX_CHASE_ATR     = 1.5          # entry must be within this many ATR of the level / EMA

# ---- risk / cost ----
POSITION_USD      = 100.0
FEE_PCT_ROUNDTRIP = 0.08
SLIP_BPS          = 2.0
MAX_SPREAD_BPS    = 12
MIN_RR_NET        = 1.5          # (reward - costs) / (risk + costs)
MIN_SL_ATR        = 0.8
MIN_SL_PCT        = 0.30
MAX_SL_PCT        = 2.0
MAX_SL_ATR        = 3.0          # stop wider than this many ATR = the setup needs too big a move to pay (LINK 4.1 ATR and UNI 2.7 ATR both lost)
TIMEOUT_EXTEND_MIN_R = 0.5       # at the hold limit a trade up at least this many R is NOT cut: stop locks profit and trails instead
TIMEOUT_LOCK_R    = 0.25         # profit locked when a timeout is extended
TRAIL_R           = 0.8          # extended trades trail the best price by this many R
TIMEOUT_EXTEND_MAX = 2.0         # extended trades are closed for sure at this multiple of MAX_HOLD_MIN
MAX_TP_R          = 2.5          # LIVE4: was 4.0. Backtest: targets of 3R+ hit only 7% of the time, 2-2.5R 16%, under 1.5R 30%; a setup that needs more than this is dropped
MAX_DRIFT_ATR     = 0.5          # price moved this far from the signal while the models thought -> skip
ENTRY_MODE        = "MARKET"     # "MARKET" = fill at bid/ask now, "LIMIT" = retest limit
LIMIT_RETEST_ATR  = 0.25
LIMIT_EXPIRE_MIN  = 30            # a resting limit order is cancelled after this many minutes if not filled
ENABLE_LIMIT_ENTRIES = True      # mid-air entries are converted to a limit order at the nearest own-side S/R zone when that keeps net R:R
MAX_LIMIT_ORDERS  = 2            # at most this many limit-entry trades (pending or filled) at the same time, on top of MAX_ORDERS market trades
LIMIT_MIN_ZONE_ATR = 0.35        # entry already counts as 'at a zone' if one is this close
LIMIT_MAX_ZONE_ATR = 1.2         # farthest zone a limit order may be placed at
TP_NEAREST_ONLY   = True         # LIVE4: target = nearest opposing S/R level that gives net R:R >= MIN_RR_CLIPPED (False = old behaviour: prefer a level with R:R >= MIN_RR_NET)
MIN_RR_CLIPPED   = 1.25         # MORE-TRADES: a target clipped before a MAJOR zone only needs this net R:R (main version: MIN_RR_NET)
CLIP_TP_AT_MAJOR  = True         # target never sits beyond a MAJOR opposing zone: it is clipped just before it (setup is dropped if R:R then fails)
AUTO_DISABLE      = True         # switch a setup off automatically when its closed-trade record is clearly bad
AUTO_DISABLE_MIN_TRADES = 5
AUTO_DISABLE_MAX_WINRATE = 25    # % - at/below this win rate (and negative net $) after the minimum trades -> disabled
LIMIT_FILL_THROUGH_ATR = 0.03    # paper limit fills only when price trades THROUGH the limit by this many ATR (a mere touch is usually not filled live)
STOP_SLIPPAGE_BPS = 5.0          # stop exits fill this much worse than the stop price (stops are triggers, not guarantees)
MAX_PER_DIRECTION = 3            # at most this many open/pending orders on the same side (alts are one correlated bet)
MAX_DAILY_LOSS_USD = 999.0   # LIVE: the daily stop is percent-based (LIVE_MAX_DAILY_LOSS_PCT)           # stop opening trades for the rest of the day once realised loss today reaches this (IST day)
MAX_ATTEMPTS_PER_SYMBOL_SIDE = 3 # max real attempts per symbol+side per day (cancelled limits do not count)
BREAKOUT_MIN_VOL_X = 1.5         # breakout bar volume vs its 20-bar average
STOP_HUNT_WATCH_MIN = 60         # after a stop-out keep watching this long to see whether the target is reached anyway (stop-hunt flag)
KEEP_ENABLED = set()             # setups here are never auto-disabled, e.g. {"SWEEP_RECLAIM"}
BREAKEVEN_AT_R    = 1.0          # move stop to entry (+costs) after +1R, None to disable
MAX_HOLD_MIN      = 70
MAX_TRADES_PER_DAY   = 14
MAX_CONSEC_LOSSES    = 3
LOSS_PAUSE_MIN       = 90
SYMBOL_COOLDOWN_MIN  = 120
BTC_SHOCK_PCT     = 0.8
CTX_CACHE_SEC     = 30

# ---- models ----
LLM_ENABLED       = True
FALLBACK_MIN_SCORE = 75          # if the models are unavailable, trade code-only only at/above this score
SCOUT_DEADLINE_SEC, PHASE2_DEADLINE_SEC, JUDGE_DEADLINE_SEC = 380, 120, 250
LOG_FILE, SIGNAL_LOG = "live4_trades.json", "signals_log_live4.json"   # separate files: LIVE4 never mixes with the paper bots

# ---- API KEYS (demo keys, unchanged) ----
NVIDIA_KEYS = {
    "SCOUT1": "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",
    "SCOUT2": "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",
    "SCOUT3": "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",
    "SCOUT4": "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",
    "FLOW1":  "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",
    "FLOW2":  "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",
    "FLOW3":  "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",
    "FLOW4":  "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",
    "MARKET": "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",
    "JUDGE":  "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",
}

SCOUT_ROLES   = [f"SCOUT{i}" for i in range(1, SCOUT_GROUPS + 1)]
FLOW_ROLES    = [f"FLOW{i}" for i in range(1, FLOW_GROUPS + 1)]
ROLE_KEYS     = {r: f"NVIDIA_KEYS['{r}']" for r in SCOUT_ROLES + FLOW_ROLES + (["MARKET"] if MARKET_ENABLED else []) + ["JUDGE"]}

def _kind(role): return role.rstrip("0123456789")
def _by_role(d, role, default=None):
    if role in d: return d[role]
    return d.get(_kind(role), default)
def model_for(role): return (_by_role(MODELS, role) or DEFAULT_MODEL).strip()
def role_key(role):
    k = (NVIDIA_KEYS.get(role) or "").strip()
    return "" if (not k or "PASTE_KEY" in k) else k

fmt  = lambda ts: datetime.fromtimestamp(ts, IST).strftime("%d-%b %H:%M:%S")
fnum = lambda x: "n/a" if x is None else f"{x:.6g}"
r6   = lambda x: float(f"{x:.6g}")

ORDERS, SIGNALS = [], []
STATE = {"batch_placed": 0, "day": None, "trades_today": 0, "consec_losses": 0, "pause_until": 0.0,
         "sym_cool": {}, "seen": {}, "bn_syms": set(), "btc": None, "btc_ts": 0.0, "next_id": 1}
_PRINT_LOCK = threading.Lock()
def rprint(role, msg):
    with _PRINT_LOCK: print(f"[{fmt(time.time())}] [{role}] {msg}", flush=True)
def save_log():
    with open(LOG_FILE, "w") as f: json.dump(ORDERS, f, indent=1, default=str)
def save_signals():
    with open(SIGNAL_LOG, "w") as f: json.dump(SIGNALS[-400:], f, indent=1, default=str)
def active_orders(): return [o for o in ORDERS if o["status"] in ("PENDING", "OPEN")]

# ---------------- data: Delta (primary) + Binance (flow) ----------------
_sess = requests.Session()
TF_SEC = {"1m": 60, "5m": 300, "15m": 900, "1h": 3600, "4h": 14400}

def delta_get(path, params=None, tries=3):
    last = None
    for a in range(tries):
        try:
            r = _sess.get(DELTA + path, params=params, timeout=10)
            if r.status_code == 200:
                j = r.json()
                if j.get("success", True): return j.get("result")
                last = str(j)[:150]; break
            last = f"HTTP {r.status_code} {r.text[:100]}"
            if r.status_code in (429, 500, 502, 503, 504): time.sleep(1.5 * (a + 1)); continue
            break
        except (requests.Timeout, requests.ConnectionError) as e:
            last = type(e).__name__; time.sleep(1.5 * (a + 1))
    raise RuntimeError(f"Delta {path} failed: {last}")

def bn_get(path, params=None):
    r = _sess.get(BINANCE + path, params=params, timeout=8)
    if r.status_code != 200: raise RuntimeError(f"HTTP {r.status_code} {r.text[:80]}")
    return r.json()

def _safe(fn, *a, **k):
    try: return fn(*a, **k)
    except Exception as e: return {"error": f"{type(e).__name__}: {str(e)[:120]}"}

def candles(sym, tf, n, closed_only=True):
    end = int(time.time()); start = end - (n + 3) * TF_SEC[tf]
    rows = delta_get("/v2/history/candles", {"symbol": sym, "resolution": tf, "start": start, "end": end})
    rows = sorted(rows or [], key=lambda x: x["time"])
    if closed_only: rows = [x for x in rows if x["time"] + TF_SEC[tf] <= end + 2]
    rows = rows[-n:]
    g = lambda k: np.array([float(x[k]) for x in rows], dtype=float)
    return {"t": np.array([int(x["time"]) for x in rows]), "o": g("open"), "h": g("high"), "l": g("low"), "c": g("close"), "v": g("volume")}

def load_tickers():
    rows = delta_get("/v2/tickers", {"contract_types": "perpetual_futures"})
    out = {}
    for t in rows or []:
        s = t.get("symbol", "")
        try:
            q = t.get("quotes") or {}
            bid, ask = float(q.get("best_bid")), float(q.get("best_ask"))
            mid = (bid + ask) / 2
            sp = (ask - bid) / mid * 1e4 if mid > 0 and ask >= bid else None
            mk = float(t.get("mark_price") or 0)
            # 'close' is the LAST TRADE and goes stale on thin pairs (frozen for 20+ min); use live book mid, then mark price
            last = mid if (mid > 0 and sp is not None and sp < 150) else (mk or float(t.get("close") or mid))
        except Exception:
            bid = ask = sp = None; last = float(t.get("close") or t.get("mark_price") or 0) or None
        out[s] = {"symbol": s, "bid": bid, "ask": ask, "spread_bps": sp, "last": last,
                  "turnover": float(t.get("turnover_usd") or 0), "funding": t.get("funding_rate")}
    return out

def load_binance_symbols():
    j = bn_get("/fapi/v1/exchangeInfo")
    STATE["bn_syms"] = {x["symbol"] for x in j["symbols"] if x.get("contractType") == "PERPETUAL" and x.get("status") == "TRADING" and x.get("quoteAsset") == "USDT"}
    return len(STATE["bn_syms"])

def bn_sym(sym):
    base = sym[:-3]
    for cand in (base + "USDT", "1000" + base + "USDT", "1000000" + base + "USDT"):
        if cand in STATE["bn_syms"]: return cand
    return None

def get_universe(tk, n=N_PAIRS):
    out = []
    for s, t in tk.items():
        if not s.endswith("USD") or "_" in s or "-" in s or s in EXCLUDE: continue
        if t["spread_bps"] is not None and t["spread_bps"] > MAX_SPREAD_BPS: continue
        if t["last"] is None: continue
        if REQUIRE_BINANCE and STATE["bn_syms"] and not bn_sym(s): continue
        out.append((s, t["turnover"]))
    out.sort(key=lambda x: -x[1])
    return [s for s, _ in out[:n]]

# ---------------- indicators ----------------
def ema(x, n):
    x = np.asarray(x, float); out = np.empty_like(x); k = 2 / (n + 1); out[0] = x[0]
    for i in range(1, len(x)): out[i] = x[i] * k + out[i - 1] * (1 - k)
    return out
def rma(x, n):
    x = np.asarray(x, float); out = np.empty_like(x); out[0] = x[0]; a = 1.0 / n
    for i in range(1, len(x)): out[i] = out[i - 1] + a * (x[i] - out[i - 1])
    return out
def atr_arr(h, l, c, n=14):
    pc = np.r_[c[0], c[:-1]]
    return rma(np.maximum(h - l, np.maximum(abs(h - pc), abs(l - pc))), n)
def adx_arr(h, l, c, n=14):
    up, dn = np.r_[0, h[1:] - h[:-1]], np.r_[0, l[:-1] - l[1:]]
    pdm, mdm = np.where((up > dn) & (up > 0), up, 0.0), np.where((dn > up) & (dn > 0), dn, 0.0)
    a = np.maximum(atr_arr(h, l, c, n), 1e-12)
    pdi, mdi = 100 * rma(pdm, n) / a, 100 * rma(mdm, n) / a
    return rma(100 * abs(pdi - mdi) / np.maximum(pdi + mdi, 1e-12), n)
def rsi_arr(c, n=14):
    d = np.diff(c, prepend=c[0])
    return 100 - 100 / (1 + rma(np.where(d > 0, d, 0.0), n) / np.maximum(rma(np.where(d < 0, -d, 0.0), n), 1e-12))
def pivots(h, l, k=3):
    hi, lo = [], []
    for i in range(k, len(h) - k):
        if h[i] > h[i - k:i].max() and h[i] >= h[i + 1:i + k + 1].max(): hi.append((i, float(h[i])))
        if l[i] < l[i - k:i].min() and l[i] <= l[i + 1:i + k + 1].min(): lo.append((i, float(l[i])))
    return hi, lo
def vwap_bands(t, h, l, c, v):
    day0 = (int(t[-1]) // 86400) * 86400
    idx = np.where(t >= day0)[0]
    if len(idx) < 12: idx = np.arange(max(0, len(t) - 48), len(t))
    tp, w = ((h + l + c) / 3)[idx], np.maximum(v[idx], 1e-9)
    vw = float((tp * w).sum() / w.sum())
    return vw, float(math.sqrt((w * (tp - vw) ** 2).sum() / w.sum()))
def htf_regime(c1h, c4h):
    c = c1h["c"]; e20, e50 = ema(c, 20), ema(c, 50)
    a = adx_arr(c1h["h"], c1h["l"], c, 14); at = atr_arr(c1h["h"], c1h["l"], c, 14)
    slope = (e50[-1] - e50[-6]) / max(at[-1], 1e-12)
    up, dn = e20[-1] > e50[-1] and c[-1] > e50[-1], e20[-1] < e50[-1] and c[-1] < e50[-1]
    if up and a[-1] >= 22 and slope > 0: st = "UP"
    elif dn and a[-1] >= 22 and slope < 0: st = "DOWN"
    elif a[-1] < 18: st = "RANGE"
    else: st = "MIXED"
    c4 = c4h["c"]; f20, f50 = ema(c4, 20), ema(c4, 50)
    t4 = "UP" if (c4[-1] > f50[-1] and f20[-1] > f50[-1]) else "DOWN" if (c4[-1] < f50[-1] and f20[-1] < f50[-1]) else "FLAT"
    a4 = adx_arr(c4h["h"], c4h["l"], c4, 14)
    return {"state_1h": st, "adx_1h": round(float(a[-1]), 1), "trend_4h": t4, "adx_4h": round(float(a4[-1]), 1)}

# ---------------- cost / target helpers ----------------
def cost_pct(spread_bps): return FEE_PCT_ROUNDTRIP + ((spread_bps or 0) + SLIP_BPS) / 100.0

def pick_target(side, entry, risk, cost_abs, levels, atr):
    """Nearest opposing liquidity level that still gives net R:R >= MIN_RR_NET. Returns (tp, level) or (None, reason)."""
    L = side == "LONG"
    lv = sorted({round(x, 10) for x in levels if (x > entry if L else x < entry)}, key=lambda x: abs(x - entry))
    if not lv: return None, "no opposing level"
    for floor in ((MIN_RR_CLIPPED,) if TP_NEAREST_ONLY else (MIN_RR_NET, MIN_RR_CLIPPED)):   # LIVE4: the NEAREST level that still pays MIN_RR_CLIPPED (it used to skip nearer levels to find one with R:R >= 1.5, which made targets far)
        for x in lv:
            tp = x - TP_BUFFER_ATR * atr if L else x + TP_BUFFER_ATR * atr
            reward = abs(tp - entry)
            if reward <= 0: continue
            if (reward - cost_abs) / (risk + cost_abs) >= floor:
                if reward > MAX_TP_R * risk: return None, "nearest valid target too far"
                return tp, x
    return None, "no target gives net R:R >= %.2f" % MIN_RR_CLIPPED

def make_cand(ctx, setup, side, entry, sl, levels, atr, tp_fixed=None, info=None, rej=None, retest_level=None):
    sym, L = ctx["sym"], side == "LONG"
    def no(why):
        if rej is not None: rej.append((sym, setup, side, why))
        return None
    for z in (ctx["sr"][0] if L else ctx["sr"][1]):           # stop must sit BEYOND the S/R zone it protects, never on its edge
        if abs(z["p"] - sl) < 0.25 * atr: sl = z["p"] - 0.3 * atr if L else z["p"] + 0.3 * atr; break
    risk = abs(entry - sl)
    min_risk = max((BREAKOUT_MIN_SL_ATR if setup in BREAKOUT_SETUPS else MIN_SL_ATR) * atr, MIN_SL_PCT / 100 * entry)
    if risk < min_risk:
        sl = entry - min_risk if L else entry + min_risk; risk = min_risk
    if risk / entry * 100 > MAX_SL_PCT: return no(f"stop too wide ({risk/entry*100:.2f}%)")
    if risk > MAX_SL_ATR * atr: return no(f"stop too wide ({risk/atr:.1f} ATR)")
    cp = cost_pct(ctx["spread_bps"]); cost_abs = cp / 100 * entry
    if tp_fixed is not None:
        tp, lvl = tp_fixed, tp_fixed
        if (L and tp <= entry) or (not L and tp >= entry): return no("target on the wrong side of entry")
        if (abs(tp - entry) - cost_abs) / (risk + cost_abs) < MIN_RR_CLIPPED: return no("net R:R after costs too low")
    else:
        tp, lvl = pick_target(side, entry, risk, cost_abs, levels, atr)
        if tp is None: return no(lvl)
    clipped = False
    if CLIP_TP_AT_MAJOR:
        opp = ctx["sr"][1] if L else ctx["sr"][0]
        blk = [z for z in opp if z["strength"] == "MAJOR" and ((entry < z["p"] < tp) if L else (tp < z["p"] < entry))]
        if blk:
            z = min(blk, key=lambda q: abs(q["p"] - entry)); tp = z["p"] - TP_BUFFER_ATR * atr if L else z["p"] + TP_BUFFER_ATR * atr; lvl = z["p"]; clipped = True
            if (L and tp <= entry) or (not L and tp >= entry) or (abs(tp - entry) - cost_abs) / (risk + cost_abs) < MIN_RR_CLIPPED: return no("MAJOR zone blocks the target (clipped R:R too low)")
    etype, ref = "MARKET", entry
    if ENABLE_LIMIT_ENTRIES and retest_level is not None and setup in BREAKOUT_SETUPS and abs(entry - retest_level) > BREAKOUT_RETEST_ATR * atr:
        lim = retest_level + 0.1 * atr if L else retest_level - 0.1 * atr                  # wait for the retest of the broken level instead of chasing it
        nsl = min(sl, retest_level - BREAKOUT_MIN_SL_ATR * atr * 0.7) if L else max(sl, retest_level + BREAKOUT_MIN_SL_ATR * atr * 0.7); r2 = abs(lim - nsl)
        if r2 < min_risk: nsl = lim - min_risk if L else lim + min_risk; r2 = min_risk
        if ((L and lim < entry) or (not L and lim > entry)) and r2 / lim * 100 <= MAX_SL_PCT and r2 <= MAX_SL_ATR * atr and ((L and tp > lim) or (not L and tp < lim)) and (abs(tp - lim) - cost_abs) / (r2 + cost_abs) >= MIN_RR_CLIPPED:
            etype, ref, sl, risk = "LIMIT", lim, nsl, r2; info = {**(info or {}), "limit_at_broken_level": r6(retest_level)}
        else: return no("breakout is extended and the retest entry does not keep R:R (not chasing)")
    elif ENABLE_LIMIT_ENTRIES:
        own = ctx["sr"][0] if L else ctx["sr"][1]
        if not any(z["atr_away"] <= LIMIT_MIN_ZONE_ATR for z in own):
            zs = [z for z in own if LIMIT_MIN_ZONE_ATR < z["atr_away"] <= LIMIT_MAX_ZONE_ATR and zone_ok(z)]
            if zs:
                z = min(zs, key=lambda q: q["atr_away"]); lim = z["p"] + 0.1 * atr if L else z["p"] - 0.1 * atr
                nsl = min(sl, z["p"] - 0.3 * atr) if L else max(sl, z["p"] + 0.3 * atr); r2 = abs(lim - nsl)
                if r2 < min_risk: nsl = lim - min_risk if L else lim + min_risk; r2 = min_risk
                ok_side = (lim < entry) if L else (lim > entry)
                if ok_side and r2 / lim * 100 <= MAX_SL_PCT and r2 <= MAX_SL_ATR * atr and (L and tp > lim or (not L) and tp < lim) and (abs(tp - lim) - cost_abs) / (r2 + cost_abs) >= MIN_RR_CLIPPED:
                    etype, ref, sl, risk = "LIMIT", lim, nsl, r2; info = {**(info or {}), "limit_zone": z["p"], "limit_zone_strength": z["strength"]}
    if clipped: info = {**(info or {}), "target_clipped_before_MAJOR_zone": True}
    reward = abs(tp - ref)
    rr = (reward - cost_abs) / (risk + cost_abs)
    return {"symbol": sym, "setup": setup, "side": side, "entry_type": etype, "entry_ref": r6(ref), "sl": r6(sl), "tp": r6(tp), "target_level": r6(lvl),
            "rr_net": round(rr, 2), "risk_pct": round(risk / ref * 100, 3), "reward_pct": round(reward / ref * 100, 3),
            "cost_pct": round(cp, 3), "atr15": r6(atr), "atr_pct": round(atr / ref * 100, 3),
            "bar_ts": int(ctx["c15"]["t"][-1]), "info": info or {}, "score": 0, "why": []}

# ---------------- support / resistance zones (raw facts for the models, from 15m + 1h + 4h swing points) ----------------
def sr_zones(ctx, px, atr):
    c15, c1h, c4h = ctx["c15"], ctx["c1h"], ctx["c4h"]
    pts = []                                              # (price, tf_weight, tf_name, bars_ago_in_15m_units, kind)
    for name, d, k, w, span, unit in (("15m", c15, 3, 1, 200, 1), ("1h", c1h, 3, 2, 150, 4), ("4h", c4h, 2, 3, 100, 16)):
        hi, lo = pivots(d["h"], d["l"], k); n = len(d["c"])
        pts += [(p, w, name, (n - i) * unit, "R") for i, p in hi if i >= n - span]
        pts += [(p, w, name, (n - i) * unit, "S") for i, p in lo if i >= n - span]
    for p, nm in ((ctx["pdh"], "prev_day_high"), (ctx["pdl"], "prev_day_low"), (float(c15["h"][-48:].max()), "12h_high"), (float(c15["l"][-48:].min()), "12h_low")):
        if p: pts.append((p, 2, nm, 0, "R" if p > px else "S"))
    tol = max(0.3 * atr, px * 0.0005)
    pts.sort(key=lambda x: x[0]); zones = []
    for p, w, nm, ago, kind in pts:
        if zones and abs(p - zones[-1]["_sum"] / zones[-1]["touches"]) <= tol:
            z = zones[-1]; z["_sum"] += p; z["touches"] += 1; z["_w"] += w; z["tfs"].add(nm); z["_ago"] = min(z["_ago"], ago)
        else: zones.append({"_sum": p, "touches": 1, "_w": w, "tfs": {nm}, "_ago": ago})
    out = []
    for z in zones:
        price = z["_sum"] / z["touches"]
        out.append({"p": r6(price), "atr_away": round((price - px) / atr, 2), "touches": z["touches"], "tfs": "+".join(sorted(z["tfs"])),
                    "strength": "MAJOR" if z["_w"] >= 5 or z["touches"] >= 3 else "minor", "last_touch_bars_ago_15m": int(z["_ago"])})
    sup = sorted([z for z in out if z["atr_away"] < -0.05], key=lambda z: -z["atr_away"])[:5]
    res = sorted([z for z in out if z["atr_away"] > 0.05], key=lambda z: z["atr_away"])[:5]
    for z in sup: z["atr_away"] = abs(z["atr_away"])
    return sup, res

# ---------------- setup detectors (CLOSED candles only) ----------------
def build_ctx(sym, tk):
    c15, c1h, c4h = candles(sym, "15m", 260), candles(sym, "1h", 150), candles(sym, "4h", 100)
    if len(c15["t"]) < 120 or len(c1h["t"]) < 60 or len(c4h["t"]) < 55: raise RuntimeError("not enough candles")
    if time.time() - c15["t"][-1] > 15 * 60 * 3: raise RuntimeError("stale 15m candles")
    h, l, c, o, v = c15["h"], c15["l"], c15["c"], c15["o"], c15["v"]
    ph, pl = pivots(h, l, 3)
    vw, sd = vwap_bands(c15["t"], h, l, c, v)
    day0 = (int(c15["t"][-1]) // 86400) * 86400
    prev = np.where((c15["t"] >= day0 - 86400) & (c15["t"] < day0))[0]
    px = tk.get("last") or float(c[-1])
    ctx = {"sym": sym, "tk": tk, "spread_bps": tk.get("spread_bps"), "px": px, "c15": c15, "c1h": c1h, "c4h": c4h,
            "atr": atr_arr(h, l, c, 14), "e9": ema(c, 9), "e21": ema(c, 21), "e50": ema(c, 50), "rsi": rsi_arr(c, 14),
            "piv_h": ph, "piv_l": pl, "vwap": vw, "vsd": sd,
            "pdh": float(h[prev].max()) if len(prev) > 20 else None, "pdl": float(l[prev].min()) if len(prev) > 20 else None,
            "reg": htf_regime(c1h, c4h)}
    ctx["sr"] = sr_zones(ctx, px, float(ctx["atr"][-1]))        # (support zones below, resistance zones above)
    return ctx

def btc_ok(side, btc):
    if not btc: return True
    if side == "LONG" and btc["shock"] == "DOWN": return False
    if side == "SHORT" and btc["shock"] == "UP": return False
    return True

def opp_levels(ctx, side):
    """Targets = the opposing support/resistance ZONES (15m+1h+4h swings, prev-day, 12h) plus VWAP."""
    L = side == "LONG"
    lv = [z["p"] for z in (ctx["sr"][1] if L else ctx["sr"][0])]
    if (ctx["vwap"] > ctx["px"]) == L: lv.append(ctx["vwap"])
    return lv

def detect_sweep(ctx, btc, rej):
    c15 = ctx["c15"]; h, l, c, o, v = c15["h"], c15["l"], c15["c"], c15["o"], c15["v"]
    n, atr = len(c), float(ctx["atr"][-1]); out = []
    reg = ctx["reg"]
    for side in ("LONG", "SHORT"):
        L = side == "LONG"
        if (L and reg["state_1h"] == "DOWN" and reg["trend_4h"] == "DOWN") or (not L and reg["state_1h"] == "UP" and reg["trend_4h"] == "UP"):
            rej.append((ctx["sym"], "SWEEP_RECLAIM", side, "fading a strong HTF trend")); continue
        if not btc_ok(side, btc): rej.append((ctx["sym"], "SWEEP_RECLAIM", side, "BTC shock against")); continue
        levels = [(p, "swing") for i, p in (ctx["piv_l"] if L else ctx["piv_h"]) if n - 80 <= i <= n - 6]
        pd_ = ctx["pdl"] if L else ctx["pdh"]
        if pd_: levels.append((pd_, "prev_day"))
        best = None
        for back in (1, 2):                      # sweep bar is the last or the one before the last closed bar
            idx = n - back
            for lvl, src in levels:
                pierce = (lvl - l[idx]) if L else (h[idx] - lvl)
                if pierce < SWEEP_MIN_ATR * atr: continue
                if (L and c[idx] <= lvl) or (not L and c[idx] >= lvl): continue          # must close back inside
                if (L and c[-1] <= lvl) or (not L and c[-1] >= lvl): continue
                rng = max(h[idx] - l[idx], 1e-12)
                wick = ((min(o[idx], c[idx]) - l[idx]) if L else (h[idx] - max(o[idx], c[idx]))) / rng
                if wick < 0.35: continue
                volma = float(v[max(0, idx - 20):idx].mean()) if idx > 5 else 0
                vr = float(v[idx] / volma) if volma > 0 else 0
                if vr < SWEEP_VOL_MULT: continue
                ext = float(l[idx:].min()) if L else float(h[idx:].max())
                if best is None or pierce > best["pierce"]:
                    best = {"lvl": lvl, "src": src, "ext": ext, "pierce": pierce, "wick": round(wick, 2), "vol_x": round(vr, 2), "bars_ago": back}
        if not best: continue
        px = ctx["px"]
        if abs(px - best["lvl"]) > MAX_CHASE_ATR * atr: rej.append((ctx["sym"], "SWEEP_RECLAIM", side, "already moved away from the level")); continue
        sl = best["ext"] - SL_BUFFER_ATR * atr if L else best["ext"] + SL_BUFFER_ATR * atr
        cand = make_cand(ctx, "SWEEP_RECLAIM", side, px, sl, opp_levels(ctx, side), atr,
                         info={"swept_level": r6(best["lvl"]), "level_type": best["src"], "sweep_extreme": r6(best["ext"]),
                               "wick_ratio": best["wick"], "volume_x": best["vol_x"], "sweep_bar_ago": best["bars_ago"]}, rej=rej)
        if cand: out.append(cand)
    return out

def detect_pullback(ctx, btc, rej):
    c15 = ctx["c15"]; h, l, c, o = c15["h"], c15["l"], c15["c"], c15["o"]
    n, atr, reg = len(c), float(ctx["atr"][-1]), ctx["reg"]
    e9, e21, e50, rs = ctx["e9"], ctx["e21"], ctx["e50"], ctx["rsi"]; out = []
    for side in ("LONG", "SHORT"):
        L = side == "LONG"
        if not ((L and reg["state_1h"] == "UP" and reg["trend_4h"] != "DOWN") or (not L and reg["state_1h"] == "DOWN" and reg["trend_4h"] != "UP")): continue
        if not btc_ok(side, btc): rej.append((ctx["sym"], "TREND_PULLBACK", side, "BTC shock against")); continue
        if not ((L and e9[-1] > e21[-1] > e50[-1]) or (not L and e9[-1] < e21[-1] < e50[-1])): continue
        win = slice(n - 8, n)
        if L:
            touched = bool((l[win] <= e21[win] + 0.15 * atr).any()); holds = float(l[win].min()) > e50[-1] - 0.2 * atr
            trig = c[-1] > e21[-1] and c[-1] > o[-1] and c[-1] > h[-2]
            rsi_ok = 45 <= rs[-1] <= 68 and float(rs[win].min()) <= 52
            ext = (c[-1] - e21[-1]) <= 1.2 * atr
            extreme = float(l[win].min())
        else:
            touched = bool((h[win] >= e21[win] - 0.15 * atr).any()); holds = float(h[win].max()) < e50[-1] + 0.2 * atr
            trig = c[-1] < e21[-1] and c[-1] < o[-1] and c[-1] < l[-2]
            rsi_ok = 32 <= rs[-1] <= 55 and float(rs[win].max()) >= 48
            ext = (e21[-1] - c[-1]) <= 1.2 * atr
            extreme = float(h[win].max())
        if not (touched and holds and trig and rsi_ok and ext): continue
        px = ctx["px"]
        if abs(px - float(c[-1])) > MAX_CHASE_ATR * atr: continue
        sl = (min(extreme, e50[-1]) - 0.3 * atr) if L else (max(extreme, e50[-1]) + 0.3 * atr)
        cand = make_cand(ctx, "TREND_PULLBACK", side, px, sl, opp_levels(ctx, side), atr,
                         info={"pullback_extreme": r6(extreme), "ema21": r6(e21[-1]), "ema50": r6(e50[-1]), "rsi15": round(float(rs[-1]), 1)}, rej=rej)
        if cand: out.append(cand)
    return out

def detect_range(ctx, btc, rej):
    reg = ctx["reg"]
    if reg["state_1h"] != "RANGE" or reg["adx_4h"] >= 25: return []
    c15 = ctx["c15"]; h, l, c, o = c15["h"], c15["l"], c15["c"], c15["o"]
    atr, vw, sd, rs = float(ctx["atr"][-1]), ctx["vwap"], ctx["vsd"], ctx["rsi"]; out = []
    if sd <= 0: return []
    for side in ("LONG", "SHORT"):
        L = side == "LONG"
        if not btc_ok(side, btc): continue
        band = vw - 2 * sd if L else vw + 2 * sd
        pierced = (l[-3:].min() <= band) if L else (h[-3:].max() >= band)
        back = (c[-1] > band and c[-1] > o[-1]) if L else (c[-1] < band and c[-1] < o[-1])
        rsi_ok = (rs[-4:].min() <= 38) if L else (rs[-4:].max() >= 62)
        if not (pierced and back and rsi_ok): continue
        extreme = float(l[-3:].min()) if L else float(h[-3:].max())
        sl = extreme - 0.4 * atr if L else extreme + 0.4 * atr
        tp = vw - TP_BUFFER_ATR * atr if L else vw + TP_BUFFER_ATR * atr
        cand = make_cand(ctx, "RANGE_REVERT", side, ctx["px"], sl, [], atr, tp_fixed=tp,
                         info={"vwap": r6(vw), "band": r6(band), "sigma": r6(sd), "rsi15": round(float(rs[-1]), 1)}, rej=rej)
        if cand: out.append(cand)
    return out

# ---------------- extra setups built on the S/R zones (same guards: HTF regime, BTC shock, net R:R, score) ----------------
def htf_against(reg, L):
    """Never trade against a strong 1h trend or against BOTH 1h and 4h."""
    return ((L and reg["state_1h"] == "DOWN" and (reg["trend_4h"] == "DOWN" or reg["adx_1h"] >= 28)) or
            (not L and reg["state_1h"] == "UP" and (reg["trend_4h"] == "UP" or reg["adx_1h"] >= 28)))

def zone_ok(z):
    return z["strength"] == "MAJOR" or z["touches"] >= 2 or any(k in z["tfs"] for k in ("1h", "4h", "prev_day", "12h"))

def detect_bounce(ctx, btc, rej):
    """ZONE_BOUNCE: closed rejection candle (pin bar / engulfing) at a solid S/R zone, entry at the zone, target = next opposing zone."""
    c15 = ctx["c15"]; h, l, c, o, v = c15["h"], c15["l"], c15["c"], c15["o"], c15["v"]
    atr, reg, rs = float(ctx["atr"][-1]), ctx["reg"], ctx["rsi"]; out = []
    rng = max(float(h[-1] - l[-1]), 1e-12)
    for side in ("LONG", "SHORT"):
        L = side == "LONG"
        if htf_against(reg, L): continue
        if not btc_ok(side, btc): rej.append((ctx["sym"], "ZONE_BOUNCE", side, "BTC shock against")); continue
        for z in (ctx["sr"][0] if L else ctx["sr"][1]):
            if z["atr_away"] > 0.6 or not zone_ok(z): continue
            zp = z["p"]
            touched = (l[-1] <= zp + 0.25 * atr) if L else (h[-1] >= zp - 0.25 * atr)
            held = (c[-1] > zp and c[-1] > o[-1]) if L else (c[-1] < zp and c[-1] < o[-1])
            wick = ((min(o[-1], c[-1]) - l[-1]) if L else (h[-1] - max(o[-1], c[-1]))) / rng
            engulf = (c[-2] < o[-2] and c[-1] > o[-2] and c[-1] > o[-1]) if L else (c[-2] > o[-2] and c[-1] < o[-2] and c[-1] < o[-1])
            rsi_ok = rs[-1] <= 58 if L else rs[-1] >= 42
            if not (touched and held and (wick >= 0.4 or engulf) and rsi_ok): continue
            extreme = float(min(l[-2:].min(), zp)) if L else float(max(h[-2:].max(), zp))
            sl = extreme - 0.3 * atr if L else extreme + 0.3 * atr
            cand = make_cand(ctx, "ZONE_BOUNCE", side, ctx["px"], sl, opp_levels(ctx, side), atr,
                             info={"zone": zp, "zone_strength": z["strength"], "zone_tfs": z["tfs"], "touches": z["touches"], "wick_ratio": round(float(wick), 2),
                                   "engulfing": bool(engulf), "volume_x": round(float(v[-1] / max(v[-21:-1].mean(), 1e-9)), 2)}, rej=rej)
            if cand: out.append(cand)
            break
    return out

def detect_break_retest(ctx, btc, rej):
    """BREAK_RETEST: a solid zone was broken with volume 3-14 bars ago, price came back to retest it from the other side and held (broken resistance = support / broken support = resistance)."""
    c15 = ctx["c15"]; h, l, c, o, v = c15["h"], c15["l"], c15["c"], c15["o"], c15["v"]; n = len(c)
    atr, reg = float(ctx["atr"][-1]), ctx["reg"]; out = []
    for side in ("LONG", "SHORT"):
        L = side == "LONG"
        if htf_against(reg, L): continue
        if not btc_ok(side, btc): rej.append((ctx["sym"], "BREAK_RETEST", side, "BTC shock against")); continue
        for z in (ctx["sr"][0] if L else ctx["sr"][1]):            # broken resistance now sits BELOW price (long) / broken support ABOVE price (short)
            if z["atr_away"] > 1.2 or not zone_ok(z): continue
            zp, brk = z["p"], None
            for j in range(n - 3, max(n - 15, 2), -1):
                vma = float(v[max(0, j - 20):j].mean()) if j > 5 else 0
                if L: ok = c[j] > zp + 0.2 * atr and c[j - 1] <= zp + 0.05 * atr
                else: ok = c[j] < zp - 0.2 * atr and c[j - 1] >= zp - 0.05 * atr
                if ok and vma > 0 and v[j] >= 1.3 * vma: brk = j; break
            if brk is None: continue
            after = c[brk:]
            if (L and after.min() < zp - 0.15 * atr) or (not L and after.max() > zp + 0.15 * atr): continue       # broke back through = failed breakout
            retest = (l[-2:].min() <= zp + 0.2 * atr) if L else (h[-2:].max() >= zp - 0.2 * atr)
            held = (c[-1] > zp and c[-1] > o[-1]) if L else (c[-1] < zp and c[-1] < o[-1])
            if not (retest and held): continue
            extreme = float(min(l[-3:].min(), zp)) if L else float(max(h[-3:].max(), zp))
            sl = extreme - 0.3 * atr if L else extreme + 0.3 * atr
            cand = make_cand(ctx, "BREAK_RETEST", side, ctx["px"], sl, opp_levels(ctx, side), atr,
                             info={"broken_zone": zp, "zone_strength": z["strength"], "zone_tfs": z["tfs"], "bars_since_break": int(n - brk),
                                   "volume_x": round(float(v[brk] / max(v[max(0, brk - 20):brk].mean(), 1e-9)), 2)}, rej=rej)
            if cand: out.append(cand)
            break
    return out

def detect_vwap_reclaim(ctx, btc, rej):
    """VWAP_RECLAIM: with the 1h/4h trend, price dipped through the daily VWAP and the last closed bar reclaimed it (trend continuation)."""
    c15 = ctx["c15"]; h, l, c, o = c15["h"], c15["l"], c15["c"], c15["o"]
    atr, reg, vw = float(ctx["atr"][-1]), ctx["reg"], ctx["vwap"]; e21, e50 = ctx["e21"], ctx["e50"]; out = []
    for side in ("LONG", "SHORT"):
        L = side == "LONG"
        trend = (reg["state_1h"] == "UP" or (reg["state_1h"] == "MIXED" and reg["trend_4h"] == "UP")) if L else (reg["state_1h"] == "DOWN" or (reg["state_1h"] == "MIXED" and reg["trend_4h"] == "DOWN"))
        if not trend or (L and reg["trend_4h"] == "DOWN") or (not L and reg["trend_4h"] == "UP"): continue
        if not btc_ok(side, btc): rej.append((ctx["sym"], "VWAP_RECLAIM", side, "BTC shock against")); continue
        if not ((e21[-1] > e50[-1]) if L else (e21[-1] < e50[-1])): continue
        dipped = (c[-6:-1].min() < vw) if L else (c[-6:-1].max() > vw)
        cross = (c[-1] > vw and c[-1] > o[-1] and (c[-2] <= vw or c[-3] <= vw)) if L else (c[-1] < vw and c[-1] < o[-1] and (c[-2] >= vw or c[-3] >= vw))
        near = abs(ctx["px"] - vw) <= 0.8 * atr
        if not (dipped and cross and near): continue
        extreme = float(l[-6:].min()) if L else float(h[-6:].max())
        sl = extreme - 0.3 * atr if L else extreme + 0.3 * atr
        cand = make_cand(ctx, "VWAP_RECLAIM", side, ctx["px"], sl, opp_levels(ctx, side), atr,
                         info={"vwap": r6(vw), "dip_extreme": r6(extreme), "ema21": r6(e21[-1])}, rej=rej)
        if cand: out.append(cand)
    return out


# ---------------- 16 MORE SETUPS (each: trigger on CLOSED 15m bars -> stop beyond the pattern -> target; all pass the same guards) ----------------
def trend_ok(reg, L):
    return ((reg["state_1h"] == "UP" or (reg["state_1h"] == "MIXED" and reg["trend_4h"] == "UP")) and reg["trend_4h"] != "DOWN") if L else \
           ((reg["state_1h"] == "DOWN" or (reg["state_1h"] == "MIXED" and reg["trend_4h"] == "DOWN")) and reg["trend_4h"] != "UP")

def _volx(v, i):                       # volume of bar i vs the mean of the 20 bars before it
    i = i if i >= 0 else len(v) + i
    m = float(v[max(0, i - 20):i].mean()) if i > 5 else 0.0
    return float(v[i] / m) if m > 0 else 0.0

def _sma(x, n):
    out = np.full(len(x), np.nan)
    for i in range(n - 1, len(x)): out[i] = x[i - n + 1:i + 1].mean()
    return out

def _bb(c, n=20, k=2.0):
    ma = _sma(c, n); sd = np.full(len(c), np.nan)
    for i in range(n - 1, len(c)): sd[i] = c[i - n + 1:i + 1].std()
    return ma, ma + k * sd, ma - k * sd, (2 * k * sd) / ma

def _supertrend(h, l, c, n=10, mult=3.0):
    a = atr_arr(h, l, c, n); hl2 = (h + l) / 2; ub, lb = hl2 + mult * a, hl2 - mult * a
    fu, fl, d, line = ub.copy(), lb.copy(), np.ones(len(c)), np.zeros(len(c))
    line[0] = fl[0]
    for i in range(1, len(c)):
        fu[i] = ub[i] if (ub[i] < fu[i - 1] or c[i - 1] > fu[i - 1]) else fu[i - 1]
        fl[i] = lb[i] if (lb[i] > fl[i - 1] or c[i - 1] < fl[i - 1]) else fl[i - 1]
        d[i] = 1 if c[i] > fu[i - 1] else (-1 if c[i] < fl[i - 1] else d[i - 1])
        line[i] = fl[i] if d[i] == 1 else fu[i]
    return d, line

def x_double(ctx, L):
    c15 = ctx["c15"]; h, l, c, v = c15["h"], c15["l"], c15["c"], c15["v"]; n = len(c); atr = float(ctx["atr"][-1])
    pv = [(i, p) for i, p in (ctx["piv_l"] if L else ctx["piv_h"]) if n - 70 <= i <= n - 5]
    for bi in range(len(pv) - 1, 0, -1):
        for ai in range(bi - 1, -1, -1):
            (a, pa), (b, pb) = pv[ai], pv[bi]
            if b - a < 8 or abs(pa - pb) > 0.35 * atr: continue
            neck = float(h[a:b + 1].max()) if L else float(l[a:b + 1].min()); ext = min(pa, pb) if L else max(pa, pb)
            if abs(neck - ext) < 1.5 * atr: continue
            broke = (c[-1] > neck and c[-3] <= neck + 0.1 * atr) if L else (c[-1] < neck and c[-3] >= neck - 0.1 * atr)
            if broke and abs(c[-1] - neck) <= 0.8 * atr and _volx(v, -1) >= 1.1:
                tp = neck + 0.9 * (neck - ext) if L else neck - 0.9 * (ext - neck)
                return {"sl": ext - 0.3 * atr if L else ext + 0.3 * atr, "tp": tp, "info": {"neckline": r6(neck), "pattern_extreme": r6(ext), "bars_between": int(b - a)}}
    return None

def x_failed_break(ctx, L):
    c15 = ctx["c15"]; h, l, c, o = c15["h"], c15["l"], c15["c"], c15["o"]; atr = float(ctx["atr"][-1])
    for z in (ctx["sr"][0] if L else ctx["sr"][1]):
        if z["atr_away"] > 1.2 or not zone_ok(z): continue
        zp = z["p"]
        below = (c[-5:-1] < zp - 0.1 * atr).any() if L else (c[-5:-1] > zp + 0.1 * atr).any()
        back = (c[-1] > zp + 0.05 * atr and c[-1] > o[-1]) if L else (c[-1] < zp - 0.05 * atr and c[-1] < o[-1])
        if below and back:
            ext = float(l[-5:].min()) if L else float(h[-5:].max())
            return {"sl": ext - 0.3 * atr if L else ext + 0.3 * atr, "info": {"zone": zp, "zone_strength": z["strength"], "trap": "bear trap" if L else "bull trap"}}
    return None

def x_inside_bar(ctx, L):
    c15 = ctx["c15"]; h, l, c, o, v = c15["h"], c15["l"], c15["c"], c15["o"], c15["v"]; atr = float(ctx["atr"][-1])
    inside = h[-2] < h[-3] and l[-2] > l[-3]; mother = float(h[-3] - l[-3])
    if not inside or not (0.8 * atr <= mother <= 3 * atr) or _volx(v, -1) < 1.1: return None
    if L and c[-1] > h[-3] and c[-1] > o[-1]: return {"sl": float(l[-3]) - 0.2 * atr, "level": float(h[-3]), "info": {"mother_range_atr": round(mother / atr, 2)}}
    if not L and c[-1] < l[-3] and c[-1] < o[-1]: return {"sl": float(h[-3]) + 0.2 * atr, "level": float(l[-3]), "info": {"mother_range_atr": round(mother / atr, 2)}}
    return None

def x_nr7(ctx, L):
    c15 = ctx["c15"]; h, l, c, o, v = c15["h"], c15["l"], c15["c"], c15["o"], c15["v"]; atr = float(ctx["atr"][-1])
    rg = h[-8:-1] - l[-8:-1]
    if rg[-1] > rg.min() + 1e-12 or _volx(v, -1) < 1.2: return None
    if L and c[-1] > h[-2] and c[-1] > o[-1]: return {"sl": float(l[-2]) - 0.2 * atr, "level": float(h[-2]), "info": {"nr7_range_atr": round(float(rg[-1] / atr), 2)}}
    if not L and c[-1] < l[-2] and c[-1] < o[-1]: return {"sl": float(h[-2]) + 0.2 * atr, "level": float(l[-2]), "info": {"nr7_range_atr": round(float(rg[-1] / atr), 2)}}
    return None

def x_bb_squeeze(ctx, L):
    c15 = ctx["c15"]; c, o, v = c15["c"], c15["o"], c15["v"]; atr = float(ctx["atr"][-1])
    ma, up, lo, bw = _bb(c); hist = bw[-122:-2]; hist = hist[~np.isnan(hist)]
    if len(hist) < 60 or bw[-2] > np.percentile(hist, 20) or _volx(v, -1) < 1.3: return None
    if L and c[-1] > up[-1] and c[-2] <= up[-2] and c[-1] > o[-1]: return {"sl": float(ma[-1]) - 0.3 * atr, "info": {"bandwidth_pctile": 20, "bandwidth": round(float(bw[-2]), 4)}}
    if not L and c[-1] < lo[-1] and c[-2] >= lo[-2] and c[-1] < o[-1]: return {"sl": float(ma[-1]) + 0.3 * atr, "info": {"bandwidth_pctile": 20, "bandwidth": round(float(bw[-2]), 4)}}
    return None

def x_ema_cross(ctx, L):
    c15 = ctx["c15"]; l, h, c = c15["l"], c15["h"], c15["c"]; atr = float(ctx["atr"][-1]); e9, e21, e50, rs = ctx["e9"], ctx["e21"], ctx["e50"], ctx["rsi"]
    if L and e9[-1] > e21[-1] and e9[-3] <= e21[-3] and c[-1] > e50[-1] and e21[-1] > e50[-1] and 50 <= rs[-1] <= 68:
        return {"sl": min(float(e50[-1]), float(l[-6:].min())) - 0.3 * atr, "info": {"cross": "EMA9 over EMA21", "rsi15": round(float(rs[-1]), 1)}}
    if not L and e9[-1] < e21[-1] and e9[-3] >= e21[-3] and c[-1] < e50[-1] and e21[-1] < e50[-1] and 32 <= rs[-1] <= 50:
        return {"sl": max(float(e50[-1]), float(h[-6:].max())) + 0.3 * atr, "info": {"cross": "EMA9 under EMA21", "rsi15": round(float(rs[-1]), 1)}}
    return None

def x_rsi_div(ctx, L):
    c15 = ctx["c15"]; h, l, c, o = c15["h"], c15["l"], c15["c"], c15["o"]; n = len(c); atr = float(ctx["atr"][-1]); rs = ctx["rsi"]
    pv = [(i, p) for i, p in (ctx["piv_l"] if L else ctx["piv_h"]) if i >= n - 45]
    if len(pv) < 2 or pv[-1][0] < n - 9: return None
    (a, pa), (b, pb) = pv[-2], pv[-1]
    if L and pb < pa and rs[b] > rs[a] + 3 and rs[b] < 42 and c[-1] > o[-1] and c[-1] > h[-2]:
        return {"sl": pb - 0.3 * atr, "info": {"divergence": "bullish", "rsi_prev": round(float(rs[a]), 1), "rsi_now": round(float(rs[b]), 1)}}
    if not L and pb > pa and rs[b] < rs[a] - 3 and rs[b] > 58 and c[-1] < o[-1] and c[-1] < l[-2]:
        return {"sl": pb + 0.3 * atr, "info": {"divergence": "bearish", "rsi_prev": round(float(rs[a]), 1), "rsi_now": round(float(rs[b]), 1)}}
    return None

def x_macd(ctx, L):
    c15 = ctx["c15"]; h, l, c = c15["h"], c15["l"], c15["c"]; atr = float(ctx["atr"][-1]); rs = ctx["rsi"]
    macd = ema(c, 12) - ema(c, 26); hist = macd - ema(macd, 9)
    if L and hist[-1] > 0 and hist[-2] <= 0 and c[-1] > ctx["e50"][-1] and 48 <= rs[-1] <= 68:
        return {"sl": float(l[-6:].min()) - 0.3 * atr, "info": {"macd_hist": r6(float(hist[-1])), "rsi15": round(float(rs[-1]), 1)}}
    if not L and hist[-1] < 0 and hist[-2] >= 0 and c[-1] < ctx["e50"][-1] and 32 <= rs[-1] <= 52:
        return {"sl": float(h[-6:].max()) + 0.3 * atr, "info": {"macd_hist": r6(float(hist[-1])), "rsi15": round(float(rs[-1]), 1)}}
    return None

def x_bb_revert(ctx, L):
    reg = ctx["reg"]
    if not (reg["state_1h"] == "RANGE" or (reg["state_1h"] == "MIXED" and reg["adx_1h"] < 24)): return None
    c15 = ctx["c15"]; h, l, c, o = c15["h"], c15["l"], c15["c"], c15["o"]; atr = float(ctx["atr"][-1]); rs = ctx["rsi"]
    ma, up, lo, bw = _bb(c)
    if L and (c[-4:-1] < lo[-4:-1]).any() and c[-1] > lo[-1] and c[-1] > o[-1] and rs[-4:].min() <= 36:
        return {"sl": float(l[-3:].min()) - 0.3 * atr, "tp": float(ma[-1]) - TP_BUFFER_ATR * atr, "info": {"band": "lower BB(20,2) reclaimed", "mid": r6(float(ma[-1]))}}
    if not L and (c[-4:-1] > up[-4:-1]).any() and c[-1] < up[-1] and c[-1] < o[-1] and rs[-4:].max() >= 64:
        return {"sl": float(h[-3:].max()) + 0.3 * atr, "tp": float(ma[-1]) + TP_BUFFER_ATR * atr, "info": {"band": "upper BB(20,2) reclaimed", "mid": r6(float(ma[-1]))}}
    return None

def x_supertrend(ctx, L):
    c15 = ctx["c15"]; atr = float(ctx["atr"][-1])
    d, line = _supertrend(c15["h"], c15["l"], c15["c"])
    flipped = (d[-1] == 1 and (d[-3:-1] == -1).any()) if L else (d[-1] == -1 and (d[-3:-1] == 1).any())
    if flipped and ((L and c15["c"][-1] > c15["o"][-1]) or (not L and c15["c"][-1] < c15["o"][-1])):
        return {"sl": float(line[-1]) - 0.1 * atr if L else float(line[-1]) + 0.1 * atr, "info": {"supertrend": "flipped " + ("up" if L else "down"), "line": r6(float(line[-1]))}}
    return None

BREAKOUT_SETUPS = {"DONCHIAN_BREAKOUT", "OPENING_RANGE_BREAK", "NR7_BREAKOUT", "INSIDE_BAR_BREAK", "TRIANGLE_BREAKOUT", "FLAG_BREAKOUT", "BB_SQUEEZE_BREAK"}
BREAKOUT_MIN_SL_ATR = 1.3          # breakout stops must be at least this far from entry: the usual retest wick of the broken level must not reach them
BREAKOUT_RETEST_ATR = 0.4          # breakout entry farther than this above/below the broken level -> resting limit at the level instead of chasing
BREAKOUT_MAX_CLOSE_WICK = 0.35     # the breakout bar must close in its strong 65% (no big rejection wick against the breakout)
EXTENDED_VWAP_SIGMA = 2.0          # no breakout entry beyond this many sigma from daily VWAP (already stretched)

def breakout_ok(ctx, L, btc=None):
    """Quality gate for breakout bars: strong close without a rejection wick, not stretched from VWAP, RSI not already exhausted."""
    if btc and ((L and btc.get("shock") == "UP") or ((not L) and btc.get("shock") == "DOWN")): return False, "breakout in the direction of an active BTC shock (chasing a climax move)"
    c15 = ctx["c15"]; h, l, c, o = c15["h"], c15["l"], c15["c"], c15["o"]; rng = max(float(h[-1] - l[-1]), 1e-12)
    wick = (float(h[-1]) - max(float(o[-1]), float(c[-1]))) / rng if L else (min(float(o[-1]), float(c[-1])) - float(l[-1])) / rng
    if wick > BREAKOUT_MAX_CLOSE_WICK: return False, f"breakout bar has a {wick*100:.0f}% rejection wick"
    sd = max(float(ctx["vsd"]), 1e-12); z = (float(c[-1]) - float(ctx["vwap"])) / sd
    if (L and z > EXTENDED_VWAP_SIGMA) or ((not L) and z < -EXTENDED_VWAP_SIGMA): return False, f"breakout already stretched ({z:+.1f} sigma from VWAP)"
    vx = _volx(c15["v"], -1)
    if vx < BREAKOUT_MIN_VOL_X: return False, f"breakout volume only {vx:.1f}x average"
    rs = float(ctx["rsi"][-1])
    if (L and rs > 76) or ((not L) and rs < 24): return False, f"RSI15 already exhausted ({rs:.0f})"
    return True, ""

def x_donchian(ctx, L):
    c15 = ctx["c15"]; h, l, c, v = c15["h"], c15["l"], c15["c"], c15["v"]; atr = float(ctx["atr"][-1])
    hh, ll = float(h[-21:-1].max()), float(l[-21:-1].min())
    if _volx(v, -1) < 1.3: return None
    if L and c[-1] > hh and c[-2] <= hh and c[-1] - hh <= 1.0 * atr: return {"sl": hh - 0.6 * atr, "level": hh, "info": {"channel_high": r6(hh), "volume_x": round(_volx(v, -1), 2)}}
    if not L and c[-1] < ll and c[-2] >= ll and ll - c[-1] <= 1.0 * atr: return {"sl": ll + 0.6 * atr, "level": ll, "info": {"channel_low": r6(ll), "volume_x": round(_volx(v, -1), 2)}}
    return None

def x_orb(ctx, L):
    c15 = ctx["c15"]; t, h, l, c, o, v = c15["t"], c15["h"], c15["l"], c15["c"], c15["o"], c15["v"]; atr = float(ctx["atr"][-1])
    day0 = (int(t[-1]) // 86400) * 86400; idx = np.where(t >= day0)[0]
    if len(idx) < 14 or len(idx) > 88: return None
    hi, lo = float(h[idx[:8]].max()), float(l[idx[:8]].min()); mid = (hi + lo) / 2
    if hi - lo < 1.0 * atr or _volx(v, -1) < 1.3: return None
    if L and c[-1] > hi and c[-2] <= hi and c[-1] > o[-1]: return {"sl": mid - 0.2 * atr, "level": hi, "info": {"opening_range": [r6(lo), r6(hi)], "utc_range": "00:00-02:00"}}
    if not L and c[-1] < lo and c[-2] >= lo and c[-1] < o[-1]: return {"sl": mid + 0.2 * atr, "level": lo, "info": {"opening_range": [r6(lo), r6(hi)], "utc_range": "00:00-02:00"}}
    return None

def x_fib(ctx, L):
    c15 = ctx["c15"]; h, l, c, o = c15["h"], c15["l"], c15["c"], c15["o"]; n = len(c); atr = float(ctx["atr"][-1])
    seg_h, seg_l = h[-40:], l[-40:]; hi_i, lo_i = int(np.argmax(seg_h)), int(np.argmin(seg_l)); hi, lo = float(seg_h[hi_i]), float(seg_l[lo_i])
    if hi - lo < 3 * atr: return None
    if L:
        if not (lo_i < hi_i and hi_i >= 40 - 22): return None
        f50, f618, f786 = hi - 0.5 * (hi - lo), hi - 0.618 * (hi - lo), hi - 0.786 * (hi - lo)
        if l[-3:].min() <= f50 + 0.15 * atr and l[-3:].min() > lo and c[-1] > f618 and c[-1] > o[-1]:
            return {"sl": min(float(l[-3:].min()), f786) - 0.3 * atr, "tp": hi - TP_BUFFER_ATR * atr, "info": {"impulse_low": r6(lo), "impulse_high": r6(hi), "fib50": r6(f50), "fib618": r6(f618)}}
    else:
        if not (hi_i < lo_i and lo_i >= 40 - 22): return None
        f50, f618, f786 = lo + 0.5 * (hi - lo), lo + 0.618 * (hi - lo), lo + 0.786 * (hi - lo)
        if h[-3:].max() >= f50 - 0.15 * atr and h[-3:].max() < hi and c[-1] < f618 and c[-1] < o[-1]:
            return {"sl": max(float(h[-3:].max()), f786) + 0.3 * atr, "tp": lo + TP_BUFFER_ATR * atr, "info": {"impulse_low": r6(lo), "impulse_high": r6(hi), "fib50": r6(f50), "fib618": r6(f618)}}
    return None

def x_exhaustion(ctx, L):
    c15 = ctx["c15"]; h, l, c, o, v = c15["h"], c15["l"], c15["c"], c15["o"], c15["v"]; atr = float(ctx["atr"][-1]); e50 = ctx["e50"]
    for j in (-1, -2):
        rng = max(float(h[j] - l[j]), 1e-12); vx = _volx(v, j)
        if vx < 2.5: continue
        if L:
            wick = (min(o[j], c[j]) - l[j]) / rng
            if wick >= 0.5 and l[j] <= l[-12:].min() + 1e-12 and (e50[j] - c[j]) >= 2 * atr and c[-1] > o[-1]:
                return {"sl": float(l[j]) - 0.3 * atr, "tp": float(ctx["e21"][-1]) - TP_BUFFER_ATR * atr, "info": {"climax_volume_x": round(vx, 2), "wick_ratio": round(float(wick), 2), "below_ema50_atr": round(float((e50[j] - c[j]) / atr), 1)}}
        else:
            wick = (h[j] - max(o[j], c[j])) / rng
            if wick >= 0.5 and h[j] >= h[-12:].max() - 1e-12 and (c[j] - e50[j]) >= 2 * atr and c[-1] < o[-1]:
                return {"sl": float(h[j]) + 0.3 * atr, "tp": float(ctx["e21"][-1]) + TP_BUFFER_ATR * atr, "info": {"climax_volume_x": round(vx, 2), "wick_ratio": round(float(wick), 2), "above_ema50_atr": round(float((c[j] - e50[j]) / atr), 1)}}
    return None

def x_htf_ema(ctx, L):
    c15, c1h = ctx["c15"], ctx["c1h"]; h, l, c, o = c15["h"], c15["l"], c15["c"], c15["o"]; atr = float(ctx["atr"][-1])
    e50h = float(ema(c1h["c"], 50)[-1]); rng = max(float(h[-1] - l[-1]), 1e-12)
    if L and l[-1] <= e50h + 0.2 * atr and c[-1] > e50h and c[-1] > o[-1] and (min(o[-1], c[-1]) - l[-1]) / rng >= 0.3:
        return {"sl": min(float(l[-2:].min()), e50h) - 0.3 * atr, "info": {"ema50_1h": r6(e50h)}}
    if not L and h[-1] >= e50h - 0.2 * atr and c[-1] < e50h and c[-1] < o[-1] and (h[-1] - max(o[-1], c[-1])) / rng >= 0.3:
        return {"sl": max(float(h[-2:].max()), e50h) + 0.3 * atr, "info": {"ema50_1h": r6(e50h)}}
    return None

def x_range_edge(ctx, L):
    if ctx["reg"]["state_1h"] != "RANGE": return None
    c15 = ctx["c15"]; h, l, c, o = c15["h"], c15["l"], c15["c"], c15["o"]; atr = float(ctx["atr"][-1]); rs = ctx["rsi"]
    hi, lo = float(h[-48:].max()), float(l[-48:].min()); mid = (hi + lo) / 2
    if hi - lo < 3 * atr: return None
    if L and l[-1] <= lo + 0.3 * atr and c[-1] > lo and c[-1] > o[-1] and rs[-1] <= 45:
        return {"sl": float(l[-2:].min()) - 0.3 * atr, "tp": mid - TP_BUFFER_ATR * atr, "info": {"range": [r6(lo), r6(hi)], "edge": "low"}}
    if not L and h[-1] >= hi - 0.3 * atr and c[-1] < hi and c[-1] < o[-1] and rs[-1] >= 55:
        return {"sl": float(h[-2:].max()) + 0.3 * atr, "tp": mid + TP_BUFFER_ATR * atr, "info": {"range": [r6(lo), r6(hi)], "edge": "high"}}
    return None

# ---------------- 6 MORE HIGH-QUALITY SETUPS (smart-money + structure patterns) ----------------
def x_order_block(ctx, L):
    """Order block retest: last opposite candle before a displacement that broke structure; price returns to it for the first time and rejects."""
    c15 = ctx["c15"]; h, l, c, o = c15["h"], c15["l"], c15["c"], c15["o"]; n = len(c); atr = float(ctx["atr"][-1])
    for j in range(n - 3, n - 30, -1):
        body = abs(c[j] - o[j])
        if body < 1.3 * atr: continue
        if L and not (c[j] > o[j] and c[j] > h[j - 6:j].max()): continue
        if not L and not (c[j] < o[j] and c[j] < l[j - 6:j].min()): continue
        ob = None
        for k in range(j - 1, max(j - 5, 1), -1):
            if (L and c[k] < o[k]) or (not L and c[k] > o[k]): ob = k; break
        if ob is None: continue
        zhi, zlo = float(h[ob]), float(l[ob])
        if zhi - zlo < 0.25 * atr or zhi - zlo > 2.0 * atr: continue
        mid = j + 1
        if L:
            if mid < n - 1 and l[mid:n - 1].min() <= zhi: return None             # already retested -> not a first touch
            if l[-1] <= zhi and l[-1] >= zlo - 0.1 * atr and c[-1] > o[-1] and c[-1] > (zlo + zhi) / 2:
                return {"sl": zlo - 0.3 * atr, "info": {"order_block": [r6(zlo), r6(zhi)], "displacement_atr": round(float(body / atr), 2), "bars_ago": int(n - 1 - j)}}
        else:
            if mid < n - 1 and h[mid:n - 1].max() >= zlo: return None
            if h[-1] >= zlo and h[-1] <= zhi + 0.1 * atr and c[-1] < o[-1] and c[-1] < (zlo + zhi) / 2:
                return {"sl": zhi + 0.3 * atr, "info": {"order_block": [r6(zlo), r6(zhi)], "displacement_atr": round(float(body / atr), 2), "bars_ago": int(n - 1 - j)}}
        return None
    return None

def x_fvg(ctx, L):
    """Fair value gap retest: 3-bar imbalance left by an impulsive candle, price returns into the unfilled gap and holds."""
    c15 = ctx["c15"]; h, l, c, o = c15["h"], c15["l"], c15["c"], c15["o"]; n = len(c); atr = float(ctx["atr"][-1])
    for k in range(n - 3, n - 26, -1):
        if L:
            gb, gt = float(h[k - 2]), float(l[k])
            if gt - gb < 0.25 * atr or abs(c[k - 1] - o[k - 1]) < 1.0 * atr or c[k - 1] < o[k - 1]: continue
            if k + 1 < n - 1 and (c[k + 1:n - 1].min() < gb or l[k + 1:n - 1].min() <= gt): return None   # filled/violated before
            if l[-1] <= gt and l[-1] >= gb - 0.1 * atr and c[-1] > o[-1] and c[-1] > gb:
                return {"sl": gb - 0.3 * atr, "info": {"gap": [r6(gb), r6(gt)], "gap_atr": round(float((gt - gb) / atr), 2), "bars_ago": int(n - 1 - k)}}
            return None
        else:
            gt, gb = float(l[k - 2]), float(h[k])
            if gt - gb < 0.25 * atr or abs(c[k - 1] - o[k - 1]) < 1.0 * atr or c[k - 1] > o[k - 1]: continue
            if k + 1 < n - 1 and (c[k + 1:n - 1].max() > gt or h[k + 1:n - 1].max() >= gb): return None
            if h[-1] >= gb and h[-1] <= gt + 0.1 * atr and c[-1] < o[-1] and c[-1] < gt:
                return {"sl": gt + 0.3 * atr, "info": {"gap": [r6(gb), r6(gt)], "gap_atr": round(float((gt - gb) / atr), 2), "bars_ago": int(n - 1 - k)}}
            return None
    return None

def x_flag(ctx, L):
    """Bull/bear flag: strong pole, shallow tight consolidation, volume breakout in the pole direction; measured-move target."""
    c15 = ctx["c15"]; h, l, c, o, v = c15["h"], c15["l"], c15["c"], c15["o"], c15["v"]; n = len(c); atr = float(ctx["atr"][-1])
    if _volx(v, -1) < 1.2: return None
    for m in range(4, 11):
        fh, fl = float(h[-m - 1:-1].max()), float(l[-m - 1:-1].min())
        if fh - fl > 1.3 * atr: continue
        pole = slice(n - m - 9, n - m - 1)
        if L:
            plo, phi = float(l[pole].min()), float(h[pole].max()); move = phi - plo
            if move < 2.5 * atr or np.argmin(l[pole]) > np.argmax(h[pole]) or (phi - fl) / move > 0.45: continue
            if c[-1] > fh and c[-2] <= fh and c[-1] > o[-1]:
                return {"sl": fl - 0.2 * atr, "tp": float(c[-1]) + 0.7 * move, "level": fh, "info": {"pole_atr": round(float(move / atr), 1), "flag_bars": m, "retrace": round(float((phi - fl) / move), 2), "volume_x": round(_volx(v, -1), 2)}}
        else:
            plo, phi = float(l[pole].min()), float(h[pole].max()); move = phi - plo
            if move < 2.5 * atr or np.argmax(h[pole]) > np.argmin(l[pole]) or (fh - plo) / move > 0.45: continue
            if c[-1] < fl and c[-2] >= fl and c[-1] < o[-1]:
                return {"sl": fh + 0.2 * atr, "tp": float(c[-1]) - 0.7 * move, "level": fl, "info": {"pole_atr": round(float(move / atr), 1), "flag_bars": m, "retrace": round(float((fh - plo) / move), 2), "volume_x": round(_volx(v, -1), 2)}}
    return None

def x_pd_reject(ctx, L):
    """Rejection of the previous-day low (long) / high (short): wick through the level, close back, strong wick ratio."""
    c15 = ctx["c15"]; h, l, c, o = c15["h"], c15["l"], c15["c"], c15["o"]; atr = float(ctx["atr"][-1])
    lvl = ctx["pdl"] if L else ctx["pdh"]
    if lvl is None: return None
    for j in (-1, -2):
        rng = max(float(h[j] - l[j]), 1e-12)
        if L:
            if l[j] <= lvl + 0.15 * atr and l[j] >= lvl - 0.6 * atr and c[j] > lvl and (min(o[j], c[j]) - l[j]) / rng >= 0.45 and c[-1] > o[-1] and c[-1] > lvl:
                return {"sl": float(l[-2:].min()) - 0.3 * atr, "info": {"prev_day_low": r6(lvl), "wick_ratio": round(float((min(o[j], c[j]) - l[j]) / rng), 2)}}
        else:
            if h[j] >= lvl - 0.15 * atr and h[j] <= lvl + 0.6 * atr and c[j] < lvl and (h[j] - max(o[j], c[j])) / rng >= 0.45 and c[-1] < o[-1] and c[-1] < lvl:
                return {"sl": float(h[-2:].max()) + 0.3 * atr, "info": {"prev_day_high": r6(lvl), "wick_ratio": round(float((h[j] - max(o[j], c[j])) / rng), 2)}}
    return None

def x_triangle(ctx, L):
    """Ascending (long) / descending (short) triangle: flat level touched 3+ times, higher lows / lower highs, volume breakout, measured move."""
    c15 = ctx["c15"]; h, l, c, o, v = c15["h"], c15["l"], c15["c"], c15["o"], c15["v"]; n = len(c); atr = float(ctx["atr"][-1])
    if _volx(v, -1) < 1.3: return None
    ph = [(i, p) for i, p in ctx["piv_h"] if n - 50 <= i <= n - 4]; pl = [(i, p) for i, p in ctx["piv_l"] if n - 50 <= i <= n - 4]
    if L:
        lvl = float(h[-45:-1].max()); touches = [p for i, p in ph if abs(p - lvl) <= 0.25 * atr]
        if len(touches) < 2 or len(pl) < 2 or pl[-1][1] < pl[-2][1] + 0.2 * atr: return None
        if c[-1] > lvl + 0.05 * atr and c[-2] <= lvl and c[-1] > o[-1] and c[-1] - lvl <= 0.8 * atr:
            base = min(p for _, p in pl); sl = pl[-1][1] - 0.2 * atr
            if lvl - sl > 2.5 * atr: sl = lvl - 1.0 * atr
            return {"sl": sl, "tp": lvl + 0.9 * (lvl - base), "level": lvl, "info": {"flat_level": r6(lvl), "touches": len(touches) + 1, "rising_lows": [r6(pl[-2][1]), r6(pl[-1][1])], "volume_x": round(_volx(v, -1), 2)}}
    else:
        lvl = float(l[-45:-1].min()); touches = [p for i, p in pl if abs(p - lvl) <= 0.25 * atr]
        if len(touches) < 2 or len(ph) < 2 or ph[-1][1] > ph[-2][1] - 0.2 * atr: return None
        if c[-1] < lvl - 0.05 * atr and c[-2] >= lvl and c[-1] < o[-1] and lvl - c[-1] <= 0.8 * atr:
            base = max(p for _, p in ph); sl = ph[-1][1] + 0.2 * atr
            if sl - lvl > 2.5 * atr: sl = lvl + 1.0 * atr
            return {"sl": sl, "tp": lvl - 0.9 * (base - lvl), "level": lvl, "info": {"flat_level": r6(lvl), "touches": len(touches) + 1, "falling_highs": [r6(ph[-2][1]), r6(ph[-1][1])], "volume_x": round(_volx(v, -1), 2)}}
    return None

def x_equal_sweep(ctx, L):
    """Liquidity grab under equal lows (long) / over equal highs (short): 2+ pivots at the same price, swept with volume, closed back inside."""
    c15 = ctx["c15"]; h, l, c, o, v = c15["h"], c15["l"], c15["c"], c15["o"], c15["v"]; n = len(c); atr = float(ctx["atr"][-1])
    pv = [(i, p) for i, p in (ctx["piv_l"] if L else ctx["piv_h"]) if n - 60 <= i <= n - 4]
    vx = max(_volx(v, -1), _volx(v, -2))
    if len(pv) < 2 or vx < 1.3: return None
    for bi in range(len(pv) - 1, 0, -1):
        for ai in range(bi - 1, -1, -1):
            (a, pa), (b, pb) = pv[ai], pv[bi]
            if b - a < 4 or abs(pa - pb) > 0.2 * atr: continue
            lvl = min(pa, pb) if L else max(pa, pb)
            if L and l[-2:].min() < lvl - 0.1 * atr and c[-1] > lvl and c[-1] > o[-1] and l[a + 1:-2].min() >= lvl - 0.15 * atr if len(l[a + 1:-2]) else False:
                return {"sl": float(l[-2:].min()) - 0.3 * atr, "info": {"equal_lows": r6(lvl), "pivots": 2, "volume_x": round(vx, 2)}}
            if (not L) and h[-2:].max() > lvl + 0.1 * atr and c[-1] < lvl and c[-1] < o[-1] and (h[a + 1:-2].max() <= lvl + 0.15 * atr if len(h[a + 1:-2]) else False):
                return {"sl": float(h[-2:].max()) + 0.3 * atr, "info": {"equal_highs": r6(lvl), "pivots": 2, "volume_x": round(vx, 2)}}
    return None

# name -> (function, mode, base score). mode: trend = with the 1h/4h trend, counter = reversal (never against a strong 1h trend), any = regime check is inside the function
EXTRA_SETUPS = {
    "DOUBLE_BOTTOM_TOP": (x_double, "counter", 50), "FAILED_BREAKOUT": (x_failed_break, "counter", 52), "INSIDE_BAR_BREAK": (x_inside_bar, "trend", 48),
    "NR7_BREAKOUT": (x_nr7, "trend", 48), "BB_SQUEEZE_BREAK": (x_bb_squeeze, "trend", 50), "EMA_CROSS_TREND": (x_ema_cross, "trend", 48),
    "RSI_DIVERGENCE": (x_rsi_div, "counter", 48), "MACD_TREND_CROSS": (x_macd, "trend", 46), "BB_MEAN_REVERT": (x_bb_revert, "any", 46),
    "SUPERTREND_FLIP": (x_supertrend, "trend", 48), "DONCHIAN_BREAKOUT": (x_donchian, "trend", 50), "OPENING_RANGE_BREAK": (x_orb, "trend", 48),
    "FIB_PULLBACK": (x_fib, "trend", 52), "EXHAUSTION_REVERSAL": (x_exhaustion, "counter", 50), "HTF_EMA_TOUCH": (x_htf_ema, "trend", 52), "RANGE_EDGE_FADE": (x_range_edge, "any", 46),
    "ORDER_BLOCK_RETEST": (x_order_block, "trend", 54), "FVG_RETEST": (x_fvg, "trend", 52), "FLAG_BREAKOUT": (x_flag, "trend", 52),
    "PREV_DAY_LEVEL_REJECT": (x_pd_reject, "counter", 52), "TRIANGLE_BREAKOUT": (x_triangle, "trend", 52), "EQUAL_LEVEL_SWEEP": (x_equal_sweep, "counter", 54)}
ENABLE_EXTRA = {k: True for k in EXTRA_SETUPS}          # set any of these to False to switch that setup off
ENABLE_EXTRA["DONCHIAN_BREAKOUT"] = False                # 0 wins / 2 losses live (both were climax-volume breaks that reversed) - set True to re-test it
BASE_SCORES = {"SWEEP_RECLAIM": 55, "TREND_PULLBACK": 55, "RANGE_REVERT": 45, "ZONE_BOUNCE": 50, "BREAK_RETEST": 52, "VWAP_RECLAIM": 48, **{k: v[2] for k, v in EXTRA_SETUPS.items()}}

def detect_extra(ctx, btc, rej):
    out = []; reg = ctx["reg"]; atr = float(ctx["atr"][-1]); c15 = ctx["c15"]
    if abs(ctx["px"] - float(c15["c"][-1])) > 0.8 * atr: return out            # price already ran away from the closed trigger bar
    for name, (fn, mode, _) in EXTRA_SETUPS.items():
        if not ENABLE_EXTRA.get(name, True): continue
        for side in ("LONG", "SHORT"):
            L = side == "LONG"
            if mode == "trend" and not trend_ok(reg, L): continue
            if mode == "counter" and htf_against(reg, L): continue
            if not btc_ok(side, btc): continue
            try: r = fn(ctx, L)
            except Exception: r = None
            if not r: continue
            if name in BREAKOUT_SETUPS:
                okb, why = breakout_ok(ctx, L, btc)
                if not okb:
                    rej.append((ctx["sym"], name, side, why)); continue
            cand = make_cand(ctx, name, side, ctx["px"], r["sl"], opp_levels(ctx, side), atr, tp_fixed=r.get("tp"), info=r.get("info"), rej=rej, retest_level=r.get("level"))
            if cand: out.append(cand)
    return out

# ---------------- BTC context ----------------
def btc_context(force=False):
    if not force and STATE["btc"] and time.time() - STATE["btc_ts"] < CTX_CACHE_SEC: return STATE["btc"]
    c15, c1h, c4h = candles("BTCUSD", "15m", 140), candles("BTCUSD", "1h", 150), candles("BTCUSD", "4h", 100)
    reg = htf_regime(c1h, c4h)
    ret1h = (c15["c"][-1] - c15["c"][-5]) / c15["c"][-5] * 100
    ret24 = (c1h["c"][-1] - c1h["c"][-25]) / c1h["c"][-25] * 100 if len(c1h["c"]) > 25 else None
    shock = "DOWN" if ret1h <= -BTC_SHOCK_PCT else "UP" if ret1h >= BTC_SHOCK_PCT else "NONE"   # a fast BTC move is a shock whatever the 1h state says
    ctx = {**reg, "ret_1h_pct": round(float(ret1h), 3), "ret_24h_pct": None if ret24 is None else round(float(ret24), 2), "shock": shock,
           "ret15": np.diff(c15["c"]) / c15["c"][:-1], "close": float(c15["c"][-1])}
    STATE["btc"], STATE["btc_ts"] = ctx, time.time()
    return ctx

def corr_beta(ctx, btc):
    try:
        a = np.diff(ctx["c15"]["c"]) / ctx["c15"]["c"][:-1]; b = btc["ret15"]; m = min(len(a), len(b), 96)
        a, b = a[-m:], b[-m:]
        return round(float(np.corrcoef(a, b)[0, 1]), 2), round(float(np.cov(a, b)[0, 1] / max(np.var(b), 1e-12)), 2)
    except Exception: return None, None

# ---------------- flow data (Binance + Delta book), used for scoring and shown to FLOW models ----------------
def _book_stats(bids, asks):
    if not bids or not asks: return {"error": "empty book"}
    mid = (bids[0][0] + asks[0][0]) / 2
    out = {"spread_bps": round((asks[0][0] - bids[0][0]) / mid * 1e4, 2)}
    for pct in (0.25, 0.5):
        b = sum(p * q for p, q in bids if (mid - p) / mid * 100 <= pct); a = sum(p * q for p, q in asks if (p - mid) / mid * 100 <= pct)
        out[f"imb_{pct}%"] = round((b - a) / (b + a), 3) if b + a else None
    return out

def flow_data(sym):
    out = {}
    def delta_book():
        d = delta_get(f"/v2/l2orderbook/{sym}", {"depth": 50})
        return _book_stats(sorted([(float(x["price"]), float(x["size"])) for x in d.get("buy") or []], key=lambda x: -x[0]),
                           sorted([(float(x["price"]), float(x["size"])) for x in d.get("sell") or []], key=lambda x: x[0]))
    out["delta_book"] = _safe(delta_book)
    b = bn_sym(sym)
    if not b:
        out["binance"] = "NOT_LISTED (Delta-only pair: no Binance funding/OI/taker data)"; return out
    def book():
        d = bn_get("/fapi/v1/depth", {"symbol": b, "limit": 50})
        return _book_stats([(float(p), float(q)) for p, q in d["bids"]], [(float(p), float(q)) for p, q in d["asks"]])
    def funding():
        prem = bn_get("/fapi/v1/premiumIndex", {"symbol": b}); hist = bn_get("/fapi/v1/fundingRate", {"symbol": b, "limit": 30})
        rates = [float(x["fundingRate"]) * 100 for x in hist]; cur = float(prem["lastFundingRate"]) * 100
        return {"now_pct": round(cur, 5), "avg30_pct": round(sum(rates) / len(rates), 5) if rates else None,
                "max30_pct": round(max(rates), 5) if rates else None, "min30_pct": round(min(rates), 5) if rates else None,
                "basis_pct": round((float(prem["markPrice"]) - float(prem["indexPrice"])) / float(prem["indexPrice"]) * 100, 4)}
    def oi():
        hist = bn_get("/futures/data/openInterestHist", {"symbol": b, "period": "15m", "limit": 16}); v = [float(x["sumOpenInterestValue"]) for x in hist]
        return {"chg_1h_pct": round((v[-1] - v[-5]) / v[-5] * 100, 2) if len(v) > 5 and v[-5] else None,
                "chg_4h_pct": round((v[-1] - v[0]) / v[0] * 100, 2) if len(v) > 1 and v[0] else None}
    def ratios():
        ls = bn_get("/futures/data/globalLongShortAccountRatio", {"symbol": b, "period": "15m", "limit": 4})
        tk = bn_get("/futures/data/takerlongshortRatio", {"symbol": b, "period": "15m", "limit": 4})
        return {"long_short_acct": [round(float(x["longShortRatio"]), 3) for x in ls], "taker_buy_sell": [round(float(x["buySellRatio"]), 3) for x in tk]}
    def cvd():
        k = bn_get("/fapi/v1/klines", {"symbol": b, "interval": "15m", "limit": 24})
        d = [2 * float(x[9]) - float(x[5]) for x in k]; vol = sum(float(x[5]) for x in k[-4:]) or 1
        cl = [float(x[4]) for x in k]
        return {"delta_last4_pct_of_vol": round(sum(d[-4:]) / vol * 100, 2), "delta_last8_sign": 1 if sum(d[-8:]) > 0 else -1,
                "price_chg_1h_pct": round((cl[-1] - cl[-5]) / cl[-5] * 100, 3)}
    out["binance_book"], out["funding"], out["oi"], out["ratios"], out["cvd"] = _safe(book), _safe(funding), _safe(oi), _safe(ratios), _safe(cvd)
    return out

# ---------------- scoring ----------------
def score_cand(c, ctx, flow, btc):
    s, why, L = BASE_SCORES.get(c["setup"], 48), [], c["side"] == "LONG"
    reg = ctx["reg"]
    with_1h = (L and reg["state_1h"] == "UP") or (not L and reg["state_1h"] == "DOWN")
    with_4h = (L and reg["trend_4h"] == "UP") or (not L and reg["trend_4h"] == "DOWN")
    against_4h = (L and reg["trend_4h"] == "DOWN") or (not L and reg["trend_4h"] == "UP")
    if with_1h and with_4h: s += 15; why.append("1h+4h trend aligned")
    elif with_1h or with_4h: s += 7; why.append("one HTF aligned")
    if against_4h and c["setup"] != "RANGE_REVERT": s -= 15; why.append("against 4h trend")
    vx = c["info"].get("volume_x")
    if vx and vx >= 1.8: s += 8; why.append(f"sweep volume {vx}x")
    cv = flow.get("cvd") if isinstance(flow, dict) else None
    if isinstance(cv, dict) and "error" not in cv:
        d4 = cv["delta_last4_pct_of_vol"]
        if (L and d4 > 3) or (not L and d4 < -3): s += 10; why.append(f"taker delta agrees ({d4}%)")
        elif (L and d4 < -8) or (not L and d4 > 8): s -= 10; why.append(f"taker delta against ({d4}%)")
    fu = flow.get("funding") if isinstance(flow, dict) else None
    if isinstance(fu, dict) and "error" not in fu:
        f = fu["now_pct"]
        if (L and f >= 0.05) or (not L and f <= -0.05): s -= 8; why.append(f"crowded funding {f}%")
        elif (L and f <= -0.03) or (not L and f >= 0.03): s += 6; why.append(f"funding paying the other side ({f}%)")
    if btc and ((L and btc["state_1h"] == "UP") or (not L and btc["state_1h"] == "DOWN")): s += 5; why.append("BTC 1h trend agrees")
    elif btc and ((L and btc["state_1h"] == "DOWN") or (not L and btc["state_1h"] == "UP")): s -= 6; why.append("BTC 1h trend against")
    sup, res = ctx["sr"]; own, opp = (sup, res) if L else (res, sup)
    near_own = [z for z in own if z["atr_away"] <= 0.6]
    if any(z["strength"] == "MAJOR" for z in near_own): s += 8; why.append("entry at a MAJOR S/R zone")
    elif near_own: s += 3; why.append("entry at an S/R zone")
    elif c["setup"] in ("SWEEP_RECLAIM", "TREND_PULLBACK", "ZONE_BOUNCE", "BREAK_RETEST", "FAILED_BREAKOUT", "HTF_EMA_TOUCH"): s -= 6; why.append("entry not at an S/R zone")
    if opp and opp[0]["atr_away"] < 1.0: s -= 10; why.append(f"opposing zone only {opp[0]['atr_away']} ATR away")
    if c["rr_net"] >= 2.0: s += 5; why.append(f"net R:R {c['rr_net']}")
    if (ctx["spread_bps"] or 0) > 8: s -= 8; why.append("wide spread")
    c["score"], c["why"] = int(max(0, min(100, s))), why
    return c

# ---------------- scan (pure code) ----------------
def scan():
    t0 = time.time()
    tk = load_tickers(); uni = get_universe(tk); btc = _safe(btc_context, True)
    if isinstance(btc, dict) and "error" in btc: rprint("SCAN", f"BTC context failed ({btc['error']}) - BTC filter disabled this cycle"); btc = None
    rej, cands, errs = [], [], []
    def work(sym):
        try:
            ctx = build_ctx(sym, tk[sym]); found = []
            if ENABLE_SWEEP: found += detect_sweep(ctx, btc, rej)
            if ENABLE_PULLBACK: found += detect_pullback(ctx, btc, rej)
            if ENABLE_RANGE: found += detect_range(ctx, btc, rej)
            if ENABLE_BOUNCE: found += detect_bounce(ctx, btc, rej)
            if ENABLE_BREAK_RETEST: found += detect_break_retest(ctx, btc, rej)
            if ENABLE_VWAP_RECLAIM: found += detect_vwap_reclaim(ctx, btc, rej)
            found += detect_extra(ctx, btc, rej)
            return ctx, found
        except Exception as e:
            errs.append((sym, f"{type(e).__name__}: {str(e)[:60]}")); return None, []
    with ThreadPoolExecutor(max_workers=12) as ex: res = list(ex.map(work, uni))
    dis = disabled_setups()
    for name in dis - STATE.setdefault("dis_told", set()): STATE["dis_told"].add(name); rprint("SCAN", f"setup {name} AUTO-DISABLED (record: {setup_board()[name]['w']}/{setup_board()[name]['n']} wins, net ${setup_board()[name]['usd']:+.2f}); add it to KEEP_ENABLED to override")
    ctxs = {}
    for ctx, found in res:
        if ctx:
            ctxs[ctx["sym"]] = ctx
            cands += [f for f in found if f["setup"] not in dis]
    # funnel: flow only for the ones that already passed all structure rules
    with ThreadPoolExecutor(max_workers=6) as ex: flows = dict(zip([c["symbol"] for c in cands], ex.map(lambda c: flow_data(c["symbol"]), cands)))
    for c in cands:
        ctx = ctxs[c["symbol"]]; c["flow"] = flows.get(c["symbol"], {})
        c["corr_to_btc"], c["beta_to_btc"] = corr_beta(ctx, btc) if btc else (None, None)
        c["regime"] = {**ctx["reg"], "btc_state_1h": btc["state_1h"] if btc else None, "btc_ret_1h_pct": btc["ret_1h_pct"] if btc else None}
        c["bars15"] = [[time.strftime("%H:%M", time.gmtime(int(ctx["c15"]["t"][i]) + 19800))] + [r6(float(ctx["c15"][k][i])) for k in ("o", "h", "l", "c", "v")] for i in range(-20, 0)]
        c["sr"] = {"support_zones_below": ctx["sr"][0], "resistance_zones_above": ctx["sr"][1]}
        c["levels"] = {"vwap": r6(ctx["vwap"]), "vwap_-2s": r6(ctx["vwap"] - 2 * ctx["vsd"]), "vwap_+2s": r6(ctx["vwap"] + 2 * ctx["vsd"]),
                       "prev_day_high": ctx["pdh"] and r6(ctx["pdh"]), "prev_day_low": ctx["pdl"] and r6(ctx["pdl"])}
        score_cand(c, ctx, c["flow"], btc)
    best = {}
    for c in cands:                                   # several setups can fire on the same pair/side: keep the best one only
        k = (c["symbol"], c["side"])
        if k not in best or c["score"] > best[k]["score"]: best[k] = c
    cands = list(best.values())
    for i, c in enumerate(sorted(cands, key=lambda x: -x["score"])): c["id"] = f"C{i+1}"
    cands.sort(key=lambda x: -x["score"])
    return {"cands": cands, "rej": rej, "errs": errs, "n": len(uni), "btc": btc, "secs": time.time() - t0}

# ---------------- LLM plumbing (JSON, no tool-calling: faster and no tool-loop timeouts) ----------------
def _nvidia_chat_inner(role, messages, tools=None, retries=2, stats=None, tool_choice=None, effort=None):
    stats = stats if stats is not None else {}
    key = role_key(role)
    if not key: raise RuntimeError(f"no API key for {role}: paste it into NVIDIA_KEYS['{role}']")
    payload = {"model": model_for(role), "messages": messages, "max_tokens": _by_role(ROLE_MAX_TOKENS, role, MAX_TOKENS),
               "temperature": 0.3, "top_p": 1, "stream": True}
    eff = effort if effort is not None else _by_role(ROLE_EFFORT, role, REASONING_EFFORT)
    if eff: payload["reasoning_effort"] = eff
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = {"type": "function", "function": {"name": tool_choice}} if tool_choice else "auto"
    hdr = {"Authorization": f"Bearer {key}", "Accept": "text/event-stream"}
    last = None
    for a in range(retries + 1):
        try:
            resp = requests.post(NVIDIA_URL, headers=hdr, json=payload, stream=True, timeout=(CONNECT_TO, READ_TO))
            stats["connected"] = True
            if resp.status_code != 200:
                last = f"HTTP {resp.status_code}: {resp.text[:300]}"
                if resp.status_code == 400 and isinstance(payload.get("tool_choice"), dict):
                    rprint(role, "model rejected a forced tool_choice, falling back to auto")
                    payload["tool_choice"] = "auto"; continue
                if resp.status_code in (429, 500, 502, 503, 504):
                    time.sleep(3 * (a + 1)); continue
                raise RuntimeError(last)
            content, calls = "", {}
            for line in resp.iter_lines():
                if not line: continue
                line = line.decode("utf-8")
                if not line.startswith("data:"): continue
                data = line[5:].strip()
                if data == "[DONE]": break
                try: ch = json.loads(data)["choices"][0]
                except Exception: continue
                d = ch.get("delta") or {}
                stats["chunks"] = stats.get("chunks", 0) + 1
                if ch.get("finish_reason"): stats["fin"] = ch["finish_reason"]
                if d.get("reasoning_content") or d.get("reasoning"): stats["reasoning"] = stats.get("reasoning", 0) + 1
                if d.get("content"): stats["content"] = stats.get("content", 0) + 1
                content += d.get("content") or ""
                for tc in d.get("tool_calls") or []:
                    i = tc.get("index", 0)
                    slot = calls.setdefault(i, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
                    if tc.get("id"): slot["id"] = tc["id"]
                    fn = tc.get("function") or {}
                    slot["function"]["name"] += fn.get("name") or ""
                    slot["function"]["arguments"] += fn.get("arguments") or ""
            tcs = []
            for i in sorted(calls):
                c = calls[i]; c["id"] = c["id"] or f"call_{i}_{int(time.time())}"; tcs.append(c)
            return {"role": "assistant", "content": content, "tool_calls": tcs}
        except (requests.Timeout, requests.ConnectionError) as e:
            last = f"{type(e).__name__}: {e}"
            rprint(role, f"nvidia attempt {a+1} failed ({last[:80]}), retrying...")
            time.sleep(3 * (a + 1))
    raise RuntimeError(f"NVIDIA API failed for {role}: {last}")

def nvidia_chat(role, messages, tools=None, retries=2, tool_choice=None, effort=None):
    stats = {"chunks": 0, "reasoning": 0, "content": 0, "connected": False}
    done, t0 = threading.Event(), time.time()
    size = len(json.dumps(messages, default=str))
    def beat():
        while not done.wait(30):
            rprint(role, f"...waiting {time.time()-t0:.0f}s | model {model_for(role)} | prompt {size//1000}k chars | connected={stats['connected']} | "
                         f"chunks={stats['chunks']} (reasoning {stats['reasoning']}, text {stats['content']})")
    threading.Thread(target=beat, daemon=True).start()
    try:
        m = _nvidia_chat_inner(role, messages, tools, retries, stats, tool_choice, effort)
        m["finish"] = stats.get("fin")
        names = [c["function"]["name"] for c in m.get("tool_calls") or []]
        rprint(role, f"model replied in {time.time()-t0:.0f}s | {model_for(role)} | prompt {size//1000}k chars | finish={m['finish']} | tool calls: {names or 'none'}")
        return m
    finally:
        done.set()

def parse_json(text):
    if not text: return None
    text = re.sub(r"```(?:json)?", "", text)
    objs, depth, start = [], 0, None
    for i, ch in enumerate(text):
        if ch == "{":
            if depth == 0: start = i
            depth += 1
        elif ch == "}" and depth > 0:
            depth -= 1
            if depth == 0 and start is not None: objs.append(text[start:i + 1])
    for s in reversed(objs):
        try: return json.loads(s)
        except Exception: continue
    return None

def llm_json(role, system, user, need, cancel):
    my = RUN_ID
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    for attempt in range(2):
        if RUN_ID != my or STOP.is_set() or cancel.is_set(): raise RuntimeError("cancelled/stale")
        m = nvidia_chat(role, msgs, retries=1, effort=None if attempt == 0 else "low")
        if RUN_ID != my or cancel.is_set(): raise RuntimeError("cancelled/stale")
        txt = m.get("content") or ""; j = parse_json(txt)
        if isinstance(j, dict) and all(k in j for k in need): return j
        msgs.append({"role": "assistant", "content": txt[:1500] or "(empty)"})
        msgs.append({"role": "user", "content": "Reply with ONLY the JSON object in the required schema, no prose, no markdown."})
    raise RuntimeError("no valid JSON from model")

def run_phase(jobs, deadline, cancel):
    if not jobs: return {}
    ex = ThreadPoolExecutor(max_workers=len(jobs)); futs = {ex.submit(fn): name for name, fn in jobs.items()}
    done, notdone = wait(list(futs), timeout=deadline); res = {}
    for f in done:
        try: res[futs[f]] = f.result()
        except Exception as e: res[futs[f]] = {"_error": str(e)[:150]}
    for f in notdone: res[futs[f]] = {"_error": f"deadline {deadline}s"}
    cancel.set(); ex.shutdown(wait=False, cancel_futures=True)
    return res

def view(c, flow=True, bars=True):
    d = {k: c[k] for k in ("id", "symbol", "side", "setup", "entry_type", "entry_ref", "sl", "tp", "target_level", "rr_net", "risk_pct", "reward_pct", "cost_pct",
                           "atr_pct", "score", "why", "info", "regime", "levels", "sr", "corr_to_btc", "beta_to_btc")}
    if bars: d["last_20_bars_15m_[IST,o,h,l,c,vol]"] = c["bars15"]
    if flow: d["flow"] = c["flow"]
    return d

COMMON = ("Context: a CODE engine already found this setup from CLOSED candles using professional rules. Entry/stop/target are FIXED by code - never invent or change levels. "
          "entry_type MARKET = enter now at entry_ref; entry_type LIMIT = a resting limit order at a zone edge (entry_ref) that is NOT filled yet - price must pull back to it within 30 min, so judge the zone and the stop beyond it, not the current price, and do not call it mid-air. info.limit_at_broken_level means a breakout whose entry is a resting limit at the broken level (retest entry, stop >= ~1 ATR beyond). info.target_clipped_before_MAJOR_zone means the target was already pulled in before a MAJOR opposing zone. Most setups fail; your edge is spotting the ones that will. Be skeptical. Reply with ONLY one JSON object, no prose.")

SCOUT_PROMPT = COMMON + """
You are a SCOUT. You receive 1+ code-detected candidates. Setup types: SWEEP_RECLAIM (stop-run of a swing/prev-day level then close back inside; stop beyond the sweep),
TREND_PULLBACK (1h/4h trend, 15m pullback held EMA50 and re-triggered), RANGE_REVERT (1h ranging, close back inside VWAP -/+2 sigma, target VWAP),
ZONE_BOUNCE (rejection candle - pin bar/engulfing - at a solid S/R zone, target = next opposing zone), BREAK_RETEST (a zone broke with volume, price retested it from the other side and held), VWAP_RECLAIM (with the 1h/4h trend, price dipped through daily VWAP and reclaimed it).
Other standard patterns you may see: DOUBLE_BOTTOM_TOP (neckline break), FAILED_BREAKOUT (bull/bear trap back through a zone), INSIDE_BAR_BREAK, NR7_BREAKOUT, BB_SQUEEZE_BREAK, EMA_CROSS_TREND, RSI_DIVERGENCE, MACD_TREND_CROSS, BB_MEAN_REVERT, SUPERTREND_FLIP, DONCHIAN_BREAKOUT, OPENING_RANGE_BREAK (UTC 00:00-02:00 range), FIB_PULLBACK (50-61.8% retrace of an impulse), EXHAUSTION_REVERSAL (climax volume + long wick far from EMA50), HTF_EMA_TOUCH (1h EMA50 rejection), RANGE_EDGE_FADE, ORDER_BLOCK_RETEST (first return to the last opposite candle before a structure-breaking impulse), FVG_RETEST (return into an unfilled 3-bar imbalance), FLAG_BREAKOUT (pole + tight shallow flag, measured-move target), PREV_DAY_LEVEL_REJECT (wick rejection of yesterday's high/low), TRIANGLE_BREAKOUT (flat level touched 3+ times with rising lows/falling highs), EQUAL_LEVEL_SWEEP (equal highs/lows grabbed then closed back inside). Judge each with the same rules: regime first, then level/zone, then trigger, stop and target.
Check on the bars shown: (1) does price action really show the pattern, with a real rejection wick / momentum candle? (2) is it with the higher-timeframe regime, or a knife-catch? (3) using the support/resistance zones in 'sr' (clustered 15m+1h+4h swings, MAJOR/minor, distance in ATR): is the entry at a zone on our side, is the stop BEYOND that zone (not inside it), and is the target just before the next opposing zone with enough room (>=1 ATR)? An opposing MAJOR zone right in front of the entry, or an entry in mid-air between zones, is a trap. (4) volume / delta / funding confirm or warn? (5) what is the single most likely way this loses?
Pick the single best candidate or NO_SIGNAL. NO_SIGNAL is right most of the time.
JSON: {"decision":"PICK"|"NO_SIGNAL","candidate_id":"C1"|null,"confidence":0-100,"reason":"max 30 words","main_risk":"max 15 words"}"""

FLOW_PROMPT = COMMON + """
You are an ORDER-FLOW analyst. You get ONE candidate and its flow data (Delta + Binance book imbalance, funding vs 30-sample history, open-interest change, long/short and taker ratios, taker-delta). Judge only whether flow SUPPORTS the trade direction.
Rules of thumb: crowded funding in the trade direction + rising OI = squeeze risk against; falling OI with price move = weak move; taker delta agreeing with direction supports; book imbalance is weak evidence (spoofing). If Binance data is missing (Delta-only pair), say so and stay NEUTRAL with low strength - missing data is NOT evidence against the trade.
JSON: {"candidate_id":"C1","verdict":"SUPPORT"|"NEUTRAL"|"CONTRADICT","strength":0-100,"reason":"max 30 words"}"""

MARKET_PROMPT = COMMON + """
You are the MARKET / BTC analyst. You get the shortlisted candidates plus BTC regime (1h state, 4h trend, 1h return, shock flag) and each pair's correlation/beta to BTC. Judge whether the BTC backdrop permits each trade (alts follow BTC; a high-beta long into a BTC dump is a trap; a decorrelated pair is judged on its own).
JSON: {"verdicts":[{"candidate_id":"C1","verdict":"SUPPORT"|"NEUTRAL"|"CONTRADICT","reason":"max 20 words"}],"btc_read":"max 20 words"}"""

JUDGE_PROMPT = COMMON + """
You are the JUDGE. You receive the shortlisted candidates, each with SCOUT confidence, FLOW verdict and the MARKET verdict. Choose the ONE best trade or NO_TRADE.
Debate yourself first: write the strongest case against the best candidate; if it survives, take it. Do not reject a pair merely because Binance flow data is missing. Also reject when an opposing MAJOR S/R zone (see 'sr') sits within ~1 ATR in front of the entry or the stop is inside a zone. Reject when FLOW or MARKET CONTRADICT unless the evidence for the trade is clearly stronger, when the stop is inside obvious noise, or when it is a counter-trend knife-catch. Prefer SWEEP_RECLAIM/TREND_PULLBACK aligned with BTC and flow.
JSON: {"decision":"TRADE"|"NO_TRADE","candidate_id":"C1"|null,"confidence":0-100,"reason":"max 40 words","risks":["..",".."]}"""

def run_scout(role, cands, cancel):
    j = llm_json(role, SCOUT_PROMPT, json.dumps({"candidates": [view(c) for c in cands]}, default=str, separators=(",", ":")),
                 ("decision",), cancel)
    return j

def run_flow(role, c, cancel):
    return llm_json(role, FLOW_PROMPT, json.dumps({"candidate": view(c, bars=False)}, default=str, separators=(",", ":")), ("verdict",), cancel)

def run_market(role, cands, btc, cancel):
    b = {k: v for k, v in (btc or {}).items() if k != "ret15"}
    return llm_json(role, MARKET_PROMPT, json.dumps({"btc": b, "candidates": [view(c, flow=False, bars=False) for c in cands]}, default=str, separators=(",", ":")),
                    ("verdicts",), cancel)

def run_judge(cands, scouts, flows, market, cancel):
    pack = []
    for c in cands:
        d = view(c, bars=False); d["scout"] = scouts.get(c["id"]); d["flow_verdict"] = flows.get(c["id"]); d["market_verdict"] = market.get(c["id"]); pack.append(d)
    return llm_json("JUDGE", JUDGE_PROMPT, json.dumps({"candidates": pack}, default=str, separators=(",", ":")), ("decision",), cancel)

# ---------------- pipeline ----------------
def slots():
    act = active_orders()
    if live_mode_active(): ok = len(act) < LIVE_MAX_ACTIVE; return ok, ok          # ONE limit OR one trade at a time
    nl = sum(1 for o in act if o.get("entry_type") == "LIMIT")
    return (len(act) - nl) < MAX_ORDERS, nl < MAX_LIMIT_ORDERS

def cooldown_ok(sym):
    return time.time() >= STATE["sym_cool"].get(sym, 0)

def llm_pipeline(cands, btc):
    """Returns (chosen_candidate | None, info). chosen None = no trade."""
    info = {"scout": {}, "flow": {}, "market": {}, "judge": None}
    # Phase 1: scouts split the candidates round-robin
    cancel = threading.Event(); jobs = {}
    for i, role in enumerate(SCOUT_ROLES):
        mine = cands[i::SCOUT_GROUPS]
        if mine: jobs[role] = (lambda r=role, m=mine: run_scout(r, m, cancel))
    res = run_phase(jobs, SCOUT_DEADLINE_SEC, cancel); picks, unreviewed = [], []
    for i, role in enumerate(SCOUT_ROLES):
        if role not in res: continue
        r, mine = res[role], cands[i::SCOUT_GROUPS]
        if "_error" in r:
            rprint(role, f"unavailable: {r['_error']}"); unreviewed += mine; continue
        cid = r.get("candidate_id")
        if str(r.get("decision", "")).upper() == "PICK" and any(c["id"] == cid for c in mine):
            picks.append(next(c for c in mine if c["id"] == cid)); info["scout"][cid] = r
            rprint(role, f"PICK {cid} conf {r.get('confidence')} | {r.get('reason')} | risk: {r.get('main_risk')}")
        else:
            rprint(role, f"NO_SIGNAL | {r.get('reason')}")
    if unreviewed and not picks:
        hi = [c for c in unreviewed if c["score"] >= FALLBACK_MIN_SCORE]
        if hi:
            rprint("PIPELINE", f"scouts unavailable -> fallback: code-only candidate(s) with score >= {FALLBACK_MIN_SCORE}")
            picks += hi[:1]; info["scout"][hi[0]["id"]] = {"decision": "FALLBACK_CODE_ONLY"}
    if not picks: return None, info
    # Phase 2: flow (one per pick) + market (all picks)
    cancel = threading.Event(); jobs = {}
    for i, c in enumerate(picks[:FLOW_GROUPS]): jobs[FLOW_ROLES[i]] = (lambda r=FLOW_ROLES[i], cc=c: run_flow(r, cc, cancel))
    if MARKET_ENABLED: jobs["MARKET"] = lambda: run_market("MARKET", picks, btc, cancel)
    res = run_phase(jobs, PHASE2_DEADLINE_SEC, cancel)
    for i, c in enumerate(picks[:FLOW_GROUPS]):
        r = res.get(FLOW_ROLES[i], {"_error": "missing"})
        if "_error" in r: rprint(FLOW_ROLES[i], f"unavailable: {r['_error']}"); continue
        info["flow"][c["id"]] = r; rprint(FLOW_ROLES[i], f"{c['id']} {c['symbol']} {r.get('verdict')} ({r.get('strength')}) | {r.get('reason')}")
    mk = res.get("MARKET", {})
    if "_error" in mk: rprint("MARKET", f"unavailable: {mk['_error']}")
    else:
        for v in mk.get("verdicts") or []:
            if isinstance(v, dict): info["market"][v.get("candidate_id")] = v
        rprint("MARKET", f"{mk.get('btc_read')} | " + ", ".join(f"{k}:{v.get('verdict')}" for k, v in info["market"].items()))
    # hard code rule: flow AND market both contradict -> drop
    keep = []
    for c in picks:
        f, m = (info["flow"].get(c["id"]) or {}).get("verdict"), (info["market"].get(c["id"]) or {}).get("verdict")
        if f == "CONTRADICT" and m == "CONTRADICT": rprint("PIPELINE", f"{c['id']} {c['symbol']} dropped: flow AND market contradict"); continue
        keep.append(c)
    if not keep: return None, info
    # Phase 3: judge
    cancel = threading.Event()
    res = run_phase({"JUDGE": lambda: run_judge(keep, info["scout"], info["flow"], info["market"], cancel)}, JUDGE_DEADLINE_SEC, cancel)["JUDGE"]
    if "_error" in res:
        rprint("JUDGE", f"unavailable: {res['_error']}")
        top = keep[0]
        fv, mv = (info["flow"].get(top["id"]) or {}).get("verdict"), (info["market"].get(top["id"]) or {}).get("verdict")
        if top["score"] >= FALLBACK_MIN_SCORE and (fv != "SUPPORT" or mv == "CONTRADICT"):
            rprint("PIPELINE", f"judge unavailable and flow/market do not both back {top['symbol']} (flow {fv}, market {mv}) -> no trade"); return None, info
        if top["score"] >= FALLBACK_MIN_SCORE:
            rprint("PIPELINE", f"judge unavailable -> fallback to top code score {top['score']} ({top['symbol']})"); info["judge"] = {"decision": "FALLBACK_CODE_ONLY"}; return top, info
        return None, info
    info["judge"] = res
    rprint("JUDGE", f"{res.get('decision')} {res.get('candidate_id')} conf {res.get('confidence')} | {res.get('reason')} | risks: {res.get('risks')}")
    if str(res.get("decision", "")).upper() == "TRADE":
        for c in keep:
            if c["id"] == res.get("candidate_id"): return c, info
    return None, info

# ---------------- order placement (re-validated against LIVE price) ----------------
def place_order(c, info):
    tk = load_tickers().get(c["symbol"])
    if not tk or not tk["last"]: rprint("ORDER", "no live price, skipped"); return False
    L = c["side"] == "LONG"; atr = c["atr15"]; px = tk["last"]
    if tk["spread_bps"] is not None and tk["spread_bps"] > MAX_SPREAD_BPS: rprint("ORDER", f"spread {tk['spread_bps']:.1f}bps too wide, skipped"); return False
    lim = c.get("entry_type") == "LIMIT"
    if not slots()[1 if lim else 0]: rprint("ORDER", "no free " + ("limit" if lim else "market") + " slot, skipped"); return False
    if lim:
        if (L and px <= c["entry_ref"]) or (not L and px >= c["entry_ref"]) or abs(px - c["entry_ref"]) > (LIMIT_MAX_ZONE_ATR + MAX_DRIFT_ATR) * atr:
            rprint("ORDER", "limit level already reached or price moved too far from it, skipped"); return False
    elif abs(px - c["entry_ref"]) > MAX_DRIFT_ATR * atr: rprint("ORDER", f"price moved {abs(px-c['entry_ref'])/atr:.2f} ATR since the signal, skipped"); return False
    sl, tp = c["sl"], c["tp"]
    if (L and (px <= sl or px >= tp)) or (not L and (px >= sl or px <= tp)): rprint("ORDER", "price already beyond SL/TP, skipped"); return False
    if lim: entry, status = c["entry_ref"], "PENDING"
    elif ENTRY_MODE == "LIMIT": entry, status = (px - LIMIT_RETEST_ATR * atr if L else px + LIMIT_RETEST_ATR * atr), "PENDING"
    else:
        entry = (tk["ask"] or px) if L else (tk["bid"] or px); status = "OPEN"
    risk, reward = abs(entry - sl), abs(tp - entry); cost_abs = cost_pct(tk["spread_bps"]) / 100 * entry
    rr = (reward - cost_abs) / (risk + cost_abs) if risk > 0 else 0
    if rr < MIN_RR_CLIPPED - 0.1: rprint("ORDER", f"net R:R at the live price is {rr:.2f} < {MIN_RR_CLIPPED}, skipped"); return False
    plan = None
    if live_mode_active():
        plan = live_plan(c, entry, sl, tp, status == "PENDING")
        if plan is None: return False
    now = time.time()
    o = {"id": STATE["next_id"], "symbol": c["symbol"], "side": c["side"], "setup": c["setup"], "entry": r6(entry), "sl": sl, "sl_init": sl, "tp": tp,
         "status": status, "created": now, "fill_time": now if status == "OPEN" else None, "last_ts": int(now // 60) * 60, "fill_candle": int(now // 60) * 60,
         "rr_net": round(rr, 2), "score": c["score"], "be_done": False, "risk_abs": risk, "exit_price": None, "result": None, "pnl_pct": None, "pnl_usd": None,
         "reason": (info.get("judge") or {}).get("reason"), "bar_ts": c["bar_ts"], "cancel_after_min": LIMIT_EXPIRE_MIN, "entry_type": "LIMIT" if (lim or ENTRY_MODE == "LIMIT") else "MARKET", "atr15": atr, "mae_px": None, "mfe_px": None, "btc_ret_1h": (STATE.get("btc") or {}).get("ret_1h_pct")}
    STATE["next_id"] += 1; ORDERS.append(o); STATE["batch_placed"] += 1; STATE["trades_today"] += 1; save_log()
    if plan is not None:
        o["notional_usd"] = round(plan["notional"], 4); o["lots"] = plan["lots"]
        print(f"   SIZE {plan['lots']} lots {c['symbol']} ({LIVE_SIZE_MODE} {LIVE_MARGIN_PCT}% of ${plan['avail']:.3f} margin x{plan['lev']:.0f}) | notional ${plan['notional']:.2f} | margin ~${plan['margin']:.3f} | loss at SL ~${plan['loss_sl']:.4f}" + (f" | {plan['why']}" if plan['why'] else ""), flush=True)
        if live_on():
            if not live_send(o, plan):
                ORDERS.remove(o); STATE["trades_today"] = max(0, STATE["trades_today"] - 1); STATE["next_id"] -= 1; save_log(); return False
        else:
            print("   DRY RUN would send: POST /v2/orders " + json.dumps(live_body(o, plan["lots"], plan["prod"])), flush=True)
    print(f"\n{'🟢 ENTERED' if status == 'OPEN' else '🟡 LIMIT PLACED'} #{o['id']} {o['symbol']} {o['side']} [{o['setup']}] entry {fnum(o['entry'])} | SL {fnum(sl)} | TP {fnum(tp)} | "
          f"net R:R {o['rr_net']} | risk {risk/entry*100:.2f}% reward {reward/entry*100:.2f}% | score {c['score']}\n   why: {o['reason']}\n", flush=True)
    return True

# ---------------- paper engine ----------------
def setup_board():
    d = {}
    for o in ORDERS:
        if o["status"] == "CLOSED" and o.get("pnl_pct") is not None:
            s = d.setdefault(o["setup"], {"n": 0, "w": 0, "usd": 0.0}); s["n"] += 1; s["w"] += o["pnl_pct"] > 0; s["usd"] += o["pnl_usd"] or 0.0
    return d

def disabled_setups():
    if not AUTO_DISABLE: return set()
    return {k for k, s in setup_board().items() if k not in KEEP_ENABLED and s["n"] >= AUTO_DISABLE_MIN_TRADES and 100 * s["w"] / s["n"] <= AUTO_DISABLE_MAX_WINRATE and s["usd"] < 0}

def print_stats():
    cl = [o for o in ORDERS if o["status"] == "CLOSED" and o["pnl_pct"] is not None]
    if not cl: return
    dis = disabled_setups()
    mm = [o for o in cl if o.get("mae_r") is not None]
    if mm:
        sh = [o for o in cl if o.get("result") == "SL"]; hunted = sum(1 for o in sh if o.get("stop_hunt"))
        print(f"   JOURNAL: avg MAE {sum(o['mae_r'] for o in mm)/len(mm):.2f}R | avg MFE {sum(o['mfe_r'] for o in mm)/len(mm):.2f}R | winners avg MAE {sum(o['mae_r'] for o in mm if o['pnl_pct']>0)/max(1,sum(1 for o in mm if o['pnl_pct']>0)):.2f}R | "
              f"stop-outs later reaching target: {hunted}/{len(sh)}", flush=True)
    print("   SETUP BOARD: " + " | ".join(f"{k} {s['w']}W/{s['n']-s['w']}L ${s['usd']:+.4f}{' [AUTO-OFF]' if k in dis else ''}" for k, s in sorted(setup_board().items(), key=lambda kv: -kv[1]['n'])), flush=True)
    w = sum(1 for o in cl if o["pnl_pct"] > 0)
    by = Counter(o["setup"] for o in cl); wins = Counter(o["setup"] for o in cl if o["pnl_pct"] > 0)
    print(f"   STATS: {len(cl)} closed | {w} win / {len(cl)-w} lose | win rate {100*w/len(cl):.0f}% | net ${sum(o['pnl_usd'] for o in cl):+.4f} | "
          + " ".join(f"{k}:{wins[k]}/{by[k]}" for k in by) + "\n", flush=True)

def stop_fill(o):
    f = STOP_SLIPPAGE_BPS / 10000.0
    return r6(o["sl"] * (1 - f) if o["side"] == "LONG" else o["sl"] * (1 + f))

def close_order(o, result, exit_price, ts):
    gross = (exit_price - o["entry"]) / o["entry"] * 100 * (1 if o["side"] == "LONG" else -1)
    net = gross - FEE_PCT_ROUNDTRIP
    o.update(status="CLOSED", exit_time=ts, exit_price=exit_price, result=result, pnl_pct=round(net, 3), pnl_usd=round((o.get("notional_usd") or POSITION_USD) * net / 100, 4))
    rk = o.get("risk_abs") or 0
    if rk > 0 and o.get("mae_px") is not None:
        L = o["side"] == "LONG"
        o["mae_r"] = round(max(0.0, (o["entry"] - o["mae_px"]) if L else (o["mae_px"] - o["entry"])) / rk, 2)
        o["mfe_r"] = round(max(0.0, (o["mfe_px"] - o["entry"]) if L else (o["entry"] - o["mfe_px"])) / rk, 2)
    o["held_min"] = round((ts - (o.get("fill_time") or ts)) / 60, 1)
    if result == "SL": o["watch_until"] = ts + STOP_HUNT_WATCH_MIN * 60
    save_log()
    if net > 0: STATE["consec_losses"] = 0
    else:
        STATE["consec_losses"] += 1; STATE["sym_cool"][o["symbol"]] = time.time() + SYMBOL_COOLDOWN_MIN * 60
        if STATE["consec_losses"] >= MAX_CONSEC_LOSSES:
            STATE["pause_until"] = time.time() + LOSS_PAUSE_MIN * 60; STATE["consec_losses"] = 0
            print(f"⏸  {MAX_CONSEC_LOSSES} losses in a row -> trading paused {LOSS_PAUSE_MIN} min (market is not giving clean setups)", flush=True)
    print(f"\n{'✅ WIN' if net > 0 else '❌ LOSE'} ({result}) #{o['id']} {o['symbol']} {o['side']} [{o['setup']}]\n   ENTRY {fnum(o['entry'])} @ {fmt(o['fill_time'])}\n"
          f"   EXIT  {fnum(exit_price)} @ {fmt(ts)} (held {(ts-o['fill_time'])/60:.0f} min) | MAE {o.get('mae_r')}R MFE {o.get('mfe_r')}R\n   PnL {net:+.3f}% (${o['pnl_usd']:+.4f} on ${(o.get('notional_usd') or POSITION_USD):.2f} notional, fees est. incl.)\n", flush=True)
    print_stats()

def cancel_order(o, why, ts):
    o.update(status="CANCELLED", result=why, exit_time=ts); STATE["trades_today"] = max(0, STATE["trades_today"] - 1); save_log()
    print(f"\n⚪ CANCELLED ({why}) #{o['id']} {o['symbol']} {o['side']} limit {fnum(o['entry'])} - never filled\n", flush=True)

def check_order(o, now):
    d = candles(o["symbol"], "1m", 12, closed_only=False)
    tk = load_tickers().get(o["symbol"]) or {}; last = tk.get("last"); L = o["side"] == "LONG"
    for i in range(len(d["t"])):
        t = int(d["t"][i])
        if t < o["last_ts"]: continue
        hi, lo = float(d["h"][i]), float(d["l"][i]); o["last_ts"] = t
        if o["status"] == "PENDING":
            if (L and lo <= o["sl"]) or (not L and hi >= o["sl"]): cancel_order(o, "INVALIDATED_BEFORE_FILL", min(now, t + 60)); return
            if not ((L and lo <= o["entry"]) or (not L and hi >= o["entry"])) and ((L and hi >= o["tp"]) or (not L and lo <= o["tp"])): cancel_order(o, "TARGET_HIT_BEFORE_FILL", min(now, t + 60)); return
            thr = LIMIT_FILL_THROUGH_ATR * (o.get("atr15") or 0)
            if (L and lo <= o["entry"] - thr) or (not L and hi >= o["entry"] + thr):
                o["status"], o["fill_candle"], o["fill_time"] = "OPEN", t, max(o["created"], t); save_log()
                print(f"\n🟢 FILLED #{o['id']} {o['symbol']} {o['side']} @ {fnum(o['entry'])} | TP {fnum(o['tp'])} | SL {fnum(o['sl'])}\n", flush=True)
            else: continue
        o["mae_px"] = min(lo, o["mae_px"]) if (L and o.get("mae_px") is not None) else (max(hi, o["mae_px"]) if (not L and o.get("mae_px") is not None) else (lo if L else hi))
        o["mfe_px"] = max(hi, o["mfe_px"]) if (L and o.get("mfe_px") is not None) else (min(lo, o["mfe_px"]) if (not L and o.get("mfe_px") is not None) else (hi if L else lo))
        sl_hit = (L and lo <= o["sl"]) or (not L and hi >= o["sl"])
        if sl_hit:                                                    # same-candle SL/TP ambiguity -> assume the stop (conservative)
            close_order(o, "SL" if not o["be_done"] else "BE_STOP", stop_fill(o), min(now, t + 60)); return
        if ((L and hi >= o["tp"]) or (not L and lo <= o["tp"])) and t != o["fill_candle"]:
            close_order(o, "TP", o["tp"], min(now, t + 60)); return
        if BREAKEVEN_AT_R and not o["be_done"] and t != o["fill_candle"]:
            if (L and hi >= o["entry"] + BREAKEVEN_AT_R * o["risk_abs"]) or (not L and lo <= o["entry"] - BREAKEVEN_AT_R * o["risk_abs"]):
                off = o["entry"] * FEE_PCT_ROUNDTRIP / 100
                o["sl"], o["be_done"] = r6(o["entry"] + off if L else o["entry"] - off), True; save_log()
                print(f"[{fmt(now)}] #{o['id']} +{BREAKEVEN_AT_R}R reached -> stop moved to breakeven {fnum(o['sl'])}", flush=True)
    if o["status"] == "PENDING":
        b, b0 = STATE.get("btc"), o.get("btc_ret_1h"); waited = (now - o["created"]) / 60
        if b and b0 is not None and time.time() - STATE["btc_ts"] < 600:
            move = b["ret_1h_pct"] - b0                                       # BTC 1h return change since the limit was placed
            if (L and move <= -BTC_SHOCK_PCT) or (not L and move >= BTC_SHOCK_PCT):
                cancel_order(o, f"BTC_FLIPPED_AGAINST ({b0:+.2f}% -> {b['ret_1h_pct']:+.2f}%)", now); return
        if last: print(f"[{fmt(now)}] #{o['id']} {o['symbol']} {o['side']} PENDING limit {fnum(o['entry'])} | price {fnum(last)} ({(last-o['entry'])/o['entry']*100:+.2f}% away) | {waited:.0f}m/{LIMIT_EXPIRE_MIN}m", flush=True)
        if waited >= LIMIT_EXPIRE_MIN: cancel_order(o, "EXPIRED", now)
        return
    if last:
        u = (last - o["entry"]) / o["entry"] * 100 * (1 if L else -1); held = (now - o["fill_time"]) / 60
        print(f"[{fmt(now)}] #{o['id']} {o['symbol']} {o['side']} OPEN price {fnum(last)} | entry {fnum(o['entry'])} | unrealized {u:+.2f}% | TP {fnum(o['tp'])} SL {fnum(o['sl'])}{' (BE)' if o['be_done'] else ''} | held {held:.0f}m/{MAX_HOLD_MIN}m", flush=True)
        if o.get("extended") and o.get("mfe_px") is not None:
            trail = o["mfe_px"] - TRAIL_R * o["risk_abs"] if L else o["mfe_px"] + TRAIL_R * o["risk_abs"]
            if (L and trail > o["sl"]) or (not L and trail < o["sl"]): o["sl"] = r6(trail)
        if held >= MAX_HOLD_MIN:
            prof_r = ((last - o["entry"]) if L else (o["entry"] - last)) / o["risk_abs"]
            if not o.get("extended") and prof_r >= TIMEOUT_EXTEND_MIN_R:
                lock = o["entry"] + TIMEOUT_LOCK_R * o["risk_abs"] if L else o["entry"] - TIMEOUT_LOCK_R * o["risk_abs"]
                if (L and lock > o["sl"]) or (not L and lock < o["sl"]): o["sl"] = r6(lock)
                o["extended"] = True; save_log()
                print(f"[{fmt(now)}] #{o['id']} up {prof_r:+.2f}R at the {MAX_HOLD_MIN}m limit -> NOT cut: stop locked at {fnum(o['sl'])}, trailing {TRAIL_R}R behind the best price (hard stop at {MAX_HOLD_MIN*TIMEOUT_EXTEND_MAX:.0f}m)", flush=True)
            elif not o.get("extended") or held >= MAX_HOLD_MIN * TIMEOUT_EXTEND_MAX: close_order(o, "TIMEOUT", last, now)

def upd_excursion(o, L, px):
    """MAE/MFE from the live price too: 1m candles of thin pairs can miss trades/ticks (BASED peaked +1.65R but the journal said 0.67R and the trail never armed)."""
    try: px = float(px)
    except Exception: return
    if px <= 0: return
    o["mae_px"] = (min(px, o["mae_px"]) if o.get("mae_px") is not None else px) if L else (max(px, o["mae_px"]) if o.get("mae_px") is not None else px)
    o["mfe_px"] = (max(px, o["mfe_px"]) if o.get("mfe_px") is not None else px) if L else (min(px, o["mfe_px"]) if o.get("mfe_px") is not None else px)


def watch_stop_hunts(now):
    for o in ORDERS:
        w = o.get("watch_until")
        if not w or o.get("status") != "CLOSED": continue
        try:
            d = candles(o["symbol"], "1m", 70, closed_only=False); L = o["side"] == "LONG"
            idx = [i for i in range(len(d["t"])) if d["t"][i] >= o["exit_time"] - 60]
            hit = any((L and d["h"][i] >= o["tp"]) or (not L and d["l"][i] <= o["tp"]) for i in idx)
        except Exception: continue
        if hit:
            o["stop_hunt"], o["watch_until"] = True, None; save_log()
            print(f"🎯 STOP-HUNT #{o['id']} {o['symbol']} {o['side']} [{o['setup']}]: stopped out, then price reached the original target anyway (MAE {o.get('mae_r')}R) - the stop was inside the noise", flush=True)
        elif now >= w: o["stop_hunt"], o["watch_until"] = False, None; save_log()

def monitor_tick():
    now = time.time()
    watch_stop_hunts(now)
    for o in active_orders():
        try: (check_live_order if o.get("live") else check_order)(o, now)
        except Exception as e: print(f"[monitor] #{o['id']} {o['symbol']} error: {type(e).__name__}: {e}", flush=True)

# ---------------- one cycle ----------------
def run_cycle():
    my = RUN_ID
    day = datetime.now(IST).strftime("%Y-%m-%d")
    if STATE["day"] != day: STATE["day"], STATE["trades_today"] = day, 0
    if STATE["trades_today"] >= MAX_TRADES_PER_DAY: rprint("CYCLE", "daily trade cap reached"); return
    if time.time() < STATE["pause_until"]: rprint("CYCLE", f"paused after losses until {fmt(STATE['pause_until'])}"); return
    day_loss = sum(o["pnl_usd"] for o in ORDERS if o["status"] == "CLOSED" and o.get("pnl_usd") is not None and datetime.fromtimestamp(o.get("exit_time") or 0, IST).strftime("%Y-%m-%d") == day)
    if day_loss <= -MAX_DAILY_LOSS_USD: rprint("CYCLE", f"daily loss limit reached (${day_loss:+.2f} today) - no new trades until tomorrow"); return
    S = scan()
    if RUN_ID != my: return
    b = S["btc"]
    rprint("SCAN", f"{S['n']} pairs in {S['secs']:.0f}s | BTC 1h {b['state_1h'] if b else '?'} / 4h {b['trend_4h'] if b else '?'} ret1h {b['ret_1h_pct'] if b else '?'}% shock {b['shock'] if b else '?'} | "
                   f"{len(S['cands'])} setups found, {len(S['errs'])} data errors")
    if S["rej"]:
        cnt = Counter(f"{r[1]}: {r[3]}" for r in S["rej"]); rprint("SCAN", "rejected -> " + " | ".join(f"{k} x{v}" for k, v in cnt.most_common(6)))
    fresh = []
    for c in S["cands"]:
        key = (c["symbol"], c["setup"], c["side"], c["bar_ts"])
        if key in STATE["seen"]: continue
        if not cooldown_ok(c["symbol"]): continue
        if any(o["symbol"] == c["symbol"] for o in active_orders()): continue
        if not slots()[1 if c.get("entry_type") == "LIMIT" else 0]: continue
        if sum(1 for o in active_orders() if o["side"] == c["side"]) >= MAX_PER_DIRECTION: continue
        if sum(1 for o in ORDERS if o["symbol"] == c["symbol"] and o["side"] == c["side"] and o["status"] != "CANCELLED"
               and datetime.fromtimestamp(o.get("created") or 0, IST).strftime("%Y-%m-%d") == day) >= MAX_ATTEMPTS_PER_SYMBOL_SIDE: continue
        fresh.append(c)
    for c in S["cands"]:
        SIGNALS.append({"time": fmt(time.time()), **{k: c[k] for k in ("symbol", "setup", "side", "entry_ref", "sl", "tp", "rr_net", "score", "why")}})
    save_signals()
    good = [c for c in fresh if c["score"] >= MIN_SCORE][:MAX_CANDIDATES]
    for c in S["cands"][:6]:
        rprint("SCAN", f"  {c['symbol']:<10} {c['side']:<5} {c['setup']:<15} score {c['score']:>3} net R:R {c['rr_net']} risk {c['risk_pct']}% | {'; '.join(c['why'][:4])}"
                       + ("" if c in good else "  [below MIN_SCORE / seen / cooldown]"))
    if not good: rprint("CYCLE", "NO SETUP worth a trade - waiting (no model calls spent)"); return
    for i, c in enumerate(good): c["id"] = f"C{i+1}"
    for c in good: STATE["seen"][(c["symbol"], c["setup"], c["side"], c["bar_ts"])] = time.time()
    if not LLM_ENABLED: chosen, info = good[0], {"judge": {"reason": "LLM disabled, top code score"}}
    else: chosen, info = llm_pipeline(good, b)
    if RUN_ID != my or STOP.is_set(): return
    if not chosen: rprint("CYCLE", "no trade this cycle (models rejected / unavailable)"); return
    place_order(chosen, info)

def main():
    my = RUN_ID
    print("Models per role: " + " | ".join(f"{r}={model_for(r)}" for r in ROLE_KEYS))
    print(f"v6 started {fmt(time.time())} IST (run {my}) | LIVE4 [{LIVE_MODE}] TP {TP_BUFFER_ATR} ATR before the level | scan {SCAN_EVERY_SEC}s | min score {MIN_SCORE} | min net R:R {MIN_RR_CLIPPED} (MORE-TRADES version) | entry {ENTRY_MODE} | BE at {BREAKEVEN_AT_R}R | max hold {MAX_HOLD_MIN}m | LLM {'ON' if LLM_ENABLED else 'OFF'}")
    pool, fut, next_scan = ThreadPoolExecutor(max_workers=1), None, 0.0
    try:
        while RUN_ID == my and not STOP.is_set():
            t0 = time.time(); monitor_tick()
            if fut is not None and fut.done():
                try: fut.result()
                except Exception as e: print(f"[cycle error] {type(e).__name__}: {e}", flush=True)
                fut = None
            if any(slots()) and fut is None and time.time() >= next_scan:
                next_scan = time.time() + SCAN_EVERY_SEC; fut = pool.submit(run_cycle)
            STOP.wait(max(1, MONITOR_EVERY_SEC - (time.time() - t0)))
    except KeyboardInterrupt: print("\nStopped by user.")
    finally:
        STOP.set(); save_log(); save_signals(); print_stats()
        print("Active orders left:", [(o["id"], o["symbol"], o["status"]) for o in active_orders()])

def load_history():
    """Keep earlier trades across restarts (scoreboard, per-day caps and the journal all depend on them)."""
    try:
        with open(LOG_FILE) as f: old = json.load(f)
    except Exception: return
    if not isinstance(old, list) or ORDERS: return
    ORDERS.extend(old)
    STATE["next_id"] = max([o.get("id", 0) for o in old] + [0]) + 1
    print(f"Loaded {len(old)} earlier trades from {LOG_FILE} ({len(active_orders())} still active)")
    print_stats()

# ====================================================================================================================
#  LIVE EXECUTION - Delta Exchange India (real orders, exchange-side SL/TP, ONE position or limit at a time)
#  LIVE_MODE:  "OFF"  = pure paper (nothing sent)                       <- same as the old paper bot
#              "DRY"  = paper engine + prints the exact order it WOULD send (reads your balance if keys are set)
#              "LIVE" = REAL orders. Also needs LIVE_CONFIRM = "I_UNDERSTAND_REAL_MONEY"
#  Safety: SL/TP are attached to the entry order on the exchange (bracket). If protection is missing the position is
#  closed at once. One active order/position at a time. Kill switch: create a file named STOP_LIVE next to the script.
# ====================================================================================================================
import hmac, hashlib
from decimal import Decimal, ROUND_HALF_UP
from urllib.parse import urlencode

LIVE_MODE    = "OFF"           # "OFF" | "DRY" | "LIVE"  (LIVE_TESTNET = False -> REAL money)
LIVE_CONFIRM = ""   # required for LIVE mode - this is REAL money
# >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>> PUT YOUR DELTA EXCHANGE API KEY + SECRET HERE <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<
# Paste them between the quotes on YOUR machine only (never in a chat). Or leave "" and set env vars DELTA_API_KEY / DELTA_API_SECRET.
# On Delta create the key with TRADING permission only (no withdrawal) and whitelist your IP.
DELTA_API_KEY    = "ND4E1IDCMPQj43bvFNnjNwnVwUAcfD"      # <- Delta DEMO (testnet) API key
DELTA_API_SECRET = "zZUVIZ71brVOumy2t96qFFzo6vdnKds4TvWtoYeEu5xTjArge8GzpbR9oPlV"   # <- Delta DEMO (testnet) API secret
LIVE_TESTNET = False            # False = REAL Delta India account (your key works here). True = testnet, which needs separate testnet keys
LIVE_BASE    = "https://cdn-ind.testnet.deltaex.org" if LIVE_TESTNET else "https://api.india.delta.exchange"

# ======================================== LIVE SETTINGS: HOW MUCH TO TRADE + LEVERAGE ========================================
# Quantity = LIVE_MARGIN_PCT % of your AVAILABLE margin (same as the 10/25/50/75/100% buttons on the Delta order ticket),
# multiplied by leverage, converted to lots. Lots are then reduced if a stop-out would lose more than LIVE_MAX_LOSS_PCT_EQUITY.
# Leverage: a number (e.g. 20), "MAX" (highest Delta accepts per pair), or None (keep whatever the account is set to).
# ===============================================================================================================================
LIVE_MAX_ACTIVE   = 1           # ONE limit order OR one open trade at a time; the next one only after it closes/cancels
LIVE_SIZE_MODE    = "PCT"       # "PCT" = percent of available margin (the 10/25/50/75/100% buttons) | "LOTS" = fixed lots
LIVE_MARGIN_PCT   = 99          # like the 50% button: margin used = this % of available margin (capped at 95 for fees)
LIVE_FIXED_LOTS   = 1           # used when LIVE_SIZE_MODE == "LOTS"
LIVE_LEVERAGE     = "MAX"       # a number (e.g. 20) | "MAX" = the highest leverage Delta accepts for that pair | None = leave the account setting
LIVE_LEVERAGE_CAP = None        # optional ceiling when LIVE_LEVERAGE = "MAX" (e.g. 50)
LIVE_LIQ_SAFETY   = 0.9           # stop must be within 90% of the liquidation distance (at 100x liquidation is ~1% away, so stops wider than ~0.9% are skipped)
LIVE_AUTOCAP_LEV  = False         # False = ALWAYS use the leverage above (100x); trades whose stop is too wide are skipped. True = lower leverage to fit the stop instead
LIVE_MAX_LOSS_PCT_EQUITY = 20   # safety: lots are reduced so a stop-out loses at most this % of available margin
LIVE_MAX_DAILY_LOSS_PCT  = 30   # stop opening new trades for the day after losing this % of the day's starting equity
LIVE_TRIGGER      = "mark_price"        # stop/target trigger: mark_price (spike-safe) | last_traded_price
LIVE_KILL_FILE    = "STOP_LIVE"
LIVE_BLOCK_ON_FOREIGN = True    # also wait while ANY other position/open order exists on the account (e.g. a manual trade)
LIVE_DRY_BALANCE  = 10.0        # DRY mode without keys: pretend the available margin is this many USD
LIVE_SOFT_STOP    = True        # if the exchange stop cannot be moved (breakeven/trail), the bot closes by market itself

_PROD = {}
DELTA_API_KEY, DELTA_API_SECRET = DELTA_API_KEY.strip().strip("\"'").strip(), DELTA_API_SECRET.strip().strip("\"'").strip()   # stray spaces/newlines/quotes are the #1 cause of invalid_api_key
def live_on(): return LIVE_MODE == "LIVE"
def live_mode_active(): return LIVE_MODE in ("DRY", "LIVE")
def _have_keys(): return bool(DELTA_API_KEY and DELTA_API_SECRET)

def dx(method, path, params=None, body=None):
    """Signed Delta request. GET is retried; orders (POST/PUT/DELETE) are NEVER auto-retried (no duplicates)."""
    tries = 3 if method == "GET" else 1; last = None
    for a in range(tries):
        ts = str(int(time.time()))
        qs = ("?" + urlencode(params)) if params else ""
        payload = json.dumps(body, separators=(",", ":")) if body is not None else ""
        sig = hmac.new(DELTA_API_SECRET.encode(), (method + ts + path + qs + payload).encode(), hashlib.sha256).hexdigest()
        hdr = {"api-key": DELTA_API_KEY, "timestamp": ts, "signature": sig, "User-Agent": "code4-live-bot/1.0", "Content-Type": "application/json", "Accept": "application/json"}
        try: r = _sess.request(method, LIVE_BASE + path + qs, data=payload or None, headers=hdr, timeout=15)
        except (requests.Timeout, requests.ConnectionError) as e:
            last = type(e).__name__
            if method != "GET": raise RuntimeError(f"UNCERTAIN {method} {path}: {last}")
            time.sleep(1.5 * (a + 1)); continue
        try: j = r.json()
        except Exception: j = {}
        if r.status_code == 200 and j.get("success", True): return j.get("result")
        last = f"HTTP {r.status_code} {str(j or r.text)[:240]}"
        if method == "GET" and r.status_code in (429, 500, 502, 503, 504): time.sleep(1.5 * (a + 1)); continue
        break
    raise RuntimeError(f"Delta {method} {path} failed: {last}")

def live_product(sym):
    p = _PROD.get(sym)
    if p: return p
    r = _sess.get(LIVE_BASE + f"/v2/products/{sym}", timeout=10).json().get("result") or {}
    if not r.get("id"): raise RuntimeError(f"product {sym} not found on {LIVE_BASE}")
    p = {"id": int(r["id"]), "sym": sym, "cv": float(r["contract_value"]), "tick": Decimal(str(r["tick_size"])), "lev": float(r.get("default_leverage") or 1), "maxlev": float(r.get("max_leverage") or r.get("default_leverage") or 1)}
    _PROD[sym] = p; return p

def q_price(px, tick):
    d = (Decimal(str(px)) / tick).quantize(Decimal("1"), rounding=ROUND_HALF_UP) * tick
    return format(d, "f")

def live_wallet():
    rows = dx("GET", "/v2/wallet/balances") or []
    best = None
    for w in rows:
        if str(w.get("asset_symbol", "")).upper() in ("USD", "USDT", "USDC"):
            av, bal = float(w.get("available_balance") or 0), float(w.get("balance") or 0)
            if best is None or bal > best[1]: best = (av, bal)
    if best is None: raise RuntimeError("no USD wallet found")
    return best                                          # (available margin, total balance)

def live_position_size(pid):
    r = dx("GET", "/v2/positions", {"product_id": pid})
    if isinstance(r, list): r = r[0] if r else {}
    return int((r or {}).get("size") or 0)

def live_open_orders(pid=None):
    p = {"states": "open,pending"}
    if pid: p["product_ids"] = str(pid)
    return dx("GET", "/v2/orders", p) or []

def live_blockers():
    out = []
    try:
        for p in dx("GET", "/v2/positions/margined") or []:
            if int(p.get("size") or 0) != 0: out.append(f"open position {p.get('product_symbol')} size {p.get('size')}")
    except Exception as e: out.append(f"cannot read positions ({str(e)[:80]})")
    try:
        for o in live_open_orders(): out.append(f"open order {o.get('product_symbol')} #{o.get('id')}")
    except Exception as e: out.append(f"cannot read open orders ({str(e)[:80]})")
    return out

def live_pick_leverage(prod, apply, cap=None):
    """number -> that leverage | "MAX" -> highest the exchange accepts (steps down if rejected) | None -> account setting."""
    if LIVE_LEVERAGE is None: return float(prod["lev"] or 1), False
    if LIVE_LEVERAGE != "MAX": return float(LIVE_LEVERAGE), False
    top = float(prod.get("maxlev") or prod["lev"] or 1)
    if LIVE_LEVERAGE_CAP: top = min(top, float(LIVE_LEVERAGE_CAP))
    if cap: top = float(max(1, int(min(top, cap))))          # keep the stop well away from liquidation instead of skipping the trade
    if not apply: return top, False
    for lv in sorted({top, 200.0, 100.0, 50.0, 25.0, 20.0, 10.0, 5.0, 3.0, 2.0, 1.0}, reverse=True):
        if lv > top: continue
        try: dx("POST", f"/v2/products/{prod['id']}/orders/leverage", body={"leverage": str(int(lv))}); return lv, True
        except Exception as e: rprint("LIVE", f"leverage {lv:.0f}x refused ({str(e)[:70]}), trying lower")
    raise RuntimeError("no leverage value accepted")

def live_size(sym, entry, sl, avail, lev=None):
    p = live_product(sym); cv = p["cv"]; lev = float(lev or LIVE_LEVERAGE or p["lev"] or 1)
    unit = entry * cv                                                       # notional of ONE lot in USD
    lots = LIVE_FIXED_LOTS if LIVE_SIZE_MODE == "LOTS" else int((avail * min(LIVE_MARGIN_PCT, 95) / 100.0 * lev) / unit)
    loss_lot = abs(entry - sl) * cv
    cap = int((avail * LIVE_MAX_LOSS_PCT_EQUITY / 100.0) / loss_lot) if loss_lot > 0 else lots
    why = ""
    if cap < lots: lots, why = cap, f"reduced by the {LIVE_MAX_LOSS_PCT_EQUITY}% max-loss cap"
    if lots * unit / lev > avail: lots = int(avail * lev / unit)            # never ask for more margin than available
    return max(0, lots), {"lev": lev, "unit": unit, "notional": lots * unit, "margin": lots * unit / lev, "loss_sl": lots * loss_lot, "why": why}

def live_plan(c, entry, sl, tp, is_limit):
    """Everything that must be true before a real order is sent. Returns a plan dict or None (and says why)."""
    sym = c["symbol"]
    if os.path.exists(LIVE_KILL_FILE): rprint("LIVE", f"kill file {LIVE_KILL_FILE} present - no new trades"); return None
    if (sl > entry) == (c["side"] == "LONG") or (tp < entry) == (c["side"] == "LONG"): rprint("LIVE", "SL/TP on the wrong side of entry, skipped"); return None
    try:
        if _have_keys(): avail, bal = live_wallet()
        elif live_on(): raise RuntimeError("no API keys")
        else: avail, bal = LIVE_DRY_BALANCE, LIVE_DRY_BALANCE
        p = live_product(sym)
    except Exception as e: rprint("LIVE", f"cannot read account/product ({str(e)[:100]}), skipped"); return None
    day = datetime.now(IST).strftime("%Y-%m-%d")
    if STATE.get("live_eq_day") != day: STATE["live_eq_day"], STATE["live_eq0"] = day, bal
    day_loss = sum(o["pnl_usd"] for o in ORDERS if o["status"] == "CLOSED" and o.get("pnl_usd") is not None and datetime.fromtimestamp(o.get("exit_time") or 0, IST).strftime("%Y-%m-%d") == day)
    if day_loss <= -(LIVE_MAX_DAILY_LOSS_PCT / 100.0) * STATE["live_eq0"]: rprint("LIVE", f"daily loss limit hit (${day_loss:+.3f} vs start ${STATE['live_eq0']:.2f}), no new trades today"); return None
    if _have_keys() and (live_on() or LIVE_BLOCK_ON_FOREIGN):
        bl = live_blockers()
        if bl and LIVE_BLOCK_ON_FOREIGN: rprint("LIVE", "account not flat -> waiting: " + "; ".join(bl[:3])); return None
    stop_pct = abs(entry - sl) / entry * 100
    lev_cap = (100.0 * LIVE_LIQ_SAFETY / stop_pct if stop_pct > 0 else None) if LIVE_AUTOCAP_LEV else None
    if lev_cap is not None and lev_cap < 1: rprint("LIVE", f"stop {stop_pct:.2f}% is too wide for even 1x within the safety margin, skipped"); return None
    try: lev0, applied = live_pick_leverage(p, apply=live_on(), cap=lev_cap)
    except Exception as e: rprint("LIVE", f"cannot set leverage ({str(e)[:100]}), skipped"); return None
    lots, info = live_size(sym, entry, sl, avail, lev0)
    lev = info["lev"]
    if abs(entry - sl) / entry * 100 > 100.0 * LIVE_LIQ_SAFETY / lev: rprint("LIVE", f"stop {abs(entry-sl)/entry*100:.2f}% is too close to liquidation at {lev:.0f}x, skipped"); return None
    if lots < 1:
        need = info["unit"] / lev
        rprint("LIVE", f"skipped: 1 lot of {sym} needs ~${need:.3f} margin (available ${avail:.3f}, max-loss cap {LIVE_MAX_LOSS_PCT_EQUITY}%)"); return None
    return {"lots": int(lots), "prod": p, "avail": avail, "bal": bal, "lev_set": applied, **info}

def live_body(o, lots, prod):
    L = o["side"] == "LONG"; lim = o["entry_type"] == "LIMIT"; t = prod["tick"]
    b = {"product_id": prod["id"], "product_symbol": prod["sym"], "size": int(lots), "side": "buy" if L else "sell",
         "order_type": "limit_order" if lim else "market_order", "client_order_id": f"c4-{o['id']}-{int(time.time())}",
         "bracket_stop_loss_price": q_price(o["sl"], t), "bracket_take_profit_price": q_price(o["tp"], t), "bracket_stop_trigger_method": LIVE_TRIGGER}
    if lim: b.update(limit_price=q_price(o["entry"], t), time_in_force="gtc", post_only=False)
    return b

def live_send(o, plan):
    """Sends the entry (with SL/TP bracket). Returns True if the exchange accepted it."""
    prod = plan["prod"]; body = live_body(o, plan["lots"], prod)
    try:
        if LIVE_LEVERAGE and not plan.get("lev_set"):
            dx("POST", f"/v2/products/{prod['id']}/orders/leverage", body={"leverage": str(int(plan["lev"]))})
        res = dx("POST", "/v2/orders", body=body)
    except Exception as e:
        if str(e).startswith("UNCERTAIN"):                       # request may have gone through: look it up by client id
            time.sleep(2)
            try: res = next((x for x in live_open_orders(prod["id"]) if x.get("client_order_id") == body["client_order_id"]), None)
            except Exception: res = None
            if res is None and live_position_size(prod["id"]) == 0: rprint("LIVE", f"order not found after timeout: {e}"); return False
            if res is None: res = {"id": None, "state": "open", "size": body["size"], "unfilled_size": body["size"]}
        else: rprint("LIVE", f"ORDER REJECTED by the exchange: {str(e)[:260]}"); return False
    o["live"] = {"entry_oid": res.get("id"), "client_oid": body["client_order_id"], "pid": prod["id"], "lots": int(plan["lots"]), "cv": prod["cv"], "tick": str(prod["tick"]), "sl_sent": o["sl"]}
    o["notional_usd"] = round(plan["notional"], 4); o["lots"] = int(plan["lots"]); save_log()
    rprint("LIVE", f"ORDER SENT {body['side'].upper()} {body['size']} lots {prod['sym']} {body['order_type']} id {res.get('id')} state {res.get('state')}")
    if o["entry_type"] == "MARKET":
        fp = res.get("average_fill_price")
        if fp: o["entry"] = float(fp); o["risk_abs"] = abs(o["entry"] - o["sl_init"])
        time.sleep(1.0); live_ensure_protection(o)
    return True

def live_cancel_entry(o):
    lv = o["live"]
    try: dx("DELETE", "/v2/orders", body={"id": lv["entry_oid"], "product_id": lv["pid"]})
    except Exception as e: rprint("LIVE", f"cancel failed/not needed: {str(e)[:120]}")

def live_cancel_all(o):
    try: dx("DELETE", "/v2/orders/all", body={"product_id": o["live"]["pid"]})
    except Exception as e: rprint("LIVE", f"cancel-all note: {str(e)[:100]}")

def live_get_order(o):
    lv = o["live"]
    try: return dx("GET", f"/v2/orders/{lv['entry_oid']}")
    except Exception:
        for st in ("open,pending", "closed,cancelled"):
            try:
                for x in dx("GET", "/v2/orders" if st.startswith("open") else "/v2/orders/history", {"product_ids": str(lv["pid"]), "states": st, "page_size": 50}) or []:
                    if x.get("id") == lv["entry_oid"] or x.get("client_order_id") == lv["client_oid"]: return x
            except Exception: continue
    return None

def live_close(o, reason):
    lv = o["live"]; L = o["side"] == "LONG"
    sz = abs(live_position_size(lv["pid"]))
    if sz == 0: return
    body = {"product_id": lv["pid"], "product_symbol": o["symbol"], "size": sz, "side": "sell" if L else "buy", "order_type": "market_order", "reduce_only": True, "client_order_id": f"c4x-{o['id']}-{int(time.time())}"}
    o["closing_reason"] = reason; save_log()
    dx("POST", "/v2/orders", body=body); rprint("LIVE", f"#{o['id']} closed by market ({reason}) size {sz}")
    time.sleep(1.5); live_cancel_all(o)

def live_move_sl(o, new_sl):
    lv = o["live"]; t = Decimal(lv["tick"])
    try:
        dx("PUT", "/v2/orders/bracket", body={"id": lv["entry_oid"], "product_id": lv["pid"], "product_symbol": o["symbol"],
           "bracket_stop_loss_price": q_price(new_sl, t), "bracket_take_profit_price": q_price(o["tp"], t), "bracket_stop_trigger_method": LIVE_TRIGGER})
        lv["sl_sent"] = new_sl; o["sl_soft"] = False; save_log(); return True
    except Exception as e:
        try:   # the bracket edit can say open_order_not_found once the entry has filled -> edit the resting stop order itself
            for x in live_open_orders(lv["pid"]):
                if x.get("reduce_only") and x.get("stop_price") not in (None, "", "0") and str(x.get("stop_order_type", "stop_loss_order")).startswith("stop_loss"):
                    dx("PUT", "/v2/orders", body={"id": int(x["id"]), "product_id": lv["pid"], "stop_price": q_price(new_sl, t)})
                    lv["sl_sent"] = new_sl; o["sl_soft"] = False; save_log(); rprint("LIVE", f"#{o['id']} exchange stop moved to {fnum(new_sl)} (edited the stop order)"); return True
        except Exception as e2: e = f"{str(e)[:60]} / fallback: {str(e2)[:60]}"
        o["sl_soft"] = True; save_log(); rprint("LIVE", f"#{o['id']} could not move the exchange stop ({str(e)[:140]}) -> software stop at {fnum(new_sl)} is watching")
        return False

def live_ensure_protection(o):
    """A position without a stop-loss on the exchange is never left open."""
    lv = o["live"]
    try:
        if live_position_size(lv["pid"]) == 0: return True
        L = o["side"] == "LONG"
        ords = live_open_orders(lv["pid"])
        if any(x.get("reduce_only") and x.get("stop_price") not in (None, "", "0") for x in ords): return True
        rprint("LIVE", f"#{o['id']} NO STOP-LOSS FOUND on the exchange -> placing a standalone stop now")
        t = Decimal(lv["tick"])
        dx("POST", "/v2/orders", body={"product_id": lv["pid"], "product_symbol": o["symbol"], "size": abs(live_position_size(lv["pid"])), "side": "sell" if L else "buy",
            "order_type": "market_order", "stop_order_type": "stop_loss_order", "stop_price": q_price(o["sl"], t), "stop_trigger_method": LIVE_TRIGGER, "reduce_only": True})
        return True
    except Exception as e:
        rprint("LIVE", f"#{o['id']} PROTECTION FAILED ({str(e)[:140]}) -> closing the position at market")
        try: live_close(o, "PROTECTION_FAILED")
        except Exception as e2: rprint("LIVE", f"!!! EMERGENCY CLOSE FAILED: {e2} - CLOSE THE POSITION MANUALLY ON DELTA !!!")
        return False

def live_exit_price(o):
    lv = o["live"]; L = o["side"] == "LONG"; want = "sell" if L else "buy"
    try:
        fl = dx("GET", "/v2/fills", {"product_ids": str(lv["pid"]), "start_time": int((o["fill_time"] - 120) * 1e6), "page_size": 100}) or []
        fl = [f for f in fl if f.get("side") == want and f.get("order_id") != lv["entry_oid"]]
        n = sum(float(f["size"]) for f in fl)
        if n > 0: return sum(float(f["price"]) * float(f["size"]) for f in fl) / n
    except Exception as e: rprint("LIVE", f"fills lookup failed ({str(e)[:80]}), using last price")
    return (load_tickers().get(o["symbol"]) or {}).get("last") or o["entry"]

def live_finalize(o, now):
    px = live_exit_price(o); rk = o.get("risk_abs") or 1e-9; L = o["side"] == "LONG"
    cr = o.get("closing_reason")
    if cr: res = cr
    elif abs(px - o["tp"]) <= 0.35 * rk or ((L and px >= o["tp"]) or (not L and px <= o["tp"])): res = "TP"
    elif o.get("extended"): res = "TRAIL_STOP"
    elif o.get("be_done"): res = "BE_STOP"
    else: res = "SL"
    live_cancel_all(o); close_order(o, res, r6(px), now)

def live_poll_pending(o, now):
    lv = o["live"]; L = o["side"] == "LONG"
    od = live_get_order(o)
    if od is None: rprint("LIVE", f"#{o['id']} cannot read the entry order, will retry"); return
    size, unf = int(od.get("size") or lv["lots"]), int(od.get("unfilled_size") or 0); filled = size - unf
    if filled > 0:
        if unf > 0 and od.get("state") == "open": live_cancel_entry(o)
        avg = float(od.get("average_fill_price") or o["entry"])
        o.update(status="OPEN", entry=r6(avg), fill_time=now, fill_candle=int(now // 60) * 60, last_ts=int(now // 60) * 60, risk_abs=abs(avg - o["sl_init"]))
        lv["lots"] = filled; o["lots"] = filled; save_log()
        print(f"\n🟢 FILLED (LIVE) #{o['id']} {o['symbol']} {o['side']} {filled} lots @ {fnum(avg)} | TP {fnum(o['tp'])} | SL {fnum(o['sl'])}\n", flush=True)
        live_ensure_protection(o); return
    if od.get("state") == "cancelled": cancel_order(o, "CANCELLED_ON_EXCHANGE", now); return
    last = (load_tickers().get(o["symbol"]) or {}).get("last"); waited = (now - o["created"]) / 60; why = None
    if last:
        if (L and last <= o["sl"]) or (not L and last >= o["sl"]): why = "INVALIDATED_BEFORE_FILL"
        elif (L and last >= o["tp"]) or (not L and last <= o["tp"]): why = "TARGET_HIT_BEFORE_FILL"
    b, b0 = STATE.get("btc"), o.get("btc_ret_1h")
    if not why and b and b0 is not None and time.time() - STATE["btc_ts"] < 600:
        move = b["ret_1h_pct"] - b0
        if (L and move <= -BTC_SHOCK_PCT) or (not L and move >= BTC_SHOCK_PCT): why = f"BTC_FLIPPED_AGAINST ({b0:+.2f}% -> {b['ret_1h_pct']:+.2f}%)"
    if not why and waited >= LIMIT_EXPIRE_MIN: why = "EXPIRED"
    if why:
        live_cancel_entry(o); time.sleep(1.0); od2 = live_get_order(o)
        if od2 and int(od2.get("size") or 0) - int(od2.get("unfilled_size") or 0) > 0: return          # it filled during the cancel: handled next tick
        cancel_order(o, why, now); return
    if last: print(f"[{fmt(now)}] #{o['id']} {o['symbol']} {o['side']} LIVE LIMIT pending {fnum(o['entry'])} | price {fnum(last)} ({(last-o['entry'])/o['entry']*100:+.2f}% away) | {waited:.0f}m/{LIMIT_EXPIRE_MIN}m", flush=True)

def check_live_order(o, now):
    if o["status"] == "PENDING": return live_poll_pending(o, now)
    lv = o["live"]; L = o["side"] == "LONG"
    sz = live_position_size(lv["pid"])
    if sz == 0:
        time.sleep(2)
        if live_position_size(lv["pid"]) == 0: return live_finalize(o, now)
    tk = load_tickers().get(o["symbol"]) or {}; last = tk.get("last")
    try:                                                                       # MAE/MFE from the last few 1m candles
        d = candles(o["symbol"], "1m", 4, closed_only=False)
        for i in range(len(d["t"])):
            if int(d["t"][i]) + 60 < o["fill_time"]: continue
            hi, lo = float(d["h"][i]), float(d["l"][i])
            o["mae_px"] = (min(lo, o["mae_px"]) if o.get("mae_px") is not None else lo) if L else (max(hi, o["mae_px"]) if o.get("mae_px") is not None else hi)
            o["mfe_px"] = (max(hi, o["mfe_px"]) if o.get("mfe_px") is not None else hi) if L else (min(lo, o["mfe_px"]) if o.get("mfe_px") is not None else lo)
    except Exception: pass
    if not last: return
    upd_excursion(o, L, last)
    held = (now - o["fill_time"]) / 60; rk = o["risk_abs"]
    u = (last - o["entry"]) / o["entry"] * 100 * (1 if L else -1)
    print(f"[{fmt(now)}] #{o['id']} {o['symbol']} {o['side']} LIVE OPEN {abs(sz)} lots | price {fnum(last)} | entry {fnum(o['entry'])} | unrealized {u:+.2f}% | TP {fnum(o['tp'])} SL {fnum(o['sl'])}{' (BE)' if o['be_done'] else ''}{' [soft]' if o.get('sl_soft') else ''} | held {held:.0f}m/{MAX_HOLD_MIN}m", flush=True)
    if LIVE_SOFT_STOP and o.get("sl_soft") and ((L and last <= o["sl"]) or (not L and last >= o["sl"])): return live_close(o, "SOFT_STOP")
    if BREAKEVEN_AT_R and not o["be_done"] and ((L and last >= o["entry"] + BREAKEVEN_AT_R * rk) or (not L and last <= o["entry"] - BREAKEVEN_AT_R * rk)):
        off = o["entry"] * FEE_PCT_ROUNDTRIP / 100; new = r6(o["entry"] + off if L else o["entry"] - off)
        o["sl"], o["be_done"] = new, True; live_move_sl(o, new); print(f"[{fmt(now)}] #{o['id']} +{BREAKEVEN_AT_R}R reached -> stop moved to breakeven {fnum(new)}", flush=True)
    if o.get("extended") and o.get("mfe_px") is not None:
        trail = o["mfe_px"] - TRAIL_R * rk if L else o["mfe_px"] + TRAIL_R * rk
        if ((L and trail > o["sl"]) or (not L and trail < o["sl"])) and abs(trail - o["live"].get("sl_sent", o["sl"])) >= 0.15 * rk:
            o["sl"] = r6(trail); live_move_sl(o, o["sl"])
    if held >= MAX_HOLD_MIN:
        prof_r = ((last - o["entry"]) if L else (o["entry"] - last)) / rk
        if not o.get("extended") and prof_r >= TIMEOUT_EXTEND_MIN_R:
            lock = o["entry"] + TIMEOUT_LOCK_R * rk if L else o["entry"] - TIMEOUT_LOCK_R * rk
            if (L and lock > o["sl"]) or (not L and lock < o["sl"]): o["sl"] = r6(lock); live_move_sl(o, o["sl"])
            o["extended"] = True; save_log()
            print(f"[{fmt(now)}] #{o['id']} up {prof_r:+.2f}R at the {MAX_HOLD_MIN}m limit -> NOT cut: stop locked at {fnum(o['sl'])}, trailing {TRAIL_R}R (hard stop at {MAX_HOLD_MIN*TIMEOUT_EXTEND_MAX:.0f}m)", flush=True)
        elif not o.get("extended") or held >= MAX_HOLD_MIN * TIMEOUT_EXTEND_MAX:
            live_close(o, "TIMEOUT")

def live_startup():
    print(f"LIVE EXECUTION: mode {LIVE_MODE} | {LIVE_BASE} | size {LIVE_SIZE_MODE} " + (f"{LIVE_MARGIN_PCT}% of margin x{LIVE_LEVERAGE} leverage" + (f" (cap {LIVE_LEVERAGE_CAP}x)" if LIVE_LEVERAGE_CAP else "") if LIVE_SIZE_MODE == "PCT" else f"{LIVE_FIXED_LOTS} lots")
          + f" | max {LIVE_MAX_ACTIVE} active | max loss/trade {LIVE_MAX_LOSS_PCT_EQUITY}% of margin | daily stop {LIVE_MAX_DAILY_LOSS_PCT}%")
    if LIVE_MODE == "OFF": return
    if LIVE_MODE == "LIVE":
        if LIVE_CONFIRM != "I_UNDERSTAND_REAL_MONEY": raise RuntimeError('LIVE needs LIVE_CONFIRM = "I_UNDERSTAND_REAL_MONEY"')
        if not _have_keys(): raise RuntimeError("LIVE needs DELTA_API_KEY / DELTA_API_SECRET")
    if _have_keys():
        try:
            av, bal = live_wallet(); print(f"   Delta account OK | balance ${bal:.4f} | available margin ${av:.4f}")
            bl = live_blockers()
            if bl: print("   ⚠ account is not flat: " + "; ".join(bl[:4]) + "  -> the bot will wait until it is flat" if LIVE_BLOCK_ON_FOREIGN else "")
        except Exception as e:
            hint = (f"\n   key check: key length {len(DELTA_API_KEY)} (starts {DELTA_API_KEY[:3]}...), secret length {len(DELTA_API_SECRET)}, server {LIVE_BASE}, testnet={LIVE_TESTNET}\n"
                    "   invalid_api_key means THIS server does not know the key: (1) key made on delta.exchange (global) instead of the India site, (2) key made on testnet but LIVE_TESTNET=False (or the reverse), "
                    "(3) key/secret pasted wrong or swapped, (4) key was deleted/disabled. A wrong IP shows a different error (ip_not_whitelisted_for_api_key).") if "invalid_api_key" in str(e) else ""
            if LIVE_MODE == "LIVE": raise RuntimeError(f"cannot read the Delta account: {e}{hint}")
            print(f"   DRY: could not read the account ({str(e)[:100]}) - using ${LIVE_DRY_BALANCE} as the pretend balance{hint}")
    else: print(f"   DRY without keys: pretending ${LIVE_DRY_BALANCE} available margin")
    if LIVE_MODE == "DRY": print("   DRY RUN: the paper engine trades, and every entry prints the exact real order that would be sent. Nothing is sent.")

def startup():
    load_history()
    live_startup()
    missing = [r for r in ROLE_KEYS if not role_key(r)]
    if missing: raise RuntimeError(f"paste your API keys into NVIDIA_KEYS; missing: {missing}")
    tk = load_tickers(); uni = get_universe(tk, 5)
    assert uni, "no pairs from Delta tickers"
    print(f"Delta OK: {len(tk)} perps, top liquid: {uni} | {uni[0]} last {tk[uni[0]]['last']}")
    try: print(f"Binance OK: {load_binance_symbols()} USDT perps")
    except Exception as e: print(f"Binance NOT reachable ({e}) - flow data will be Delta-only, scoring skips flow")
    try:
        b = btc_context(True); print(f"BTC: 1h {b['state_1h']} (ADX {b['adx_1h']}) | 4h {b['trend_4h']} | ret1h {b['ret_1h_pct']}% | shock {b['shock']}")
    except Exception as e: print(f"BTC context FAILED ({e})")
    if LLM_ENABLED:
        def test(r):
            t0 = time.time()
            try: return f"NIM {r} [{model_for(r)}]: {nvidia_chat(r, [{'role':'user','content':'Reply with: ok'}], retries=1)['content'].strip()[:20]} ({time.time()-t0:.1f}s)"
            except Exception as e: return f"NIM {r} [{model_for(r)}]: FAILED {str(e)[:100]}"
        with ThreadPoolExecutor(max_workers=len(ROLE_KEYS)) as ex:
            for line in ex.map(test, list(ROLE_KEYS)): print(line)

if not os.environ.get("CODE4_NO_RUN"):
    startup()
    main()      # stop with the Jupyter interrupt button (or STOP.set() from another cell)
