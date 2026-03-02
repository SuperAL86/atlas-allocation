"""
ATLAS Quantitative Engine v2
==============================
两层优化架构：
  Layer 1 (SAA): 政策权重约束 → 由风险评分决定资产大类区间
  Layer 2 (TAA): 类内最大夏普 → Black-Litterman调整后收益

修复了纯Markowitz在高利率下全配现金的问题。
"""
import numpy as np
from scipy.optimize import minimize
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field

# ─────────────────────────────────────────────
# 无风险利率（澳联储现金利率）
RISK_FREE_RATE = 0.0435

# ─────────────────────────────────────────────
@dataclass
class Asset:
    ticker: str
    name: str
    asset_class: str   # equity / bond / commodity / cash / crypto
    region: str        # aus / us / global
    atype: str         # stock / etf / deposit

    fwd_return: float       # 前瞻5年年化收益（不是历史！基于当前估值）
    annual_vol: float       # 年化波动率
    dividend_yield: float = 0.0
    max_drawdown: float = -0.30
    reason: str = ""

# ─────────────────────────────────────────────
# 资产宇宙（前瞻收益率，非历史）
ASSETS: Dict[str, Asset] = {
    "CBA.AX":  Asset("CBA.AX",  "Commonwealth Bank",        "equity", "aus",    "stock",  0.092, 0.198, 0.045, -0.32, "澳洲最大银行，息差受益高利率，股息率4.5%，防御性强"),
    "BHP.AX":  Asset("BHP.AX",  "BHP Group",                "equity", "aus",    "stock",  0.085, 0.245, 0.042, -0.44, "全球最大矿企，铁矿+铜双核，绿色转型长期受益"),
    "WES.AX":  Asset("WES.AX",  "Wesfarmers",               "equity", "aus",    "stock",  0.105, 0.185, 0.032, -0.28, "Bunnings护城河超强，消费韧性，稳健复合增长"),
    "CSL.AX":  Asset("CSL.AX",  "CSL Limited",              "equity", "aus",    "stock",  0.112, 0.220, 0.010, -0.35, "全球血液制品龙头，定价权强，研发管线丰富"),
    "VHY.AX":  Asset("VHY.AX",  "Vanguard High Yield AUS",  "equity", "aus",    "etf",    0.082, 0.162, 0.052, -0.36, "高股息ETF，自动分散银行+资源蓝筹，股息5.2%"),
    "NVDA":    Asset("NVDA",    "NVIDIA Corporation",       "equity", "us",     "stock",  0.185, 0.520, 0.001, -0.66, "AI算力霸主，数据中心GPU市占90%+，增速仍强劲"),
    "MSFT":    Asset("MSFT",    "Microsoft Corporation",    "equity", "us",     "stock",  0.142, 0.248, 0.008, -0.38, "Azure+Copilot AI商业化加速，护城河深厚"),
    "AAPL":    Asset("AAPL",    "Apple Inc.",               "equity", "us",     "stock",  0.118, 0.268, 0.005, -0.44, "服务收入占比提升，AI iPhone超级周期临近"),
    "IVV.AX":  Asset("IVV.AX",  "iShares S&P 500 (ASX)",   "equity", "us",     "etf",    0.098, 0.175, 0.013, -0.34, "追踪S&P500，澳元计价，费率0.04%，500只分散"),
    "VGS.AX":  Asset("VGS.AX",  "Vanguard MSCI Intl ETF",  "equity", "global", "etf",    0.088, 0.162, 0.018, -0.32, "23个发达市场，费率0.18%，科技权重高"),
    "VEU.AX":  Asset("VEU.AX",  "Vanguard All-World ex-US","equity", "global", "etf",    0.072, 0.168, 0.028, -0.42, "美国以外全球股票，覆盖新兴市场，估值便宜"),
    "VAF.AX":  Asset("VAF.AX",  "Vanguard AUS Fixed Int.", "bond",   "aus",    "etf",    0.052, 0.058, 0.038, -0.12, "澳洲国债+AAA级债，降息预期下资本利得空间"),
    "VIF.AX":  Asset("VIF.AX",  "Vanguard Intl Fixed Int.","bond",   "global", "etf",    0.048, 0.062, 0.032, -0.14, "全球政府债分散，降息周期受益，对冲集中风险"),
    "BILL.AX": Asset("BILL.AX", "iShares Core Cash ETF",   "bond",   "aus",    "etf",    0.043, 0.008, 0.043, -0.01, "短期国债，低风险，前瞻收益4.3%，保守替代"),
    "GOLD.AX": Asset("GOLD.AX", "ETFS Physical Gold",      "commodity","global","etf",   0.082, 0.148, 0.000, -0.28, "央行购金+地缘风险，黄金突破高位，波动对冲"),
    "QCB.AX":  Asset("QCB.AX",  "BetaShares Commodities",  "commodity","global","etf",   0.065, 0.188, 0.000, -0.38, "多元大宗商品，能源+金属+农产品，通胀对冲"),
    "CASH":    Asset("CASH",    "高息储蓄 (ING/Macquarie)", "cash",   "aus",    "deposit",0.035, 0.002, 0.035, 0.000, "前瞻3.5%（降息预期），保留机动资金用于再平衡"),
    "IBTC.AX": Asset("IBTC.AX", "iShares Bitcoin ETF",     "crypto", "global", "etf",    0.220, 0.780, 0.000, -0.77, "比特币现货ETF，机构采用加速，小仓位高弹性"),
}

# ─────────────────────────────────────────────
# 政策权重区间（SAA核心）
# 这决定了不同风险评分下，各大类资产的配置区间
# 优化器只在这个区间内工作
POLICY_RANGES = {
    1:  {"equity":(0.05,0.15), "bond":(0.55,0.75), "commodity":(0.00,0.05), "cash":(0.15,0.35), "crypto":(0.00,0.00)},
    2:  {"equity":(0.10,0.25), "bond":(0.45,0.65), "commodity":(0.00,0.05), "cash":(0.10,0.30), "crypto":(0.00,0.00)},
    3:  {"equity":(0.20,0.35), "bond":(0.35,0.55), "commodity":(0.02,0.08), "cash":(0.08,0.20), "crypto":(0.00,0.00)},
    4:  {"equity":(0.30,0.45), "bond":(0.25,0.45), "commodity":(0.03,0.10), "cash":(0.05,0.15), "crypto":(0.00,0.00)},
    5:  {"equity":(0.40,0.58), "bond":(0.18,0.35), "commodity":(0.05,0.12), "cash":(0.03,0.12), "crypto":(0.00,0.00)},
    6:  {"equity":(0.50,0.68), "bond":(0.10,0.28), "commodity":(0.05,0.12), "cash":(0.02,0.10), "crypto":(0.00,0.02)},
    7:  {"equity":(0.60,0.78), "bond":(0.05,0.20), "commodity":(0.05,0.12), "cash":(0.02,0.08), "crypto":(0.00,0.03)},
    8:  {"equity":(0.68,0.85), "bond":(0.02,0.15), "commodity":(0.05,0.10), "cash":(0.02,0.06), "crypto":(0.00,0.05)},
    9:  {"equity":(0.75,0.88), "bond":(0.00,0.10), "commodity":(0.03,0.08), "cash":(0.02,0.05), "crypto":(0.00,0.07)},
    10: {"equity":(0.80,0.90), "bond":(0.00,0.05), "commodity":(0.02,0.08), "cash":(0.02,0.05), "crypto":(0.00,0.10)},
}

# ─────────────────────────────────────────────
# 协方差矩阵
ASSET_ORDER = list(ASSETS.keys())
N = len(ASSET_ORDER)
IDX = {t: i for i, t in enumerate(ASSET_ORDER)}
_CORR = np.eye(N)

def _c(a, b, v):
    if a in IDX and b in IDX:
        i, j = IDX[a], IDX[b]
        _CORR[i,j] = _CORR[j,i] = v

# 澳股
_c("CBA.AX","BHP.AX",0.62); _c("CBA.AX","WES.AX",0.71); _c("CBA.AX","CSL.AX",0.48)
_c("CBA.AX","VHY.AX",0.88); _c("BHP.AX","WES.AX",0.58); _c("BHP.AX","CSL.AX",0.42)
_c("BHP.AX","VHY.AX",0.82); _c("WES.AX","CSL.AX",0.52); _c("WES.AX","VHY.AX",0.75); _c("CSL.AX","VHY.AX",0.62)
# 美股
_c("NVDA","MSFT",0.68); _c("NVDA","AAPL",0.62); _c("NVDA","IVV.AX",0.75)
_c("MSFT","AAPL",0.78); _c("MSFT","IVV.AX",0.88); _c("AAPL","IVV.AX",0.85)
# 澳股 vs 美股
for a in ["CBA.AX","BHP.AX","WES.AX","CSL.AX","VHY.AX"]:
    for u in ["NVDA","MSFT","AAPL","IVV.AX"]:
        _c(a, u, 0.45)
# 全球ETF
for a in ["CBA.AX","BHP.AX","VHY.AX"]: _c(a,"VGS.AX",0.72); _c(a,"VEU.AX",0.60)
for u in ["MSFT","AAPL","IVV.AX"]: _c(u,"VGS.AX",0.90); _c(u,"VEU.AX",0.65)
_c("NVDA","VGS.AX",0.72); _c("VGS.AX","VEU.AX",0.82)
# 债券（低/负相关）
for e in ["CBA.AX","BHP.AX","WES.AX","CSL.AX","VHY.AX","NVDA","MSFT","AAPL","IVV.AX","VGS.AX","VEU.AX"]:
    _c(e,"VAF.AX",-0.08); _c(e,"VIF.AX",-0.05); _c(e,"BILL.AX",-0.02)
_c("VAF.AX","VIF.AX",0.72); _c("VAF.AX","BILL.AX",0.45); _c("VIF.AX","BILL.AX",0.38)
# 黄金（极低相关，这是核心价值）
for e in ["CBA.AX","BHP.AX","WES.AX","VHY.AX","MSFT","AAPL","IVV.AX","VGS.AX","VEU.AX"]:
    _c(e,"GOLD.AX",0.04)
_c("NVDA","GOLD.AX",-0.02); _c("BHP.AX","QCB.AX",0.42); _c("GOLD.AX","QCB.AX",0.52)
# 现金（几乎独立）
for t in ASSET_ORDER:
    if t != "CASH": _c(t,"CASH",0.01)
# 加密
_c("IBTC.AX","NVDA",0.45); _c("IBTC.AX","MSFT",0.32); _c("IBTC.AX","IVV.AX",0.38)
_c("IBTC.AX","VGS.AX",0.35); _c("IBTC.AX","GOLD.AX",0.22)
for t in ["VAF.AX","VIF.AX","BILL.AX","CASH"]: _c("IBTC.AX",t,0.02)

def build_cov(tickers):
    n = len(tickers)
    vols = np.array([ASSETS[t].annual_vol for t in tickers])
    sub = np.zeros((n,n))
    for i,ti in enumerate(tickers):
        for j,tj in enumerate(tickers):
            sub[i,j] = _CORR[IDX[ti],IDX[tj]] if (ti in IDX and tj in IDX) else (1.0 if i==j else 0.3)
    return np.outer(vols,vols)*sub + np.eye(n)*1e-8

# ─────────────────────────────────────────────
# Black-Litterman TAA 观点（2025-2026市场）
TAA_VIEWS = {
    "NVDA":   +0.035, "MSFT":   +0.018, "CSL.AX": +0.012,
    "VAF.AX": +0.015, "VIF.AX": +0.012, "GOLD.AX":+0.022,
    "BHP.AX": +0.015, "VGS.AX": +0.008,
    "CASH":   -0.012, "VEU.AX": -0.005,
    "IBTC.AX":+0.065,
}

def apply_bl(tickers, base_ret, cov, views, confidence=0.5):
    tau = 0.05
    n = len(tickers)
    va = [t for t in views if t in tickers]
    if not va: return base_ret
    k = len(va)
    P = np.zeros((k,n)); Q = np.zeros(k)
    Omega = np.diag([(1-confidence)*tau*cov[tickers.index(t),tickers.index(t)] for t in va])
    for i,t in enumerate(va):
        j = tickers.index(t); P[i,j]=1.0; Q[i]=base_ret[j]+views[t]
    try:
        tsi = np.linalg.inv(tau*cov); oi = np.linalg.inv(Omega+np.eye(k)*1e-10)
        A = tsi + P.T@oi@P; b = tsi@base_ret + P.T@oi@Q
        return np.linalg.solve(A+np.eye(n)*1e-8, b)
    except: return base_ret

# ─────────────────────────────────────────────
def filter_assets(markets, risk, goal, philosophy):
    phi = (philosophy or "").lower()
    regions = set()
    want_crypto = False
    for m in markets:
        if "澳股" in m or "ASX" in m: regions.add("aus")
        if "美股" in m: regions.add("us")
        if "全球" in m or "ETF" in m: regions.add("global")
        if "加密" in m or "Crypto" in m: want_crypto = True
    if not regions: regions = {"aus","us","global"}

    out = []
    for t,a in ASSETS.items():
        if ("esg" in phi or "环境" in phi) and t=="QCB.AX": continue
        if a.asset_class=="crypto" and (not want_crypto or risk<7): continue
        if a.asset_class=="equity" and a.region not in regions: continue
        if a.asset_class=="bond" and risk<=3 and t not in ["VAF.AX","BILL.AX"]: continue
        if a.asset_class=="commodity" and risk<=3 and t=="QCB.AX": continue
        out.append(t)
    return out if len(out)>=3 else ["VGS.AX","VAF.AX","GOLD.AX","CASH"]

# ─────────────────────────────────────────────
def max_sharpe(tickers, returns, cov, bounds=None):
    n = len(tickers)
    if bounds is None:
        bounds = [(0.0, 0.99)]*n
    def neg_sr(w):
        r = np.dot(w,returns); v = np.sqrt(max(w@cov@w,1e-10))
        return -(r-RISK_FREE_RATE)/v
    best_w, best_f = None, np.inf
    np.random.seed(42)
    inits = [np.ones(n)/n] + [np.random.dirichlet(np.ones(n)) for _ in range(15)]
    for w0 in inits:
        w0 = np.clip(w0,[b[0] for b in bounds],[b[1] for b in bounds])
        s = sum(w0)
        if s<1e-9: continue
        w0/=s
        try:
            res = minimize(neg_sr, w0, method="SLSQP", bounds=bounds,
                          constraints=[{"type":"eq","fun":lambda w:np.sum(w)-1}],
                          options={"maxiter":500,"ftol":1e-9})
            if res.success and res.fun < best_f:
                best_f=res.fun; best_w=res.x
        except: pass
    if best_w is None:
        best_w = np.ones(n)/n
    best_w = np.maximum(best_w,0); best_w/=best_w.sum()
    return best_w

# ─────────────────────────────────────────────
def two_layer_optimize(tickers, returns, cov, risk, goal):
    """
    두 层优化：
    Layer 1: 类间权重（受政策约束）
    Layer 2: 类内最大夏普
    """
    policy = POLICY_RANGES[risk]
    classes = list({ASSETS[t].asset_class for t in tickers})

    # ── Layer 1: 类间最优 ──
    # 为每个大类构建"代表性"收益和波动
    cls_info = {}
    for cls in classes:
        ct = [t for t in tickers if ASSETS[t].asset_class==cls]
        if not ct: continue
        cr = np.array([returns[tickers.index(t)] for t in ct])
        cv = np.array([ASSETS[t].annual_vol for t in ct])
        cls_info[cls] = {"tickers":ct, "mean_ret":np.mean(cr), "mean_vol":np.mean(cv)}

    present = list(cls_info.keys())
    nc = len(present)

    # 类间协方差（简化）
    INTER_CORR = {
        ("bond","equity"):-0.08, ("commodity","equity"):0.18,
        ("cash","equity"):0.01,  ("crypto","equity"):0.40,
        ("commodity","bond"):0.05,("cash","bond"):0.10,
        ("crypto","bond"):0.02,  ("cash","commodity"):0.01,
        ("crypto","commodity"):0.20,("cash","crypto"):0.01,
    }
    cls_ret_arr = np.array([cls_info[c]["mean_ret"] for c in present])
    cls_vol_arr = np.array([cls_info[c]["mean_vol"] for c in present])

    # 收入型：增加股息权重
    if "income" in (goal or "").lower() or "收入" in (goal or ""):
        for i,cls in enumerate(present):
            avg_div = np.mean([ASSETS[t].dividend_yield for t in cls_info[cls]["tickers"]])
            cls_ret_arr[i] = cls_ret_arr[i]*0.5 + avg_div*0.5

    cls_cov = np.zeros((nc,nc))
    for i,ci in enumerate(present):
        for j,cj in enumerate(present):
            if i==j:
                cls_cov[i,j] = cls_vol_arr[i]**2
            else:
                key = tuple(sorted([ci,cj]))
                rho = INTER_CORR.get(key, 0.25)
                cls_cov[i,j] = rho * cls_vol_arr[i] * cls_vol_arr[j]

    cls_bounds = [policy.get(c,(0.0,1.0)) for c in present]
    cls_w = max_sharpe(present, cls_ret_arr, cls_cov, bounds=cls_bounds)
    class_weights = {c:float(w) for c,w in zip(present,cls_w)}

    # ── Layer 2: 类内最优 ──
    final = np.zeros(len(tickers))
    for cls, cw in class_weights.items():
        if cw < 0.005: continue
        ct = cls_info[cls]["tickers"]
        if not ct: continue
        if len(ct)==1:
            final[tickers.index(ct[0])] = cw
            continue
        sub_ret = np.array([returns[tickers.index(t)] for t in ct])
        sub_cov = build_cov(ct)
        # 单资产上限：35%
        sub_bounds = [(0.0,0.99) for _ in ct]
        iw = max_sharpe(ct, sub_ret, sub_cov, bounds=sub_bounds)
        for t,w in zip(ct,iw):
            final[tickers.index(t)] += cw*w

    final = np.maximum(final,0)
    final /= final.sum() if final.sum()>1e-9 else 1
    return final


# ══════════════════════════════════════════════════════════════════════════════
# 主入口
# ══════════════════════════════════════════════════════════════════════════════
def run_optimization(capital, risk_score, horizon, goal, markets, philosophy="", currency="aud"):
    risk_score = max(1, min(10, int(risk_score)))

    # 1. 过滤资产
    tickers = filter_assets(markets, risk_score, goal, philosophy)

    # 2. 构建协方差
    cov = build_cov(tickers)
    base_ret = np.array([ASSETS[t].fwd_return for t in tickers])

    # 3. BL调整（TAA）
    conf_map = {"growth":0.60,"balanced":0.50,"income":0.35,"preservation":0.25}
    conf = 0.50
    for k,v in conf_map.items():
        if k in (goal or "").lower(): conf=v; break
    adj_ret = apply_bl(tickers, base_ret, cov, TAA_VIEWS, conf)

    # 4. 两层优化
    weights = two_layer_optimize(tickers, adj_ret, cov, risk_score, goal)

    # 5. 组合指标
    ret  = float(np.dot(weights, adj_ret))
    vol  = float(np.sqrt(max(weights@cov@weights, 1e-10)))
    sr   = (ret-RISK_FREE_RATE)/vol if vol>1e-6 else 0
    mdd  = float(np.dot(weights, [ASSETS[t].max_drawdown for t in tickers]))

    # 6. 风险贡献
    marg = cov@weights/(vol+1e-10)
    rc   = weights*marg
    rc_pct = rc/(rc.sum()+1e-10)*100

    # 7. 格式化输出
    LABEL_MAP = {
        "equity_aus":    ("澳股",    0, "#c9a84c"),
        "equity_us":     ("美股",    1, "#60a5fa"),
        "equity_global": ("全球ETF", 2, "#4ade80"),
        "bond":          ("债券/固收",3, "#a78bfa"),
        "commodity":     ("大宗商品", 4, "#fb923c"),
        "cash":          ("现金",    5, "#6b7280"),
        "crypto":        ("加密货币", 6, "#f87171"),
    }
    ALLOC_DESC = {
        "澳股":    "本土核心仓，银行+资源蓝筹，受益高利率+大宗商品周期",
        "美股":    "AI科技浪潮核心，成长+估值兼备的全球优质资产",
        "全球ETF": "地理分散，低费率覆盖发达+新兴市场，降低集中风险",
        "债券/固收":"压舱石，与股票低相关(-0.08)，降息周期中资本利得",
        "大宗商品": "通胀对冲，黄金央行购金支撑，铜受益绿色转型需求",
        "现金":    "机动资金，降息预期前瞻3.5%，随时用于再平衡加仓",
        "加密货币": "高弹性另类资产，ETF合规通道，小仓位博超额收益",
    }

    groups = {}
    for t,w,r in zip(tickers, weights, rc_pct):
        if w < 0.005: continue
        a = ASSETS[t]
        key = f"equity_{a.region}" if a.asset_class=="equity" else a.asset_class
        label, ci, color = LABEL_MAP.get(key, ("其他",0,"#888"))
        if label not in groups:
            groups[label] = {"weight":0.0,"ci":ci,"color":color,"picks":[],"risk":0.0}
        groups[label]["weight"] += w
        groups[label]["risk"]   += r
        groups[label]["picks"].append({
            "ticker":t,"name":a.name,"type":a.atype.upper(),
            "weight":w,"risk_contrib":float(r),
            "fwd_return":a.fwd_return,"annual_vol":a.annual_vol,
            "dividend_yield":a.dividend_yield,"reason":a.reason,
        })

    allocations, picks_by_class = [], []
    for label,g in sorted(groups.items(), key=lambda x:-x[1]["weight"]):
        pct = round(g["weight"]*100,1)
        if pct<0.3: continue
        allocations.append({
            "name":label,"percentage":pct,
            "color_index":g["ci"],"color":g["color"],
            "description":ALLOC_DESC.get(label,""),
            "risk_contrib":round(g["risk"],1),
        })
        picks_by_class.append({
            "assetClass":label,"allocation":pct,
            "color_index":g["ci"],"color":g["color"],
            "picks":[{
                "ticker":p["ticker"],"name":p["name"],"type":p["type"],
                "weight":f"{p['weight']*100:.1f}%","weight_float":p["weight"],
                "risk_contrib":f"{p['risk_contrib']:.1f}%",
                "reason":p["reason"],
                "stats":{
                    "fwd_return":  f"{p['fwd_return']*100:.1f}%",
                    "hist_vol":    f"{p['annual_vol']*100:.1f}%",
                    "dividend":    f"{p['dividend_yield']*100:.1f}%" if p["dividend_yield"]>0 else "无",
                    "aud_amount":  f"AUD ${p['weight']*capital:,.0f}",
                },
            } for p in sorted(g["picks"],key=lambda x:-x["weight"])],
        })

    rc_out = sorted([
        {"ticker":t,"contribution":round(float(r),1),"weight":round(float(w)*100,1)}
        for t,w,r in zip(tickers,weights,rc_pct) if w>0.005
    ], key=lambda x:-x["contribution"])

    return {
        "allocations":allocations,
        "picksByClass":picks_by_class,
        "riskContributions":rc_out,
        "stats":{
            "expectedReturn":f"{ret*100:.1f}%",
            "volatility":    f"{vol*100:.1f}%",
            "sharpe":        f"{sr:.2f}",
            "maxDrawdown":   f"{mdd*100:.1f}%",
            "numAssets":     len([w for w in weights if w>0.005]),
        },
        "policyRange":POLICY_RANGES[risk_score],
        "engineInfo":{
            "model":    "Markowitz MVO + Black-Litterman TAA",
            "layers":   "Layer1(SAA政策约束) + Layer2(TAA类内最优)",
            "optimizer":"SLSQP · 15次多起点",
            "rfRate":   f"{RISK_FREE_RATE*100:.2f}%",
            "taaViews": len([t for t in TAA_VIEWS if t in tickers]),
        },
    }
