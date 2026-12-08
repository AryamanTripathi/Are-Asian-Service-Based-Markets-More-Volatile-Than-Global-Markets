import os;
import sys;
import time;
import numpy as np;
import pandas as pd;
import matplotlib;
matplotlib.use('Agg');
import matplotlib.pyplot as plt;
from scipy import stats;
from statsmodels.tsa.stattools import adfuller, kpss;
from statsmodels.stats.diagnostic import het_arch, acorr_ljungbox;
from arch import arch_model;
import yfinance as yf;
from tabulate import tabulate;

IDXS={'BSE SENSEX': '^BSESN', 'Hang Seng Index': '^HSI', 'PSE Index': 'PSEI.PS', 'Dow Jones Global Index': '^W1DOW'};
PRDS={'Global Financial Crisis': ('2007-08-01', '2009-03-31'), 'Chinese Stock Market Crash': ('2015-06-01', '2016-03-31'), 'COVID-19 Recession': ('2020-01-01', '2020-12-31'), 'Russian Invasion of Ukraine': ('2021-10-01', '2022-09-30')};
ALPHA=0.05;
ADFREG='c';
KPSSREG='c';
USELOGPX=False;
MINOBS=30;
STATDIR='stationarity_output';
STATXLSX='stationarity_ADF_KPSS.xlsx';
LAGMAX=20;
PRIMLAG=10;
ARCHDIR='arch_lm_output';
ARCHXLSX='arch_lm_returns.xlsx';
BASE='Dow Jones Global Index';
FAMS=['ARCH', 'GARCH', 'EGARCH', 'GJR-GARCH'];
DIST='t';
SIG=0.1;
MAXP=3;
MAXQ=3;
IC='aic';
LBLAGS=[10, 20];
ARCHMAXLAG=20;
ANN=252;
MDLMINOBS=100;
GATEMODE='params';
MDLDIR='garch_output';
CLRS={'ARCH': '#8c8c8c', 'GARCH': '#1f4e79', 'EGARCH': '#c0504d', 'GJR-GARCH': '#4f8a10'};
PKG=['BSE SENSEX', 'Hang Seng Index', 'PSE Index'];
PORTNM='Equal-Weighted Asian Portfolio';
PORTLONG='Equal-Weighted Portfolio (BSE SENSEX, Hang Seng Index, PSE Index)';
MEANSPECS=[('Constant', 0), ('AR', 1), ('AR', 2), ('AR', 3), ('AR', 4), ('AR', 5)];
FINDIST=['t', 'skewt', 'ged'];
FINMAXP=3;
FINMAXQ=3;
ALPHARLX=0.01;
REQLBMEAN=True;
REQLBSQ=True;
REQARCHLM=True;
REQKS=False;
REQCOEFSIG=False;
KEEPINADM=False;
SIMBAND=0.05;
EQUIMGN=0.1;
BOOTREPS=2000;
BOOTSEED=12345;
FIGLBL='Figure 1';
FINDIR='garch_final_output';
CPORT='#1f4e79';
CBASE='#c0504d';
MAXAR=3;
FIGMAXP=2;
FIGMAXQ=2;
SHOWSPECINLEG=True;
FIGDIR='figure_output';

class Tee:

    def __init__(self, pth):
        self.terminal=sys.stdout;
        self.log=open(pth, 'w', encoding='utf-8');

    def write(self, msg):
        self.terminal.write(msg);
        self.log.write(msg);

    def flush(self):
        self.terminal.flush();
        self.log.flush();

def dlcl(tkr, st, end):
    endincl=(pd.Timestamp(end)+pd.Timedelta(days=1)).strftime('%Y-%m-%d');
    try:
        df=yf.download(tkr, start=st, end=endincl, progress=False, auto_adjust=True);
    except Exception as e:
        print(f'    {tkr}: download failed: {type(e).__name__}: {e}');
        return None;
    if(df is None or df.empty):
        print(f'    {tkr}: no data from Yahoo Finance for {st} to {end}');
        return None;
    if(isinstance(df.columns, pd.MultiIndex)):
        df.columns=df.columns.get_level_values(0);
    if('Close' not in df.columns):
        return None;
    s=df['Close'].dropna();
    s.index=pd.to_datetime(s.index);
    if(s.index.tz is not None):
        s.index=s.index.tz_localize(None);
    return s;

def runadf(x):
    try:
        stat, pval, lag, nobs, crit, _=adfuller(np.asarray(x, float), regression=ADFREG, autolag='AIC');
        return dict(stat=stat, p=pval, lag=lag, c1=crit.get('1%'), c5=crit.get('5%'), c10=crit.get('10%'));
    except Exception as e:
        print(f'    ADF failed: {type(e).__name__}: {e}');
        return dict(stat=np.nan, p=np.nan, lag=np.nan, c1=np.nan, c5=np.nan, c10=np.nan);

def runkpss(x):
    try:
        stat, pval, lag, crit=kpss(np.asarray(x, float), regression=KPSSREG, nlags='auto');
        return dict(stat=stat, p=pval, lag=lag, c1=crit.get('1%'), c5=crit.get('5%'), c10=crit.get('10%'));
    except Exception as e:
        print(f'    KPSS failed: {type(e).__name__}: {e}');
        return dict(stat=np.nan, p=np.nan, lag=np.nan, c1=np.nan, c5=np.nan, c10=np.nan);

def adfvd(pval):
    if(not np.isfinite(pval)):
        return 'n/a';
    return 'Stationary' if pval<ALPHA else 'Non-stationary';

def kpssvd(pval):
    if(not np.isfinite(pval)):
        return 'n/a';
    return 'Stationary' if pval>=ALPHA else 'Non-stationary';

def concl(adfp, kpssp):
    if(not (np.isfinite(adfp) and np.isfinite(kpssp))):
        return 'n/a';
    adfstat=adfp<ALPHA;
    kpssstat=kpssp>=ALPHA;
    if(adfstat and kpssstat):
        return 'Stationary (both tests agree)';
    if(not adfstat and not kpssstat):
        return 'Non-stationary (both tests agree)';
    if(adfstat and not kpssstat):
        return 'Mixed (ADF stationary, KPSS non-stationary)';
    return 'Mixed (ADF non-stationary, KPSS stationary)';

def runstat():
    os.makedirs(STATDIR, exist_ok=True);
    det=[];
    for prdnm, (st, end) in PRDS.items():
        for idxnm, tkr in IDXS.items():
            lbl='log-price' if USELOGPX else 'price';
            print(f'\n{idxnm} | {prdnm} ({lbl} level)');
            try:
                cl=dlcl(tkr, st, end);
            except Exception as e:
                cl=None;
                print(f'    download failed: {type(e).__name__}: {e}');
            if(cl is None or len(cl)<MINOBS):
                print(f'    skipped: only {(0 if cl is None else len(cl))} observations, need {MINOBS}');
                det.append(dict(Index=idxnm, Period=prdnm, N=0, Conclusion='n/a (no/short data)'));
                continue;
            x=np.log(cl.values) if USELOGPX else cl.values;
            adf=runadf(x);
            kp=runkpss(x);
            conc=concl(adf['p'], kp['p']);
            det.append(dict(Index=idxnm, Period=prdnm, N=len(cl), Series='log price' if USELOGPX else 'price', ADF_reg=ADFREG, ADF_stat=round(adf['stat'], 4), ADF_pvalue=round(adf['p'], 4), ADF_lag=adf['lag'], ADF_result=adfvd(adf['p']), ADF_crit_1pct=round(adf['c1'], 3) if np.isfinite(adf['c1']) else np.nan, ADF_crit_5pct=round(adf['c5'], 3) if np.isfinite(adf['c5']) else np.nan, ADF_crit_10pct=round(adf['c10'], 3) if np.isfinite(adf['c10']) else np.nan, KPSS_reg=KPSSREG, KPSS_stat=round(kp['stat'], 4), KPSS_pvalue=round(kp['p'], 4), KPSS_lag=kp['lag'], KPSS_result=kpssvd(kp['p']), KPSS_crit_1pct=round(kp['c1'], 3) if np.isfinite(kp['c1']) else np.nan, KPSS_crit_5pct=round(kp['c5'], 3) if np.isfinite(kp['c5']) else np.nan, KPSS_crit_10pct=round(kp['c10'], 3) if np.isfinite(kp['c10']) else np.nan, Conclusion=conc));
            print(f"    ADF p={adf['p']:.4f} ({adfvd(adf['p'])}), KPSS p={kp['p']:.4f} ({kpssvd(kp['p'])}): {conc}");
    detdf=pd.DataFrame(det);
    summcols=['Index', 'Period', 'N', 'ADF_stat', 'ADF_pvalue', 'ADF_result', 'KPSS_stat', 'KPSS_pvalue', 'KPSS_result', 'Conclusion'];
    summ=detdf[[c for c in summcols if c in detdf.columns]].copy();
    xlsxpth=os.path.join(STATDIR, STATXLSX);
    try:
        with pd.ExcelWriter(xlsxpth, engine='openpyxl') as xw:
            summ.to_excel(xw, sheet_name='Summary', index=False);
            detdf.to_excel(xw, sheet_name='Full_Detail', index=False);
        print(f'\nWrote {xlsxpth} (sheets: Summary, Full_Detail)');
    except Exception as e:
        detdf.to_csv(os.path.join(STATDIR, 'stationarity_ADF_KPSS.csv'), index=False);
        print(f'\nCould not write the xlsx ({e}), so I wrote a CSV.');
    if(len(summ)):
        print('\n'+'='*110+f"\nADF and KPSS tests on the {('log ' if USELOGPX else '')}price level, alpha = {ALPHA:.0%}\n"+'='*110);
        print(tabulate(summ, headers='keys', tablefmt='grid', showindex=False));
        print('\nADF H0 is a unit root (p < 0.05 means stationary). KPSS H0 is stationarity (p < 0.05 means non-stationary).');
        print('Price levels should come out non-stationary on both.');
    print(f"\nOutput is in '{STATDIR}/'.");

def logretspct(cl):
    return (100.0*np.log(cl/cl.shift(1))).dropna();

def archlm(res, lag):
    try:
        lm, lmp, f, fp=het_arch(np.asarray(res, float), nlags=lag);
        return lm, lmp, f, fp;
    except Exception as e:
        print(f'    ARCH-LM failed at lag {lag}: {type(e).__name__}: {e}');
        return np.nan, np.nan, np.nan, np.nan;

def vd(pval):
    if(not np.isfinite(pval)):
        return 'n/a';
    return 'ARCH effects present' if pval<ALPHA else 'No significant ARCH effects';

def runarch():
    os.makedirs(ARCHDIR, exist_ok=True);
    summ, bylag, wide=[], [], [];
    for prdnm, (st, end) in PRDS.items():
        for idxnm, tkr in IDXS.items():
            print(f'\n{idxnm} | {prdnm} (log returns)');
            try:
                cl=dlcl(tkr, st, end);
            except Exception as e:
                cl=None;
                print(f'    download failed: {type(e).__name__}: {e}');
            if(cl is None or len(cl)<MINOBS):
                print(f'    skipped: not enough data');
                summ.append(dict(Index=idxnm, Period=prdnm, N=0, ARCH_effects='n/a (no/short data)'));
                continue;
            ret=logretspct(cl);
            res=ret.values-float(np.mean(ret.values));
            n=len(res);
            lagpvs={};
            for lag in range(1, LAGMAX+1):
                resdf=n-2*lag-1;
                if(resdf<1):
                    bylag.append(dict(Index=idxnm, Period=prdnm, N=n, Lag=lag, LM_stat=np.nan, LM_pvalue=np.nan, F_stat=np.nan, F_pvalue=np.nan, Reliable='no (lag too large for sample)', ARCH_effects='n/a'));
                    continue;
                lm, lmp, f, fp=archlm(res, lag);
                lagpvs[lag]=lmp;
                bylag.append(dict(Index=idxnm, Period=prdnm, N=n, Lag=lag, LM_stat=round(lm, 4) if np.isfinite(lm) else np.nan, LM_pvalue=round(lmp, 6) if np.isfinite(lmp) else np.nan, F_stat=round(f, 4) if np.isfinite(f) else np.nan, F_pvalue=round(fp, 6) if np.isfinite(fp) else np.nan, Reliable='yes' if resdf>=30 else 'low (few residual df)', ARCH_effects=vd(lmp)));
            fin=[pval for pval in lagpvs.values() if np.isfinite(pval)];
            nsig=sum(1 for pval in fin if pval<ALPHA);
            minp=min(fin) if fin else np.nan;
            maxp=max(fin) if fin else np.nan;
            wide.append(dict(Index=idxnm, Period=prdnm, N=n, **{f'p_lag{lag}': round(lagpvs[lag], 6) if np.isfinite(lagpvs[lag]) else np.nan for lag in sorted(lagpvs)}, Lags_significant=nsig, All_lags_significant='Yes' if fin and nsig==len(fin) else 'No'));
            lm, lmp, f, fp=archlm(res, PRIMLAG);
            summ.append(dict(LM_pvalue=round(lmp, 6) if np.isfinite(lmp) else np.nan, Index=idxnm, Period=prdnm, ARCH_effects=vd(lmp), Lags_significant=nsig, Lags_tested=len(lagpvs), All_lags_significant='Yes' if fin and nsig==len(fin) else 'No', min_p_over_lags=round(minp, 6) if np.isfinite(minp) else np.nan, max_p_over_lags=round(maxp, 6) if np.isfinite(maxp) else np.nan, LM_stat=round(lm, 4) if np.isfinite(lm) else np.nan, F_pvalue=round(fp, 6) if np.isfinite(fp) else np.nan, Lag=PRIMLAG, N=n, Mean_return=round(float(np.mean(ret.values)), 4)));
            print(f'    lags 1-{LAGMAX}: {nsig} of {len(lagpvs)} significant, p at lag {PRIMLAG} = {lmp:.4g}, {vd(lmp)}');
    summdf=pd.DataFrame(summ);
    if(len(summdf) and 'LM_pvalue' in summdf.columns):
        lead=['LM_pvalue', 'Index', 'Period', 'ARCH_effects'];
        summdf=summdf[[c for c in lead if c in summdf.columns]+[c for c in summdf.columns if c not in lead]];
    det=pd.DataFrame(bylag);
    widedf=pd.DataFrame(wide);
    xlsxpth=os.path.join(ARCHDIR, ARCHXLSX);
    try:
        with pd.ExcelWriter(xlsxpth, engine='openpyxl') as xw:
            summdf.to_excel(xw, sheet_name='Summary', index=False);
            widedf.to_excel(xw, sheet_name='P_by_lag', index=False);
            det.to_excel(xw, sheet_name='By_Lag', index=False);
        print(f'\nWrote {xlsxpth} (sheets: Summary, P_by_lag, By_Lag)');
    except Exception as e:
        summdf.to_csv(os.path.join(ARCHDIR, 'arch_lm_summary.csv'), index=False);
        widedf.to_csv(os.path.join(ARCHDIR, 'arch_lm_p_by_lag.csv'), index=False);
        det.to_csv(os.path.join(ARCHDIR, 'arch_lm_by_lag.csv'), index=False);
        print(f'\nCould not write the xlsx ({e}), so I wrote CSVs.');
    if(len(summdf)):
        print('\n'+'='*100+f'\nARCH-LM test on log returns: p-value at lag {PRIMLAG}, all lags 1-{LAGMAX} in P_by_lag, alpha = {ALPHA:.0%}\n'+'='*100);
        print(tabulate(summdf, headers='keys', tablefmt='grid', showindex=False));
        print('\nH0: no ARCH effects. A p-value below alpha rejects H0, so ARCH effects are present');
        print('and the ARCH-family models are worth fitting.');
    print(f"\nOutput is in '{ARCHDIR}/'.");

def bldam(rets, fam, pord, q):
    com=dict(mean='Constant', dist=DIST, rescale=False);
    if(fam in ('ARCH', 'GARCH')):
        return arch_model(rets, vol='GARCH', p=pord, o=0, q=q, **com);
    if(fam=='EGARCH'):
        return arch_model(rets, vol='EGARCH', p=pord, o=1, q=q, **com);
    if(fam=='GJR-GARCH'):
        return arch_model(rets, vol='GARCH', p=pord, o=1, q=q, **com);
    raise ValueError(fam);

def selord(rets, fam):
    selrows, best=[], None;
    qrng=[0] if fam=='ARCH' else range(1, MAXQ+1);
    for pp in range(1, MAXP+1):
        for qq in qrng:
            try:
                res=bldam(rets, fam, pp, qq).fit(disp='off');
            except Exception as err:
                print(f'    {type(err).__name__}: {err}');
                continue;
            if(not np.all(np.isfinite(res.params.values))):
                continue;
            icval=res.aic if IC=='aic' else res.bic;
            selrows.append(dict(p=pp, q=qq, aic=res.aic, bic=res.bic, loglik=res.loglikelihood, chosen='No'));
            if(best is None or icval<best[0]):
                best=(icval, pp, qq, res);
    if(best is None):
        return None, None, selrows;
    v, bp, bq, bres=best;
    for row in selrows:
        if(row['p']==bp and row['q']==bq):
            row['chosen']='Yes';
    return (bp, bq), bres, selrows;

def p(ser, key):
    try:
        return float(ser[key]);
    except Exception:
        return np.nan;

def sumgrp(ser, pfx):
    vals=[float(v) for k, v in ser.items() if str(k).startswith(pfx+'[')];
    return float(np.sum(vals)) if vals else np.nan;

def pvsgrp(pvs, pfx):
    return [float(v) for k, v in pvs.items() if str(k).startswith(pfx+'[')];

def fmtcoef(par, pvs):
    return '; '.join(f'{k}={par[k]:.4g}(p={p(pvs, k):.3g})' for k in par.index);

def ljbp(x, lags):
    out=acorr_ljungbox(np.asarray(x, dtype=float), lags=lags);
    return {int(l): float(out.loc[l, 'lb_pvalue']) for l in lags};

def archlmscan(stdres, maxlag):
    x=np.asarray(stdres, dtype=float);
    pvs, fstsig={}, None;
    for q in range(1, maxlag+1):
        try:
            v, lmp, v, v=het_arch(x, nlags=q);
        except Exception as err:
            print(f'    {type(err).__name__}: {err}');
            lmp=np.nan;
        pvs[q]=lmp;
        if(fstsig is None and np.isfinite(lmp) and (lmp<SIG)):
            fstsig=q;
    return pvs, fstsig;

def ksvstt(stdres, nu):
    if(not np.isfinite(nu) or nu<=2):
        return np.nan, np.nan;
    z=np.asarray(stdres, dtype=float);
    raw=z*np.sqrt(nu/(nu-2.0));
    return stats.kstest(raw, 't', args=(nu,));

def parok(fam, pvs):
    fail=[];
    aps=pvsgrp(pvs, 'alpha');
    bps=pvsgrp(pvs, 'beta');
    if(not any(np.isfinite(pval) and pval<SIG for pval in aps)):
        fail.append('no ARCH (alpha) term significant');
    if(bps and (not any(np.isfinite(pval) and pval<SIG for pval in bps))):
        fail.append('no GARCH (beta) term significant');
    return len(fail)==0, '; '.join(fail);

def diagok(fam, d):
    fail=[];
    lbstd=d['lb_std_p'].get(PRIMLAG, np.nan);
    lbsq=d['lb_std2_p'].get(PRIMLAG, np.nan);
    arch=d['archlm_p'].get(PRIMLAG, np.nan);

    def bad(pval):
        return not (np.isfinite(pval) and pval>=SIG);
    if(fam=='ARCH'):
        if(bad(lbsq)):
            fail.append(f'remaining ARCH effects: LB(std^2) p={lbsq:.3f}');
        if(bad(arch)):
            fail.append(f'remaining ARCH effects: ARCH-LM p={arch:.3f}');
    elif(fam=='GARCH'):
        if(bad(lbstd)):
            fail.append(f'residual autocorrelation: LB(std) p={lbstd:.3f}');
        if(bad(lbsq)):
            fail.append(f'remaining ARCH effects: LB(std^2) p={lbsq:.3f}');
    else:
        if(bad(lbstd)):
            fail.append(f'residual autocorrelation: LB(std) p={lbstd:.3f}');
        if(bad(arch)):
            fail.append(f'remaining ARCH effects: ARCH-LM p={arch:.3f}');
    return len(fail)==0, '; '.join(fail);

def siggate(fam, pvs, d):
    pkok, pkwhy=parok(fam, pvs);
    dgok, dgwhy=diagok(fam, d);
    if(GATEMODE=='params'):
        return pkok, '' if pkok else pkwhy;
    if(GATEMODE=='diagnostics'):
        return dgok, '' if dgok else dgwhy;
    ok=pkok and dgok;
    why='; '.join(w for w in (pkwhy, dgwhy) if w);
    return ok, '' if ok else why;

def persandlr(fam, par):
    omeg=p(par, 'omega');
    a=sumgrp(par, 'alpha');
    b=sumgrp(par, 'beta');
    g=sumgrp(par, 'gamma');
    if(fam=='ARCH'):
        pers=a;
        lrvar=omeg/(1-a) if np.isfinite(a) and a<1 else np.nan;
        lrvol=np.sqrt(lrvar) if np.isfinite(lrvar) and lrvar>0 else np.nan;
    elif(fam=='GARCH'):
        pers=a+b;
        lrvar=omeg/(1-pers) if np.isfinite(pers) and pers<1 else np.nan;
        lrvol=np.sqrt(lrvar) if np.isfinite(lrvar) and lrvar>0 else np.nan;
    elif(fam=='GJR-GARCH'):
        pers=a+b+0.5*(g if np.isfinite(g) else 0.0);
        lrvar=omeg/(1-pers) if np.isfinite(pers) and pers<1 else np.nan;
        lrvol=np.sqrt(lrvar) if np.isfinite(lrvar) and lrvar>0 else np.nan;
    else:
        pers=b;
        lrvol=np.sqrt(np.exp(omeg/(1-b))) if np.isfinite(b) and b<1 else np.nan;
    return pers, lrvol, a, b, g;

def blnkrow(idxnm, prdnm, fam, n):
    return dict(Index=idxnm, Period=prdnm, Family=fam, Model=fam, p=np.nan, q=np.nan, N=n, omega=np.nan, alpha_sum=np.nan, beta_sum=np.nan, gamma_sum=np.nan, nu=np.nan, persistence=np.nan, mean_vol=np.nan, max_vol=np.nan, last_vol=np.nan, mean_vol_ann=np.nan, max_vol_ann=np.nan, longrun_vol=np.nan, longrun_vol_ann=np.nan, loglik=np.nan, aic=np.nan, bic=np.nan, LB_std_p=np.nan, LB_std2_p=np.nan, ARCH_LM_p=np.nan, ARCH_LM_first_sig_q=np.nan, KS_t_p=np.nan, coef_detail='', Significant='No', Plotted='No', gate_reason='');

def anl(idxnm, prdnm, rets, fam):
    row=blnkrow(idxnm, prdnm, fam, len(rets));
    bestord, res, selrows=selord(rets, fam);
    if(bestord is None):
        row['gate_reason']=f'no (p,q) in 1..{MAXP} x 1..{MAXQ} converged';
        return row, None, selrows;
    bp, bq=bestord;
    lbl=f'ARCH({bp})' if fam=='ARCH' else f'{fam}({bp},{bq})';
    row['Model'], row['p'], row['q']=lbl, bp, bq;
    par, pvs=res.params, res.pvalues;
    cv=res.conditional_volatility;
    sr=res.std_resid;
    nu=p(par, 'nu');
    pers, lrvol, asum, bsum, gsum=persandlr(fam, par);
    lbstd=ljbp(sr, LBLAGS);
    lbsq=ljbp(np.square(sr), LBLAGS);
    archp, fstsigq=archlmscan(sr, ARCHMAXLAG);
    ksstat, ksp=ksvstt(sr, nu);
    diags=dict(lb_std_p=lbstd, lb_std2_p=lbsq, archlm_p=archp);
    issig, why=siggate(fam, pvs, diags);
    row.update(dict(omega=p(par, 'omega'), alpha_sum=asum, beta_sum=bsum, gamma_sum=gsum, nu=nu, persistence=pers, mean_vol=float(np.mean(cv)), max_vol=float(np.max(cv)), last_vol=float(cv.iloc[-1]), mean_vol_ann=float(np.mean(cv)*np.sqrt(ANN)), max_vol_ann=float(np.max(cv)*np.sqrt(ANN)), longrun_vol=lrvol, longrun_vol_ann=lrvol*np.sqrt(ANN) if np.isfinite(lrvol) else np.nan, loglik=res.loglikelihood, aic=res.aic, bic=res.bic, LB_std_p=lbstd.get(PRIMLAG, np.nan), LB_std2_p=lbsq.get(PRIMLAG, np.nan), ARCH_LM_p=archp.get(PRIMLAG, np.nan), ARCH_LM_first_sig_q=fstsigq if fstsigq is not None else np.nan, KS_t_p=ksp, coef_detail=fmtcoef(par, pvs), Significant='Yes' if issig else 'No', gate_reason=why));
    return row, cv, selrows;

def plotind(idxnm, prdnm, mdllbl, fam, cv, sig, outd):
    sts='significant' if sig=='Yes' else 'NOT significant';
    fig, ax=plt.subplots(figsize=(10, 4.5));
    ax.plot(cv.index, cv.values, lw=1.4, color=CLRS.get(fam, '#333333'));
    ax.set_title(f'{mdllbl} conditional volatility: {idxnm}: {prdnm}\n[{sts} at alpha={SIG:.2g}]', fontsize=11);
    ax.set_ylabel('Conditional volatility (%/day)');
    ax.set_xlabel('Date');
    ax.grid(alpha=0.3);
    fig.tight_layout();
    fnam=f'{slug(idxnm)}__{slug(prdnm)}__{slug(mdllbl)}.png';
    fig.savefig(os.path.join(outd, fnam), dpi=130);
    plt.close(fig);

def plotcomb(idxnm, prdnm, mdllst, outd):
    if(not mdllst):
        return;
    fig, ax=plt.subplots(figsize=(11, 5));
    for mdllbl, fam, cv in mdllst:
        ax.plot(cv.index, cv.values, lw=1.4, label=mdllbl, color=CLRS.get(fam));
    ax.set_title(f'All models: {idxnm}: {prdnm}');
    ax.set_ylabel('Conditional volatility (%/day)');
    ax.set_xlabel('Date');
    ax.grid(alpha=0.3);
    ax.legend();
    fig.tight_layout();
    fnam=f'{slug(idxnm)}__{slug(prdnm)}__COMBINED.png';
    fig.savefig(os.path.join(outd, fnam), dpi=130);
    plt.close(fig);

def slug(s):
    return ''.join(c if c.isalnum() else '_' for c in s).strip('_');

def r(x, n=4):
    return round(x, n) if isinstance(x, (int, float, np.floating)) and np.isfinite(x) else x;

def bldandexptbls(rows, ordrows, tblsdir):
    df=pd.DataFrame(rows);
    df.to_csv(os.path.join(tblsdir, 'master_values_of_interest.csv'), index=False);
    try:
        df.to_excel(os.path.join(tblsdir, 'master_values_of_interest.xlsx'), index=False);
    except Exception as e:
        print(f'Could not write the xlsx ({e}); the CSV is there.');
    coef=df[['Index', 'Period', 'Model', 'p', 'q', 'omega', 'alpha_sum', 'beta_sum', 'gamma_sum', 'nu', 'persistence', 'Significant']].copy();
    for c in ['omega', 'alpha_sum', 'beta_sum', 'gamma_sum', 'nu', 'persistence']:
        coef[c]=coef[c].map(lambda v: r(v, 4));
    vol=df[['Index', 'Period', 'Model', 'mean_vol', 'max_vol', 'last_vol', 'mean_vol_ann', 'max_vol_ann', 'longrun_vol', 'longrun_vol_ann', 'Significant']].copy();
    for c in ['mean_vol', 'max_vol', 'last_vol', 'mean_vol_ann', 'max_vol_ann', 'longrun_vol', 'longrun_vol_ann']:
        vol[c]=vol[c].map(lambda v: r(v, 3));
    diag=df[['Index', 'Period', 'Model', 'LB_std_p', 'LB_std2_p', 'ARCH_LM_p', 'ARCH_LM_first_sig_q', 'KS_t_p', 'aic', 'bic', 'Significant']].copy();
    for c in ['LB_std_p', 'LB_std2_p', 'ARCH_LM_p', 'KS_t_p']:
        diag[c]=diag[c].map(lambda v: r(v, 4));
    for c in ['aic', 'bic']:
        diag[c]=diag[c].map(lambda v: r(v, 1));
    coef.to_csv(os.path.join(tblsdir, 'table1_coefficients.csv'), index=False);
    vol.to_csv(os.path.join(tblsdir, 'table2_volatility.csv'), index=False);
    diag.to_csv(os.path.join(tblsdir, 'table3_diagnostics.csv'), index=False);
    if(ordrows):
        sel=pd.DataFrame(ordrows)[['Index', 'Period', 'Family', 'p', 'q', 'aic', 'bic', 'loglik', 'chosen']].copy();
        for c in ['aic', 'bic', 'loglik']:
            sel[c]=sel[c].map(lambda v: r(v, 1));
        sel.to_csv(os.path.join(tblsdir, 'order_selection.csv'), index=False);

    def show(ttl, frm):
        print('\n'+'='*100+f'\n{ttl}\n'+'='*100);
        print(tabulate(frm, headers='keys', tablefmt='grid', showindex=False));
    show(f'TABLE 1: COEFFICIENTS & CHOSEN ORDER  (p,q by min {IC.upper()}; sums over lags)', coef);
    show('TABLE 2: VOLATILITY COMPARISON  (% per day unless _ann = annualized %)', vol);
    show("TABLE 3: RESIDUAL DIAGNOSTICS  (p-values; KS_t = fit to Student's t; AIC/BIC)", diag);
    return df;

def runmdl():
    pltsind=os.path.join(MDLDIR, 'plots', 'individual');
    pltscomb=os.path.join(MDLDIR, 'plots', 'combined');
    tblsdir=os.path.join(MDLDIR, 'tables');
    for d in (pltsind, pltscomb, tblsdir):
        os.makedirs(d, exist_ok=True);
    allrows, ordrows, skip=[], [], [];
    for prdnm, (st, end) in PRDS.items():
        for idxnm, tkr in IDXS.items():
            tag='  [BASELINE]' if idxnm==BASE else '';
            print(f"\n{'-'*90}\n{idxnm}{tag} | {prdnm} ({st} to {end})\n{'-'*90}");
            try:
                cl=dlcl(tkr, st, end);
            except Exception as e:
                cl=None;
                print(f'  download failed: {type(e).__name__}: {e}');
            if(cl is None or len(cl)<2):
                msg='no usable price data from Yahoo for this ticker/window';
                print(f'  skipped, no models: {msg}');
                for fam in FAMS:
                    row=blnkrow(idxnm, prdnm, fam, 0);
                    row['gate_reason']=msg;
                    allrows.append(row);
                    skip.append((idxnm, prdnm, fam, msg));
                continue;
            ret=logretspct(cl);
            if(len(ret)<MDLMINOBS):
                msg=f'insufficient data ({len(ret)} returns < MIN_OBS={MDLMINOBS})';
                print(f'  skipped, no models: {msg}');
                for fam in FAMS:
                    row=blnkrow(idxnm, prdnm, fam, len(ret));
                    row['gate_reason']=msg;
                    allrows.append(row);
                    skip.append((idxnm, prdnm, fam, msg));
                continue;
            print(f'  {len(ret)} returns, searching (p,q) up to ({MAXP},{MAXQ}) by {IC.upper()}');
            plot=[];
            for fam in FAMS:
                row, cv, selrows=anl(idxnm, prdnm, ret, fam);
                allrows.append(row);
                for sr in selrows:
                    sr.update(dict(Index=idxnm, Period=prdnm, Family=fam));
                    ordrows.append(sr);
                if(cv is not None):
                    plotind(idxnm, prdnm, row['Model'], fam, cv, row['Significant'], pltsind);
                    row['Plotted']='Yes';
                    plot.append((row['Model'], fam, cv));
                    flg='significant' if row['Significant']=='Yes' else 'NOT significant';
                    print(f"  fitted  {row['Model']:18s} ({flg} at alpha={SIG:.2g})");
                else:
                    rsn=row.get('gate_reason', 'did not fit');
                    print(f'  no fit  {fam:18s} {rsn}');
                    skip.append((idxnm, prdnm, fam, rsn));
            plotcomb(idxnm, prdnm, plot, pltscomb);
            time.sleep(0.4);
    bldandexptbls(allrows, ordrows, tblsdir);
    sk=pd.DataFrame(skip, columns=['Index', 'Period', 'Model', 'Reason']);
    sk.to_csv(os.path.join(tblsdir, 'skipped_models_log.csv'), index=False);
    if(len(sk)):
        print('\n'+'='*100+'\nModels that could not be fitted (no data or no converging order)\n'+'='*100);
        print(tabulate(sk, headers='keys', tablefmt='grid', showindex=False));
    print(f"\nOutput is in '{MDLDIR}/':");
    print(f'  plots/individual/  one PNG per fitted model');
    print(f'  plots/combined/    one PNG per index and period, models overlaid');
    print(f'  tables/            master workbook, tables 1-3, order_selection.csv, skipped log');
    print(f'  console_output.txt this text');

def portrets(st, end):
    cols={};
    for nm in PKG:
        cl=dlcl(IDXS[nm], st, end);
        if(cl is None or len(cl)<2):
            print(f'    portfolio: no data for {nm}');
            return None, 0;
        cols[nm]=logretspct(cl);
    alg=pd.DataFrame(cols).dropna();
    if(alg.empty):
        return None, 0;
    portret=alg.mean(axis=1);
    portret.name='portfolio';
    return portret, len(alg);

def ljb(x, lags):
    out=acorr_ljungbox(np.asarray(x, float), lags=lags);
    return {int(l): (float(out.loc[l, 'lb_stat']), float(out.loc[l, 'lb_pvalue'])) for l in lags};

def finarchlm(x, lag):
    try:
        lm, lmp, f, fp=het_arch(np.asarray(x, float), nlags=lag);
        return lm, lmp, f, fp;
    except Exception as err:
        print(f'    {type(err).__name__}: {err}');
        return np.nan, np.nan, np.nan, np.nan;

def kstt(stdres, nu):
    if(not np.isfinite(nu) or nu<=2):
        return np.nan, np.nan;
    z=np.asarray(stdres, float)*np.sqrt(nu/(nu-2.0));
    ksres=stats.kstest(z, 't', args=(nu,));
    return float(ksres.statistic), float(ksres.pvalue);

def finpass(pval, a):
    return bool(np.isfinite(pval) and pval>=a);

def evlcand(rets, meannm, lags, dist, pord, q):
    try:
        kw=dict(mean=meannm, vol='GARCH', p=pord, o=0, q=q, dist=dist, rescale=False);
        if(meannm=='AR'):
            kw['lags']=lags;
        res=arch_model(rets, **kw).fit(disp='off');
    except Exception as e:
        return dict(ok=False, why=f'fit failed: {type(e).__name__}');
    if(not np.all(np.isfinite(res.params.values))):
        return dict(ok=False, why='non-finite coefficients');
    par, pvs=res.params, res.pvalues;
    sr=pd.Series(res.std_resid).dropna();
    nu=p(par, 'nu');
    if(len(sr)<30):
        return dict(ok=False, why='too few usable residuals');
    lb1=ljb(sr, LBLAGS);
    lb2=ljb(np.square(sr), LBLAGS);
    lm, lmp, f, fp=finarchlm(sr, PRIMLAG);
    kss, ksp=kstt(sr, nu) if dist=='t' else (np.nan, np.nan);
    aps, bps=pvsgrp(pvs, 'alpha'), pvsgrp(pvs, 'beta');
    coefsig=any(np.isfinite(x) and x<ALPHA for x in aps) and (not bps or any(np.isfinite(x) and x<ALPHA for x in bps));
    return dict(ok=True, res=res, p=pord, q=q, mean_name=meannm, lags=lags, dist=dist, spec=f"GARCH({pord},{q}) | {('Constant' if meannm=='Constant' else f'AR({lags})')} mean | {dist}", Q_p=lb1[PRIMLAG][1], Q_stat=lb1[PRIMLAG][0], Q2_p=lb2[PRIMLAG][1], Q2_stat=lb2[PRIMLAG][0], LM_p=lmp, LM_stat=lm, KS_p=ksp, KS_stat=kss, coef_sig=coefsig, aic=res.aic, bic=res.bic, logL=res.loglikelihood, k=int(res.num_params), lb1=lb1, lb2=lb2, lm_f=f, lm_f_p=fp, nu=nu);

def isadm(c, alpha):
    fail=[];
    if(REQLBMEAN and (not finpass(c['Q_p'], alpha))):
        fail.append(f"Q p={c['Q_p']:.4f}");
    if(REQLBSQ and (not finpass(c['Q2_p'], alpha))):
        fail.append(f"Q2 p={c['Q2_p']:.4f}");
    if(REQARCHLM and (not finpass(c['LM_p'], alpha))):
        fail.append(f"ARCH-LM p={c['LM_p']:.4f}");
    if(REQKS and (not finpass(c['KS_p'], alpha))):
        fail.append(f"KS p={c['KS_p']:.4f}");
    if(REQCOEFSIG and not c['coef_sig']):
        fail.append('core coefficients not significant');
    return len(fail)==0, '; '.join(fail) if fail else '';

def finselord(rets, prd, sernm):
    cand, rows=[], [];
    for meannm, lags in MEANSPECS:
        for dist in FINDIST:
            for pord in range(1, FINMAXP+1):
                for q in range(1, FINMAXQ+1):
                    c=evlcand(rets, meannm, lags, dist, pord, q);
                    if(not c.get('ok')):
                        continue;
                    cand.append(c);
    if(not cand):
        return None, None, rows, 'no order converged', np.nan;
    alphaused=ALPHA;
    adm=[];
    for c in cand:
        ok, why=isadm(c, ALPHA);
        c['_ok'], c['_why']=ok, why;
        if(ok):
            adm.append(c);
    if(not adm):
        alphaused=ALPHARLX;
        for c in cand:
            ok, why=isadm(c, ALPHARLX);
            c['_ok'], c['_why']=ok, why;
            if(ok):
                adm.append(c);
    pool=adm if adm else cand;
    bestaic=min(pool, key=lambda c: c['aic']);
    bestbic=min(pool, key=lambda c: c['bic']);
    chos=bestaic if IC=='aic' else bestbic;
    if(adm):
        sts='admissible at alpha=%.2g'%alphaused if alphaused==ALPHA else 'admissible only after relaxing to alpha=%.2g'%alphaused;
    else:
        sts='NO ADMISSIBLE MODEL (all orders fail diagnostics)';
    for c in cand:
        rows.append(dict(Period=prd, Series=sernm, Mean='Constant' if c['mean_name']=='Constant' else f"AR({c['lags']})", Dist=c['dist'], p=c['p'], q=c['q'], Spec=c['spec'], Q_p=round(c['Q_p'], 4), Q_pass='Pass' if finpass(c['Q_p'], alphaused) else 'Fail', Q2_p=round(c['Q2_p'], 4), Q2_pass='Pass' if finpass(c['Q2_p'], alphaused) else 'Fail', ARCH_LM_p=round(c['LM_p'], 4), ARCH_LM_pass='Pass' if finpass(c['LM_p'], alphaused) else 'Fail', KS_p=round(c['KS_p'], 4) if np.isfinite(c['KS_p']) else np.nan, Coef_significant='Yes' if c['coef_sig'] else 'No', Admissible='Yes' if c['_ok'] else 'No', Reason=c['_why'], AIC=round(c['aic'], 2), BIC=round(c['bic'], 2), logL=round(c['logL'], 2), num_params=c['k'], Best_AIC_admissible='Yes' if adm and c is bestaic else 'No', Best_BIC_admissible='Yes' if adm and c is bestbic else 'No', Selected='Yes' if c is chos else 'No'));
    return (chos['p'], chos['q']), chos, rows, sts, alphaused;

def desc(prd, sernm, cand, rets, sts, alphaused):
    res=cand['res'];
    lbl=f"GARCH({cand['p']},{cand['q']})";
    meanlbl='Constant' if cand['mean_name']=='Constant' else f"AR({cand['lags']})";
    speclbl=f"{lbl} | {meanlbl} mean | {cand['dist']}";
    par, pvs, se, tv=res.params, res.pvalues, res.std_err, res.tvalues;
    cv, sr=res.conditional_volatility, res.std_resid;
    nu=cand['nu'];
    asum, bsum=sumgrp(par, 'alpha'), sumgrp(par, 'beta');
    pers=asum+bsum;
    omeg=p(par, 'omega');
    lrvar=omeg/(1-pers) if np.isfinite(pers) and pers<1 else np.nan;
    lrvol=np.sqrt(lrvar) if np.isfinite(lrvar) and lrvar>0 else np.nan;
    parrows=[];
    for nm in par.index:
        pval=p(pvs, nm);
        parrows.append(dict(Period=prd, Series=sernm, Model=lbl, Mean=meanlbl, Dist=cand['dist'], Parameter=nm, Estimate=round(float(par[nm]), 6), Std_Error=round(float(se[nm]), 6) if nm in se.index else np.nan, t_stat=round(float(tv[nm]), 4) if nm in tv.index else np.nan, p_value=round(pval, 6) if np.isfinite(pval) else np.nan, Significant='Yes' if np.isfinite(pval) and pval<ALPHA else 'No'));
    parrows.append(dict(Period=prd, Series=sernm, Model=lbl, Mean=meanlbl, Dist=cand['dist'], Parameter='-- model summary --', Estimate=np.nan, Std_Error=np.nan, t_stat=np.nan, p_value=np.nan, Significant='', alpha_sum=round(asum, 6), beta_sum=round(bsum, 6), persistence=round(pers, 6), longrun_vol=round(lrvol, 4) if np.isfinite(lrvol) else np.nan, nu=round(nu, 4), AIC=round(res.aic, 2), BIC=round(res.bic, 2), logL=round(res.loglikelihood, 2), N=len(rets), Selection_status=sts));
    lb1, lb2=cand['lb1'], cand['lb2'];
    lmstat, lmp, _, _=finarchlm(sr, 20);
    diag=dict(Period=prd, Series=sernm, Model=lbl, Mean=meanlbl, Dist=cand['dist'], Spec=speclbl, N=len(rets), Selection_status=sts, Alpha_used=alphaused, Q10_stat=round(lb1[10][0], 4), Q10_p=round(lb1[10][1], 4), Q10_result='Pass' if finpass(lb1[10][1], alphaused) else 'Fail', Q20_stat=round(lb1[20][0], 4), Q20_p=round(lb1[20][1], 4), Q2_10_stat=round(lb2[10][0], 4), Q2_10_p=round(lb2[10][1], 4), Q2_10_result='Pass' if finpass(lb2[10][1], alphaused) else 'Fail', Q2_20_stat=round(lb2[20][0], 4), Q2_20_p=round(lb2[20][1], 4), ARCH_LM10_stat=round(cand['LM_stat'], 4) if np.isfinite(cand['LM_stat']) else np.nan, ARCH_LM10_p=round(cand['LM_p'], 4) if np.isfinite(cand['LM_p']) else np.nan, ARCH_LM10_F=round(cand['lm_f'], 4) if np.isfinite(cand['lm_f']) else np.nan, ARCH_LM10_F_p=round(cand['lm_f_p'], 4) if np.isfinite(cand['lm_f_p']) else np.nan, ARCH_LM10_result='Pass' if finpass(cand['LM_p'], alphaused) else 'Fail', ARCH_LM20_stat=round(lmstat, 4) if np.isfinite(lmstat) else np.nan, ARCH_LM20_p=round(lmp, 4) if np.isfinite(lmp) else np.nan, KS_stat=round(cand['KS_stat'], 4) if np.isfinite(cand['KS_stat']) else np.nan, KS_p=round(cand['KS_p'], 4) if np.isfinite(cand['KS_p']) else np.nan, KS_result='Pass' if finpass(cand['KS_p'], alphaused) else 'Fail', All_required_pass='Yes' if isadm(cand, alphaused)[0] else 'No');
    vols=dict(mean=float(np.mean(cv)), max=float(np.max(cv)), last=float(cv.iloc[-1]), longrun=lrvol);
    admok='NO ADMISSIBLE' not in sts;
    return dict(label=lbl, spec=speclbl, mean=meanlbl, dist=cand['dist'], cv=cv, vols=vols, par_rows=parrows, diag=diag, admissible=admok, status=sts);

def nwmeantst(d, lags=None):
    d=np.asarray(d, float);
    d=d[np.isfinite(d)];
    n=len(d);
    if(n<20):
        return np.nan, np.nan, np.nan, np.nan, 0;
    m=d.mean();
    if(lags is None):
        lags=int(np.floor(4*(n/100)**(2/9)));
    e=d-m;
    s=np.sum(e*e)/n;
    for L in range(1, lags+1):
        s+=2*(1-L/(lags+1))*(np.sum(e[L:]*e[:-L])/n);
    se=np.sqrt(max(s, 1e-16)/n);
    t=m/se;
    return m, se, t, 2*(1-stats.norm.cdf(abs(t))), lags;

def blkbootci(d, reps=None, blk=None, alpha=None, seed=None):
    d=np.asarray(d, float);
    d=d[np.isfinite(d)];
    n=len(d);
    if(n<20):
        return np.nan, np.nan, 0;
    reps=reps or BOOTREPS;
    alpha=ALPHA if alpha is None else alpha;
    blk=blk or max(int(round(n**(1/3))), 2);
    rng=np.random.default_rng(BOOTSEED if seed is None else seed);
    nb=int(np.ceil(n/blk));
    mns=np.empty(reps);
    for b in range(reps):
        star=rng.integers(0, n-blk+1, nb);
        mns[b]=np.concatenate([d[s:s+blk] for s in star])[:n].mean();
    lo, hi=np.percentile(mns, [100*alpha/2, 100*(1-alpha/2)]);
    return lo, hi, blk;

def tostequiv(d, mgnlog, alpha=None):
    alpha=ALPHA if alpha is None else alpha;
    m, se, v, v, v=nwmeantst(d);
    if(not np.isfinite(se) or se<=0):
        return np.nan, False;
    plo=1-stats.norm.cdf((m+mgnlog)/se);
    phi=1-stats.norm.cdf((mgnlog-m)/se);
    ptost=max(plo, phi);
    return ptost, bool(ptost<alpha);

def cmpvol(portcv, basecv, prd):
    alg=pd.DataFrame({'p': portcv, 'b': basecv}).dropna();
    if(len(alg)<20):
        return dict(Period=prd, N_common=len(alg), Conclusion='insufficient overlapping observations');
    d=np.log(alg['p'].values)-np.log(alg['b'].values);
    m, se, t, pdiff, lags=nwmeantst(d);
    lo, hi, blk=blkbootci(d);
    mgnlog=np.log(1+EQUIMGN);
    ptost, equiv=tostequiv(d, mgnlog);
    rat=float(np.exp(m)) if np.isfinite(m) else np.nan;
    cilo=float(np.exp(lo)) if np.isfinite(lo) else np.nan;
    cihi=float(np.exp(hi)) if np.isfinite(hi) else np.nan;
    sigdiff=bool(np.isfinite(pdiff) and pdiff<ALPHA);
    if(not sigdiff and equiv):
        verdict=f'No statistically significant difference, and equivalence confirmed within +/-{EQUIMGN:.0%}';
    elif(not sigdiff):
        verdict='No statistically significant difference detected (equivalence not established: CI too wide)';
    elif(equiv):
        verdict=f'Statistically significant but economically negligible (difference smaller than +/-{EQUIMGN:.0%})';
    else:
        verdict='Statistically significant difference: portfolio is '+('MORE' if rat>1 else 'LESS')+' volatile';
    return dict(Period=prd, N_common=len(alg), Geometric_ratio=round(rat, 4), Mean_log_diff=round(m, 6), HAC_SE=round(se, 6), HAC_lags=lags, t_statistic=round(t, 4), p_value=round(pdiff, 6), Significant_difference='Yes' if sigdiff else 'No', Boot_CI_low=round(cilo, 4), Boot_CI_high=round(cihi, 4), CI_contains_1='Yes' if np.isfinite(cilo) and cilo<=1<=cihi else 'No', Block_length=blk, TOST_margin=f'+/-{EQUIMGN:.0%}', TOST_p=round(ptost, 6), Equivalent='Yes' if equiv else 'No', Conclusion=verdict);

def figallprds(sto, outd):
    prds=[prd for prd in PRDS if prd in sto];
    if(not prds):
        return None;
    ws=[max((sto[prd]['port']['cv'].index[-1]-sto[prd]['port']['cv'].index[0]).days, 1) for prd in prds];
    fig, axes=plt.subplots(1, len(prds), figsize=(16, 5.4), sharey=True, gridspec_kw={'width_ratios': ws, 'wspace': 0.06});
    if(len(prds)==1):
        axes=[axes];
    ymax=max(max(float(sto[prd][k]['cv'].max()) for k in ('port', 'base')) for prd in prds);
    for ax, per in zip(axes, prds):
        pc, bc=sto[per]['port'], sto[per]['base'];
        ax.plot(pc['cv'].index, pc['cv'].values, lw=1.3, color=CPORT, label=f"{PORTNM} — {pc['label']}");
        ax.plot(bc['cv'].index, bc['cv'].values, lw=1.3, color=CBASE, label=f"Dow Jones Global Index — {bc['label']}");
        ax.set_title(per, fontsize=10.5);
        ax.grid(alpha=0.3);
        ax.set_ylim(0, ymax*1.05);
        ax.tick_params(axis='x', labelsize=8, rotation=45);
        for lbl in ax.get_xticklabels():
            lbl.set_ha('right');
        ax.spines['top'].set_visible(False);
        ax.spines['right'].set_visible(False);
    axes[0].set_ylabel('Conditional Volatility (% per day)');
    hnd, lbls=axes[0].get_legend_handles_labels();
    fig.legend(hnd, lbls, loc='upper center', ncol=2, fontsize=9, frameon=False, bbox_to_anchor=(0.5, 1.0));
    fig.suptitle(f'{FIGLBL}: Conditional Volatility Estimated by AR-GARCH(p,q) Models\n{PORTLONG} vs. Dow Jones Global Index', fontsize=12.5, y=1.15);
    fig.supxlabel('Date  (axis broken between non-contiguous crisis windows)', fontsize=9.5, y=-0.06);
    pth=os.path.join(outd, 'GARCH_conditional_volatility_all_periods.png');
    fig.savefig(pth, dpi=140, bbox_inches='tight');
    plt.close(fig);
    return pth;

def figoneprd(prd, port, base, outd):
    fig, ax=plt.subplots(figsize=(10.5, 5));
    ax.plot(port['cv'].index, port['cv'].values, lw=1.5, color=CPORT, label=f"{PORTLONG} — {port['label']}");
    ax.plot(base['cv'].index, base['cv'].values, lw=1.5, color=CBASE, label=f"Dow Jones Global Index — {base['label']}");
    ax.set_title(f'Conditional Volatility Estimated by GARCH(p,q) Model\nEqual-Weighted Asian Portfolio vs. Dow Jones Global Index — {prd}', fontsize=12);
    ax.set_ylabel('Conditional Volatility (% per day)');
    ax.set_xlabel('Date');
    ax.grid(alpha=0.3);
    ax.legend(fontsize=8.5);
    fig.tight_layout();
    pth=os.path.join(outd, f'GARCH_conditional_volatility__{slug(prd)}.png');
    fig.savefig(pth, dpi=140);
    plt.close(fig);
    return pth;

def finvd(rat):
    if(not np.isfinite(rat)):
        return 'n/a';
    if(rat>1+SIMBAND):
        return 'MORE volatile';
    if(rat<1-SIMBAND):
        return 'LESS volatile';
    return 'SIMILAR';

def runfin():
    figdir=os.path.join(FINDIR, 'figures');
    os.makedirs(figdir, exist_ok=True);
    sto, selall, parall, diagall, ratrows, exc={}, [], [], [], [], [];
    infrows=[];
    for prd, (st, end) in PRDS.items():
        print(f"\n{'-'*84}\n{prd}\n{'-'*84}");
        pkg, npkg=portrets(st, end);
        if(pkg is None or len(pkg)<MDLMINOBS):
            print('  skipped: portfolio return missing or too short');
            exc.append(dict(Period=prd, Reason='portfolio data unavailable'));
            continue;
        basecl=dlcl(IDXS[BASE], st, end);
        baseret=logretspct(basecl) if basecl is not None else None;
        if(baseret is None or len(baseret)<MDLMINOBS):
            print('  skipped: Dow Jones data missing or too short');
            exc.append(dict(Period=prd, Reason='baseline data unavailable'));
            continue;
        print(f'  portfolio obs: {npkg}, Dow Jones obs: {len(baseret)}');
        out={};
        for key, nm, ser in (('port', PORTNM, pkg), ('base', 'Dow Jones Global Index', baseret)):
            bestord, cand, rows, sts, aused=finselord(ser, prd, nm);
            selall.extend(rows);
            if(bestord is None):
                print(f'    {nm}: {sts}');
                out[key]=None;
                continue;
            nadm=sum(1 for rw in rows if rw.get('Admissible')=='Yes');
            print(f"    {nm}: {nadm} of {len(rows)} orders pass, picked {cand['spec']} ({sts})");
            out[key]=desc(prd, nm, cand, ser, sts, aused);
        if(out.get('port') is None or out.get('base') is None):
            exc.append(dict(Period=prd, Reason='no order converged'));
            continue;
        parall.extend(out['port']['par_rows']+out['base']['par_rows']);
        diagall.extend([out['port']['diag'], out['base']['diag']]);
        bothok=out['port']['admissible'] and out['base']['admissible'];
        if(not bothok and not KEEPINADM):
            bad=[n for n, k in (('portfolio', 'port'), ('Dow Jones Global', 'base')) if not out[k]['admissible']];
            msg=f"no admissible GARCH order for {', '.join(bad)}";
            print(f'  excluded from the ratio: {msg}');
            exc.append(dict(Period=prd, Reason=msg));
            continue;
        sto[prd]=dict(port=out['port'], base=out['base']);
        figoneprd(prd, out['port'], out['base'], figdir);
        pm, bm=out['port']['vols']['mean'], out['base']['vols']['mean'];
        rat=pm/bm if bm else np.nan;
        ratrows.append(dict(Period=prd, N_portfolio=npkg, Portfolio_model=out['port']['label'], DJGI_model=out['base']['label'], Portfolio_spec=out['port']['spec'], DJGI_spec=out['base']['spec'], Portfolio_mean_vol=round(pm, 4), DJGI_mean_vol=round(bm, 4), Ratio=round(rat, 4) if np.isfinite(rat) else np.nan, Verdict=finvd(rat), Portfolio_peak_vol=round(out['port']['vols']['max'], 4), DJGI_peak_vol=round(out['base']['vols']['max'], 4), Portfolio_longrun_vol=round(out['port']['vols']['longrun'], 4) if np.isfinite(out['port']['vols']['longrun']) else np.nan, DJGI_longrun_vol=round(out['base']['vols']['longrun'], 4) if np.isfinite(out['base']['vols']['longrun']) else np.nan, Portfolio_status=out['port']['status'], DJGI_status=out['base']['status']));
        inf=cmpvol(out['port']['cv'], out['base']['cv'], prd);
        infrows.append(inf);
        print(f'  ratio {rat:.4f}, {finvd(rat)}');
        if('p_value' in inf):
            print(f"  geometric ratio {inf['Geometric_ratio']:.4f}, HAC p={inf['p_value']:.4g}, 95% CI [{inf['Boot_CI_low']:.3f}, {inf['Boot_CI_high']:.3f}], TOST p={inf['TOST_p']:.4g}: {inf['Conclusion']}");
        time.sleep(0.3);
    figpth=figallprds(sto, figdir);
    if(figpth):
        print(f'\nFigure: {figpth}');
    seldf=pd.DataFrame(selall);
    pardf=pd.DataFrame(parall);
    diagdf=pd.DataFrame(diagall);
    ratdf=pd.DataFrame(ratrows);
    excdf=pd.DataFrame(exc);
    infdf=pd.DataFrame(infrows);
    poolrow=None;
    if(sto):
        pool=[];
        for per, sd in sto.items():
            al=pd.DataFrame({'p': sd['port']['cv'], 'b': sd['base']['cv']}).dropna();
            if(len(al)>=20):
                pool.append(np.log(al['p'].values)-np.log(al['b'].values));
        if(pool):
            dall=np.concatenate(pool);
            m, se, t, pdiff, lags=nwmeantst(dall);
            lo, hi, blk=blkbootci(dall);
            pt, eq=tostequiv(dall, np.log(1+EQUIMGN));
            sig=bool(np.isfinite(pdiff) and pdiff<ALPHA);
            poolrow=dict(Period='POOLED (all admissible periods)', N_common=len(dall), Geometric_ratio=round(float(np.exp(m)), 4), Mean_log_diff=round(m, 6), HAC_SE=round(se, 6), HAC_lags=lags, t_statistic=round(t, 4), p_value=round(pdiff, 6), Significant_difference='Yes' if sig else 'No', Boot_CI_low=round(float(np.exp(lo)), 4), Boot_CI_high=round(float(np.exp(hi)), 4), CI_contains_1='Yes' if np.exp(lo)<=1<=np.exp(hi) else 'No', Block_length=blk, TOST_margin=f'+/-{EQUIMGN:.0%}', TOST_p=round(pt, 6), Equivalent='Yes' if eq else 'No', Conclusion=('No statistically significant difference' if not sig else 'Statistically significant difference')+('; equivalence confirmed' if eq else '; equivalence not established'));
            infdf=pd.concat([infdf, pd.DataFrame([poolrow])], ignore_index=True);
    finarat, finavd=np.nan, 'n/a';
    if(len(ratdf)):
        finarat=float(ratdf['Ratio'].mean());
        finavd=finvd(finarat);
        summ={c: '' for c in ratdf.columns};
        summ['Period']=f'AVERAGE ({len(ratdf)} admissible periods)';
        for c in ['Portfolio_mean_vol', 'DJGI_mean_vol', 'Portfolio_peak_vol', 'DJGI_peak_vol', 'Portfolio_longrun_vol', 'DJGI_longrun_vol']:
            summ[c]=round(float(pd.to_numeric(ratdf[c], errors='coerce').mean()), 4);
        summ['Ratio']=round(finarat, 4);
        summ['Verdict']=finavd;
        ratdf=pd.concat([ratdf, pd.DataFrame([summ])], ignore_index=True);
    os.makedirs(FINDIR, exist_ok=True);
    for nm, frm in [('2_order_selection', seldf), ('3_diagnostics_after_fit', diagdf), ('4_parameters', pardf), ('5_final_ratio', ratdf), ('6_excluded_periods', excdf), ('7_significance_tests', infdf)]:
        frm.to_csv(os.path.join(FINDIR, f'{nm}.csv'), index=False);
        try:
            frm.to_excel(os.path.join(FINDIR, f'{nm}.xlsx'), index=False);
        except Exception as e:
            print(f'Could not write {nm}.xlsx ({e})');
    try:
        with pd.ExcelWriter(os.path.join(FINDIR, 'GARCH_final_results.xlsx'), engine='openpyxl') as xw:
            seldf.to_excel(xw, sheet_name='Order_Selection', index=False);
            diagdf.to_excel(xw, sheet_name='Diagnostics', index=False);
            pardf.to_excel(xw, sheet_name='Parameters', index=False);
            ratdf.to_excel(xw, sheet_name='Final_Ratio', index=False);
            excdf.to_excel(xw, sheet_name='Excluded', index=False);
            infdf.to_excel(xw, sheet_name='Significance_Tests', index=False);
        print('Wrote GARCH_final_results.xlsx');
    except Exception as e:
        print(f'Could not write the combined workbook ({e})');

    def show(ttl, frm, cols=None):
        if(not len(frm)):
            return;
        f=frm[[c for c in cols if c in frm.columns]] if cols else frm;
        print('\n'+'='*120+f'\n{ttl}\n'+'='*120);
        print(tabulate(f, headers='keys', tablefmt='grid', showindex=False));
    show(f'(2) ORDER SELECTION: every (p,q) screened on diagnostics, then ranked by {IC.upper()} among the ADMISSIBLE set only', seldf, ['Period', 'Series', 'Mean', 'Dist', 'p', 'q', 'Q_p', 'Q2_p', 'ARCH_LM_p', 'Admissible', 'AIC', 'BIC', 'Selected']);
    show('(3) POST-FIT DIAGNOSTICS: statistics and p-values, selected models', diagdf, ['Period', 'Series', 'Spec', 'Q10_stat', 'Q10_p', 'Q2_10_stat', 'Q2_10_p', 'ARCH_LM10_stat', 'ARCH_LM10_p', 'KS_stat', 'KS_p', 'All_required_pass']);
    show('(4) PARAMETERS', pardf, ['Period', 'Series', 'Model', 'Mean', 'Dist', 'Parameter', 'Estimate', 'Std_Error', 't_stat', 'p_value', 'Significant']);
    show('(5) FINAL RATIO: Asian portfolio vs Dow Jones Global Index (% per day)', ratdf, ['Period', 'Portfolio_spec', 'DJGI_spec', 'Portfolio_mean_vol', 'DJGI_mean_vol', 'Ratio', 'Verdict']);
    if(len(excdf)):
        show('(6) PERIODS EXCLUDED FROM THE RATIO', excdf);
    show('(7) SIGNIFICANCE TESTS: is the volatility difference statistically significant?  (HAC t-test, block-bootstrap CI, TOST equivalence)', infdf, ['Period', 'N_common', 'Geometric_ratio', 't_statistic', 'p_value', 'Significant_difference', 'Boot_CI_low', 'Boot_CI_high', 'TOST_p', 'Equivalent', 'Conclusion']);
    if(np.isfinite(finarat)):
        print('\n'+'-'*120);
        print(f'Average of {len(ratrows)} per-period ratios: {finarat:.4f}, {finavd}');
        print('(above 1.05 more volatile, 0.95 to 1.05 similar, below 0.95 less volatile)');
        print('-'*120);
    if(poolrow is not None):
        print('\nPooled significance test');
        print(f"  geometric mean ratio      : {poolrow['Geometric_ratio']:.4f}");
        print(f"  HAC (Newey-West) t-test     : t = {poolrow['t_statistic']:.3f}, p = {poolrow['p_value']:.4g}");
        print(f"  bootstrap {100*(1-ALPHA):.0f}% CI for ratio : [{poolrow['Boot_CI_low']:.4f}, {poolrow['Boot_CI_high']:.4f}]  (contains 1: {poolrow['CI_contains_1']})");
        print(f"  TOST equivalence ({poolrow['TOST_margin']})   : p = {poolrow['TOST_p']:.4g}  -> equivalent: {poolrow['Equivalent']}");
        print(f"  => {poolrow['Conclusion']}");
        print('-'*120);
    print(f"\nOutput is in '{FINDIR}/'.");

def figportrets(st, end):
    cols={};
    for nm in PKG:
        cl=dlcl(IDXS[nm], st, end);
        if(cl is None or len(cl)<2):
            print(f'    {nm}: no data');
            return None;
        cols[nm]=logretspct(cl);
    alg=pd.DataFrame(cols).dropna();
    if(alg.empty):
        return None;
    return alg.mean(axis=1);

def diagpass(stdres):
    sr=pd.Series(stdres).dropna().values;
    if(len(sr)<40):
        return False, {};
    try:
        q=float(acorr_ljungbox(sr, lags=[PRIMLAG]).loc[PRIMLAG, 'lb_pvalue']);
        q2=float(acorr_ljungbox(sr**2, lags=[PRIMLAG]).loc[PRIMLAG, 'lb_pvalue']);
        v, lm, v, v=het_arch(sr, nlags=PRIMLAG);
    except Exception as err:
        print(f'    {type(err).__name__}: {err}');
        return False, {};
    ok=all(np.isfinite(x) and x>=ALPHA for x in (q, q2, lm));
    return ok, dict(Q=q, Q2=q2, ARCH_LM=lm);

def selspec(rets, lbl):
    bestok, bestany=None, None;
    for lags in range(0, MAXAR+1):
        for dist in FINDIST:
            for pord in range(1, FIGMAXP+1):
                for q in range(1, FIGMAXQ+1):
                    kw=dict(vol='GARCH', p=pord, o=0, q=q, dist=dist, rescale=False);
                    if(lags==0):
                        kw['mean']='Constant';
                    else:
                        kw['mean'], kw['lags']='AR', lags;
                    try:
                        res=arch_model(rets, **kw).fit(disp='off');
                    except Exception as err:
                        print(f'    {type(err).__name__}: {err}');
                        continue;
                    if(not np.all(np.isfinite(res.params.values))):
                        continue;
                    meanlbl='Constant' if lags==0 else f'AR({lags})';
                    spec=f'GARCH({pord},{q}) | {meanlbl} mean | {dist}';
                    cand=(res.aic, res, spec);
                    if(bestany is None or res.aic<bestany[0]):
                        bestany=cand;
                    ok, v=diagpass(res.std_resid);
                    if(ok and (bestok is None or res.aic<bestok[0])):
                        bestok=cand;
    if(bestok is not None):
        v, res, spec=bestok;
        print(f'    {lbl:34s} -> {spec}   (passes diagnostics)');
        return res, spec;
    if(bestany is not None):
        v, res, spec=bestany;
        print(f'    {lbl:34s} -> {spec}   (no spec passes diagnostics)');
        return res, spec;
    print(f'    {lbl:34s} -> no fit');
    return None, None;

def bldfig(sto, outd):
    prds=[prd for prd in PRDS if prd in sto];
    if(not prds):
        print('no data to plot');
        return None;
    ws=[max((sto[prd]['port_cv'].index[-1]-sto[prd]['port_cv'].index[0]).days, 1) for prd in prds];
    fig, axes=plt.subplots(1, len(prds), figsize=(16, 5.6), sharey=True, gridspec_kw={'width_ratios': ws, 'wspace': 0.07});
    if(len(prds)==1):
        axes=[axes];
    ymax=max(max(float(sto[prd]['port_cv'].max()), float(sto[prd]['base_cv'].max())) for prd in prds);
    for ax, per in zip(axes, prds):
        d=sto[per];
        plab=f"{PORTNM} — {d['port_spec']}" if SHOWSPECINLEG else PORTNM;
        blab=f"Dow Jones Global Index — {d['base_spec']}" if SHOWSPECINLEG else 'Dow Jones Global Index';
        ax.plot(d['port_cv'].index, d['port_cv'].values, lw=1.3, color=CPORT, label=plab);
        ax.plot(d['base_cv'].index, d['base_cv'].values, lw=1.3, color=CBASE, label=blab);
        ax.set_title(per, fontsize=10.5);
        ax.grid(alpha=0.3, linewidth=0.6);
        ax.set_ylim(0, ymax*1.05);
        ax.tick_params(axis='x', labelsize=8, rotation=45);
        for lbl in ax.get_xticklabels():
            lbl.set_ha('right');
        ax.spines['top'].set_visible(False);
        ax.spines['right'].set_visible(False);
    axes[0].set_ylabel('Conditional Volatility (% per day)', fontsize=10);
    hnd, lbls=axes[0].get_legend_handles_labels();
    fig.legend(hnd, lbls, loc='upper center', ncol=2, fontsize=8.5, frameon=False, bbox_to_anchor=(0.5, 1.005));
    fig.suptitle(f'{FIGLBL}: Conditional Volatility Estimated by AR-GARCH(p,q) Models\n{PORTLONG} vs. Dow Jones Global Index', fontsize=13, y=1.16);
    fig.supxlabel('Date  (axis broken between non-contiguous crisis windows)', fontsize=9.5, y=-0.07);
    png=os.path.join(outd, 'Figure_1_conditional_volatility.png');
    pdf=os.path.join(outd, 'Figure_1_conditional_volatility.pdf');
    fig.savefig(png, dpi=300, bbox_inches='tight');
    fig.savefig(pdf, bbox_inches='tight');
    plt.close(fig);
    return png, pdf;

def runfig():
    os.makedirs(FIGDIR, exist_ok=True);
    sto={};
    for prd, (st, end) in PRDS.items():
        print(f'\n{prd}');
        pkg=figportrets(st, end);
        if(pkg is None or len(pkg)<MDLMINOBS):
            print('    skipped: portfolio series missing or too short');
            continue;
        basecl=dlcl(IDXS[BASE], st, end);
        base=logretspct(basecl) if basecl is not None else None;
        if(base is None or len(base)<MDLMINOBS):
            print('    skipped: Dow Jones series missing or too short');
            continue;
        portres, portspec=selspec(pkg, PORTNM);
        baseres, basespec=selspec(base, 'Dow Jones Global Index');
        if(portres is None or baseres is None):
            print('    skipped: a model did not converge');
            continue;
        sto[prd]=dict(port_cv=portres.conditional_volatility, base_cv=baseres.conditional_volatility, port_spec=portspec, base_spec=basespec);
    out=bldfig(sto, FIGDIR);
    if(out):
        print(f'\nSaved {out[0]} and {out[1]}');

def runstg(outdir, lognm, fn):
    os.makedirs(outdir, exist_ok=True);
    logpth=os.path.join(outdir, lognm);
    tee=Tee(logpth);
    sys.stdout=tee;
    try:
        fn();
    finally:
        sys.stdout=tee.terminal;
        tee.log.close();
        print(f'\nConsole log: {logpth}');
STGS=[(STATDIR, 'final_console_output.txt', runstat), (ARCHDIR, 'final_console_output.txt', runarch), (MDLDIR, 'console_output.txt', runmdl), (FINDIR, 'final_console_output.txt', runfin), (FIGDIR, 'figure_console_output.txt', runfig)];
if(__name__=='__main__'):
    for outdir, lognm, fn in STGS:
        runstg(outdir, lognm, fn);
