# _2026-12-22/ /07_ _ /fakecard2.py( , ), cover_boot.py
# : (AUC 0.766, 1.21, 22%),
import numpy as np, pandas as pd
def make(n=30000, seed=0, b_late0=1.35, b_max=0.42, b_n=0.10, b_util=0.10, b_pay=0.10, b0=-2.10):
    r=np.random.default_rng(seed)
    q=r.standard_normal(n)
    L=np.clip(np.round(np.exp(11.7+0.8*(0.45*q+0.89*r.standard_normal(n)))/1e4)*1e4,1e4,1e6)
    sex=np.where(r.random(n)<0.604,2,1); age=np.clip(np.round(22+r.gamma(2.1,6.4,n)),21,79)
    edu=r.choice([1,2,3,4],n,p=[.353,.467,.164,.016]); mar=np.where(r.random(n)<1/(1+np.exp(-(age-35)/5)),1,2); mar[r.random(n)<.012]=3
    zero=r.random(n)<.08; util=np.clip(r.beta(0.55,0.85,n)*1.02+0.02*r.standard_normal(n),0,1.4); util[zero]=0
    d=dict(LIMIT_BAL=L,SEX=sex,EDUCATION=edu,MARRIAGE=mar,AGE=age)
    lat=-0.55*q+0.84*r.standard_normal(n); late=np.zeros((n,6)); cur=np.zeros(n)
    prob=1/(1+np.exp(-(-2.6+1.5*lat+0.9*(util>.7))))
    for j in range(5,-1,-1):                       # ,
        p=np.where(cur>0,0.72,prob*0.62); s=r.random(n)<p
        new=np.where(s,np.where(cur>0,np.minimum(cur+(r.random(n)<.12),8),np.where(r.random(n)<.30,1,2)),0); late[:,j]=new; cur=new
    for j,c in enumerate(["PAY_0","PAY_2","PAY_3","PAY_4","PAY_5","PAY_6"]): d[c]=np.where(late[:,j]>0,late[:,j],r.choice([-2,-1,0],n,p=[.12,.23,.65])).astype(int)
    ut=util[:,None]*np.clip(1+0.28*np.cumsum(r.standard_normal((n,6)),1)*0.45,0,3); bill=np.round(ut*L[:,None])
    for j in range(6): d[f"BILL_AMT{j+1}"]=bill[:,j]
    full=r.random(n)<.30
    for j in range(6):
        pay=np.where(full,bill[:,j]*np.clip(1+.1*r.standard_normal(n),0,2),bill[:,j]*0.045+np.exp(6.6+1.0*r.standard_normal(n)))*np.exp(.25*q); pay[r.random(n)<np.where(late[:,j]>0,.45,.12)]=0; d[f"PAY_AMT{j+1}"]=np.round(pay)
    df=pd.DataFrame(d)
    lg=b0+b_late0*(late[:,0]>=1)+b_max*late.max(1)+b_n*(late>=1).sum(1)+b_util*util*2-b_pay*(np.log1p(df.PAY_AMT1)-7)/2-0.18*(np.log(L)-11.7)+0.10*(sex==1)-0.06*(edu==1)+0.10*(mar==1)+0.004*(age-35)
    df["Y"]=(r.random(n)<1/(1+np.exp(-lg))).astype(int)
    return df
