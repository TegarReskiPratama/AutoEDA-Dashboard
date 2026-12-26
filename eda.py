"""Non-mutating, JSON-safe exploratory profiling."""
import math
import numpy as np
import pandas as pd

def read_csv(source, max_rows=200_000):
    df=pd.read_csv(source,nrows=max_rows+1)
    if len(df)>max_rows or len(df.columns)>200: raise ValueError("Dataset exceeds row or column limit.")
    return df

def scalar(value):
    if pd.isna(value): return None
    if isinstance(value,(float,np.floating)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value,(int,np.integer)): return int(value)
    return str(value)

def numeric_frame(df):
    return df.select_dtypes(include="number").replace([np.inf,-np.inf],np.nan)

def iqr_outliers(series):
    values=series.replace([np.inf,-np.inf],np.nan).dropna()
    if values.empty: return {"q1":None,"q3":None,"lower":None,"upper":None,"outliers":0}
    q1,q3=values.quantile([.25,.75]); iqr=q3-q1
    lower,upper=q1-1.5*iqr,q3+1.5*iqr
    return {"q1":scalar(q1),"q3":scalar(q3),"lower":scalar(lower),"upper":scalar(upper),
            "outliers":int(((values<lower)|(values>upper)).sum())}

def profile(df):
    numeric=numeric_frame(df)
    cols=[]
    for column in df.columns:
        s=df[column]
        cols.append({"column":str(column),"dtype":str(s.dtype),"missing":int(s.isna().sum()),
                     "missing_percent":float(s.isna().mean()*100) if len(s) else 0.0,"unique":int(s.nunique())})
    stats={}
    outliers={}
    for column in numeric.columns:
        values=numeric[column].dropna()
        stats[str(column)]={k:scalar(v) for k,v in values.describe().items()} if len(values) else {"count":0}
        outliers[str(column)]=iqr_outliers(numeric[column])
    corr=numeric.corr(method="pearson")
    correlations={str(c):{str(k):scalar(v) for k,v in corr[c].items()} for c in corr.columns}
    return {"overview":{"rows":int(len(df)),"columns":int(len(df.columns)),"missing_cells":int(df.isna().sum().sum()),
                        "duplicates":int(df.duplicated().sum()) if len(df.columns) else 0},
            "columns":cols,"statistics":stats,"correlation":correlations,"outliers":outliers}
