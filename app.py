import json
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from eda import profile, read_csv, numeric_frame

st.set_page_config(page_title="AutoEDA Dashboard",layout="wide")
st.title("AutoEDA Dashboard")
st.caption("Understand a dataset before preprocessing or model training.")
upload=st.file_uploader("Upload CSV dataset",type=["csv"])
try:
    if upload and upload.size>20*1024*1024: raise ValueError("Maximum file size: 20 MB")
    df=read_csv(upload or Path(__file__).parent/"examples"/"sales.csv")
except Exception as exc:
    st.error(f"Unable to load dataset: {exc}")
    st.stop()
report=profile(df)
for column,(name,value) in zip(st.columns(4), report["overview"].items()):
    column.metric(name.replace("_"," ").title(),value)
tabs=st.tabs(["Dataset","Data quality","Distributions","Correlation","Outliers"])
num=numeric_frame(df)
with tabs[0]:
    st.dataframe(df.head(100),use_container_width=True)
    st.subheader("Column profiles")
    st.dataframe(pd.DataFrame(report["columns"]),use_container_width=True)
    if report["statistics"]:
        st.subheader("Numerical statistics")
        st.dataframe(pd.DataFrame(report["statistics"]).T,use_container_width=True)
with tabs[1]:
    quality=pd.DataFrame(report["columns"])
    if not quality.empty:
        st.bar_chart(quality.set_index("column")["missing_percent"])
    st.write(f'Duplicate rows: {report["overview"]["duplicates"]}')
with tabs[2]:
    if len(num.columns):
        col=st.selectbox("Numeric feature",list(num.columns))
        values=num[col].dropna()
        if not values.empty:
            fig,ax=plt.subplots(); ax.hist(values,bins=20,color="#2563eb"); ax.set_xlabel(col); ax.set_ylabel("Frequency"); st.pyplot(fig); plt.close(fig)
        else: st.info("No valid numeric values.")
    categorical=[c for c in df.columns if c not in num.columns]
    if categorical:
        cat=st.selectbox("Categorical feature",categorical)
        st.bar_chart(df[cat].astype("string").fillna("(missing)").value_counts().head(20))
with tabs[3]:
    if len(num.columns)>=2:
        selected=st.multiselect("Correlation features",list(num.columns),default=list(num.columns[:10]),max_selections=20)
        if len(selected)>=2:
            corr=num[selected].corr()
            fig,ax=plt.subplots(figsize=(8,6))
            im=ax.imshow(corr,vmin=-1,vmax=1,cmap="coolwarm")
            ax.set_xticks(range(len(corr.columns)),corr.columns,rotation=90); ax.set_yticks(range(len(corr.columns)),corr.columns)
            fig.colorbar(im,ax=ax); fig.tight_layout(); st.pyplot(fig); plt.close(fig)
        x=st.selectbox("Scatter X",list(num.columns),key="x")
        y=st.selectbox("Scatter Y",list(num.columns),index=1,key="y")
        scatter=num[[x,y]].dropna() if x!=y else num[[x]].dropna()
        if x!=y and not scatter.empty:
            if len(scatter)>10000: scatter=scatter.sample(10000,random_state=42)
            st.scatter_chart(scatter,x=x,y=y)
    else: st.info("At least two numerical features are needed.")
with tabs[4]:
    if report["outliers"]:
        st.dataframe(pd.DataFrame(report["outliers"]).T,use_container_width=True)
        st.caption("Potential outliers are flagged using the 1.5 × IQR rule, not removed.")
    else: st.info("No numerical features.")
st.download_button("Export EDA report",json.dumps(report,indent=2,allow_nan=False),"eda_report.json","application/json")
