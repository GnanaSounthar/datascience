import streamlit as st, pandas as pd
st.set_page_config(page_title='Retail Demand Forecasts', layout='wide')
st.title('🧮 Retail Demand Forecasts')
uploaded_hist = st.file_uploader('Upload historical CSV (date,item_id,store_id,on_promo,sales_qty)', type=['csv'])
uploaded_fcst = st.file_uploader('Upload forecast CSV (item_id,store_id,date,forecast,lower,upper)', type=['csv'])
if uploaded_hist and uploaded_fcst:
    hist = pd.read_csv(uploaded_hist, parse_dates=['date'])
    fcst = pd.read_csv(uploaded_fcst, parse_dates=['date'])
    key = st.selectbox('Select (item, store)', sorted({(i,s) for i,s in zip(hist.item_id, hist.store_id)}))
    if key:
        it, stid = key
        h = hist[(hist.item_id==it)&(hist.store_id==stid)].sort_values('date')
        f = fcst[(fcst.item_id==it)&(fcst.store_id==stid)].sort_values('date')
        st.line_chart(h.set_index('date')['sales_qty'])
        st.line_chart(f.set_index('date')[['forecast','lower','upper']])
else:
    st.info('Upload both files to visualize.')
