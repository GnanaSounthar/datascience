import argparse, pandas as pd, numpy as np
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.preprocessing import OneHotEncoder

def make_features(df):
    df = df.copy()
    df['date'] = pd.to_datetime(df['date'])
    df['dow'] = df['date'].dt.dayofweek
    # One-hot encode dow for exog
    ohe = OneHotEncoder(sparse=False, drop='first')
    dow_mat = ohe.fit_transform(df[['dow']])
    dow_cols = [f'dow_{i}' for i in range(1,7)]
    exog = pd.DataFrame(dow_mat, columns=dow_cols, index=df.index)
    df = pd.concat([df, exog], axis=1)
    return df, dow_cols

def fit_and_forecast(sub, horizon):
    sub = sub.sort_values('date')
    sub, dow_cols = make_features(sub)
    endog = sub['sales_qty'].astype(float)
    exog_cols = ['on_promo'] + dow_cols
    exog = sub[exog_cols]
    # Simple seasonal model with weekly seasonality
    model = SARIMAX(endog, exog=exog, order=(1,0,1), seasonal_order=(1,0,1,7), enforce_stationarity=False, enforce_invertibility=False)
    res = model.fit(disp=False)
    # future exog: assume no promo and repeat last week dows
    last_date = sub['date'].max()
    future_dates = pd.date_range(last_date + pd.Timedelta(days=1), periods=horizon, freq='D')
    dow_future = pd.DataFrame({'dow': future_dates.dayofweek})
    # one-hot
    from sklearn.preprocessing import OneHotEncoder
    ohe = OneHotEncoder(sparse=False, drop='first')
    dow_mat = ohe.fit_transform(dow_future[['dow']])
    dow_cols = [f'dow_{i}' for i in range(1,7)]
    dow_future_mat = pd.DataFrame(dow_mat, columns=dow_cols)
    future_exog = pd.concat([pd.Series([0]*horizon, name='on_promo'), dow_future_mat], axis=1)
    fcst = res.get_forecast(steps=horizon, exog=future_exog)
    mean = fcst.predicted_mean.clip(0)
    ci = fcst.conf_int()
    df_out = pd.DataFrame({
        'date': future_dates,
        'forecast': mean.values,
        'lower': ci.iloc[:,0].clip(0).values,
        'upper': ci.iloc[:,1].clip(0).values
    })
    return df_out

def main(args):
    df = pd.read_csv(args.data)
    df['date'] = pd.to_datetime(df['date'])
    out_all = []
    for (it, st), sub in df.groupby(['item_id','store_id']):
        try:
            fcst = fit_and_forecast(sub, args.horizon)
            fcst.insert(0, 'item_id', it)
            fcst.insert(1, 'store_id', st)
            out_all.append(fcst)
        except Exception as e:
            print('Failed for', it, st, e)
    out = pd.concat(out_all, ignore_index=True)
    out.to_csv(args.out, index=False)
    print(f'Saved forecasts -> {args.out}')

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True)
    p.add_argument('--horizon', type=int, default=30)
    p.add_argument('--out', default='forecasts.csv')
    args = p.parse_args()
    main(args)
