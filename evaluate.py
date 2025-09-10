import argparse, pandas as pd, numpy as np
from sklearn.metrics import mean_squared_error

def mape(y_true, y_pred):
    y_true = y_true.astype(float)
    y_pred = y_pred.astype(float)
    return (abs((y_true - y_pred) / y_true.replace(0, 1e-6))).mean() * 100

def main(args):
    df = pd.read_csv(args.data)
    df['date'] = pd.to_datetime(df['date'])
    # Simple split by date
    train = df[df['date'] < pd.to_datetime(args.split_date)]
    test = df[df['date'] >= pd.to_datetime(args.split_date)]
    # naive seasonal forecast: last 7-day average
    preds = []
    for (it, st), sub in train.groupby(['item_id','store_id']):
        sub = sub.sort_values('date')
        hist = sub.tail(7)['sales_qty'].mean()
        test_sub = test[(test['item_id']==it)&(test['store_id']==st)].copy()
        test_sub['pred'] = hist
        preds.append(test_sub)
    pred_df = pd.concat(preds, ignore_index=True)
    rmse = mean_squared_error(pred_df['sales_qty'], pred_df['pred'], squared=False)
    mp = mape(pred_df['sales_qty'], pred_df['pred'])
    print({'rmse': rmse, 'mape': mp})

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True)
    p.add_argument('--split_date', required=True)
    args = p.parse_args()
    main(args)
