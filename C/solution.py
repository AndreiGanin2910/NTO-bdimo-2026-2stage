""" Python 3.11.0 (запускалось на маке)

Выполните (для мака):
python3 -m pip install -r requirements.txt
python3 solution.py
"""

import os
import numpy as np
import pandas as pd
import torch
from huggingface_hub import hf_hub_download
from sdm import TableTensor, infer_stypes
from sdm.models import KumoTabular

os.environ["HF_HOME"] = os.path.abspath("models/hf")
os.environ["OPENBLAS_NUM_THREADS"] ="2"
os.environ["OMP_NUM_THREADS"] = "4"

for filename in ("config.json", "large/regressor.pt"):
    hf_hub_download("nvidia/Kumo-Tabular", filename, revision = "v1.0.1")

target = "yield_t_ha"

def pred_kumo(tr_X, test_x, tr_y,add_feat):
    tr_X = tr_X.copy()
    test_x = test_x.copy()
    numeric = tr_X.select_dtypes("number").columns
    tr_X[numeric] =tr_X[numeric].replace([np.inf, -np.inf],np.nan)
    test_x[numeric] = test_x[numeric].replace([np.inf,-np.inf], np.nan)

    if add_feat:
        for fr in (tr_X,test_x):
            n = fr["fertilizer_n_kg_ha"]
            p = fr["fertilizer_p_kg_ha"]
            pot = fr["fertilizer_k_kg_ha"]

            fr["nitrogen_share"] = n /(n + p + pot + 1)
            fr["temperature_asymmetry"] = (
                (2*fr["temp_mean_c"]) - fr["temp_max_mean_c"] - fr["temp_min_mean_c"])
            fr["machinery_hp_per_ha"] = fr["machinery_power_hp"] / (fr["field_area_ha"]+ 1)

    numeric = tr_X.select_dtypes("number").columns
    medians = tr_X[numeric].median()
    tr_X[numeric] = tr_X[numeric].fillna(medians)
    test_x[numeric]= test_x[numeric].fillna(medians)

    con_df = tr_X.assign(**{target: tr_y})
    query_df = test_x.assign(**{target: np.nan})
    data = pd.concat([con_df,query_df],ignore_index = True)
    schema = infer_stypes(data, overrides= {target: "numerical"})
    table = TableTensor.from_pandas(data, stypes = schema, device = "cpu")
    con, query = table[: len(con_df)], table[len(con_df): ]

    kumo = KumoTabular(task = "regression",
                        size = "large",
                        device = "cpu")
    
    with torch.inference_mode():
        kumo.fit(
            x = con.drop_columns(target),
            y = con[target],
            num_estimators = 2,
            generator =torch.Generator(device = "cpu").manual_seed(42))
        
        batches = query.drop_columns(target).split(256)
        pred = []
        for batch in batches:
            ensemble = kumo.predict(batch).numerical
            batch_pred = ensemble.mean(dim =-1).cpu().numpy()
            pred.append(batch_pred)
    return np.concatenate(pred)

train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")
X = train.drop(columns = target)
y = np.log1p(train[target].to_numpy())

torch.set_num_threads(4)
kumo_plain = pred_kumo(X, test, y, add_feat = False)
kumo_enr = pred_kumo(X, test, y, add_feat = True)
kumo_log = (0.5 * kumo_plain) + (0.5 * kumo_enr)
prediction = np.expm1(kumo_log).clip(min = 0)

submission_data = {target: prediction}
submission = pd.DataFrame(submission_data)
submission.to_csv("submission_kumo.csv", index = False)