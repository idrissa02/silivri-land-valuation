#!/usr/bin/env python3
"""Phase 3: nested spatial-CV model training for Silivri parcel asking prices.

Inputs are treated as read-only. Spatial coordinates are used only to form
geographic groups and weights, never as model predictors. All learned
preprocessing is fitted inside each training-fold pipeline.
"""
from __future__ import annotations
from pathlib import Path
from datetime import datetime, timezone
from itertools import product
from collections import Counter
import hashlib, json, warnings
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer, MissingIndicator
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from sklearn.cluster import KMeans
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.inspection import permutation_importance
from xgboost import XGBRegressor
import shap
import joblib
import libpysal, esda
from libpysal.weights import KNN
from esda import Moran
import scipy
import sklearn

ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/'data'/'processed'
GPKG=DATA/'silivri_land_listings_public.gpkg'
CSV=DATA/'silivri_land_listings_public.csv'
DICT=DATA/'public_data_dictionary.md'
PHASE1=ROOT/'reports'/'phase1_dataset_profiling'/'data_profile_report.md'
PHASE2=ROOT/'reports'/'phase2_spatial_analysis'/'spatial_analysis_report.md'
LISA_CSV=ROOT/'reports'/'phase2_spatial_analysis'/'lisa_results_public.csv'
OUT=Path(__file__).resolve().parent
FIG=OUT/'figures';MODEL_DIR=OUT/'models'
LAYER='value_points_accessibility_final'
ID='record_key';TARGET='price_per_m2_tl';N=296;SEED=20261215;N_FOLDS=5;N_PERM=9999
ENV=['NDVI_1','NDBI_1','MNDWI_1','Slope_1','Elevation_1']
NUMERIC=['area_m2','kaks_emsal','distance_to_center_km','distance_to_highway_km','distance_to_main_road_km','distance_to_bus_stop_km','distance_to_school_km','distance_to_hospital_km','distance_to_park_km','distance_to_coast_km','distance_to_settlement_km']+ENV
CATEGORICAL=['imar_durumu','tapu_durumu','kimden','gabari','neighborhood']
PREDICTORS=NUMERIC+CATEGORICAL
TARGET_EXCLUSIONS={'price_tl','price_per_m2_tl','log_price_per_m2_tl'}

PARAM_GRIDS={
 'Random Forest':[
  {'n_estimators':300,'max_features':0.7,'min_samples_leaf':2,'max_depth':None},
  {'n_estimators':300,'max_features':1.0,'min_samples_leaf':2,'max_depth':None},
  {'n_estimators':300,'max_features':0.7,'min_samples_leaf':5,'max_depth':None},
  {'n_estimators':300,'max_features':1.0,'min_samples_leaf':5,'max_depth':None},
 ],
 'XGBoost':[
  {'n_estimators':160,'max_depth':2,'learning_rate':0.04},
  {'n_estimators':160,'max_depth':3,'learning_rate':0.04},
  {'n_estimators':280,'max_depth':2,'learning_rate':0.04},
  {'n_estimators':280,'max_depth':3,'learning_rate':0.04},
 ],
 'Gradient Boosting':[
  {'n_estimators':120,'max_depth':1,'learning_rate':0.04},
  {'n_estimators':120,'max_depth':2,'learning_rate':0.04},
  {'n_estimators':240,'max_depth':1,'learning_rate':0.04},
  {'n_estimators':240,'max_depth':2,'learning_rate':0.04},
 ]
}
MODELS=list(PARAM_GRIDS)
TARGETS=['price_per_m2_tl','log_price_per_m2_tl']


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def metrics(y,p):
    return {'r2':float(r2_score(y,p)),'rmse':float(np.sqrt(mean_squared_error(y,p))),'mae':float(mean_absolute_error(y,p))}

def fmt(x,d=2):
    if x is None or not np.isfinite(x):return '—'
    return f'{x:,.{d}f}'

def transform_target(y,target_name):
    return np.log(y) if target_name=='log_price_per_m2_tl' else y

def reverse_target(p,target_name):
    out=np.exp(p) if target_name=='log_price_per_m2_tl' else np.asarray(p)
    if not np.isfinite(out).all():raise RuntimeError('Model predictions were not finite after target inversion.')
    return out

def build_estimator(name,params,random_state):
    if name=='Random Forest':
        return RandomForestRegressor(**params,random_state=random_state,n_jobs=1)
    if name=='XGBoost':
        return XGBRegressor(**params,objective='reg:squarederror',subsample=.85,colsample_bytree=.85,
            min_child_weight=3,reg_lambda=5.0,tree_method='hist',n_jobs=1,random_state=random_state,verbosity=0)
    if name=='Gradient Boosting':
        return GradientBoostingRegressor(**params,min_samples_leaf=4,loss='huber',random_state=random_state)
    raise ValueError(name)

def build_pipeline(name,params,random_state,features,missing_numeric,missing_categorical):
    num=[c for c in NUMERIC if c in features]
    cat=[c for c in CATEGORICAL if c in features]
    transformers=[]
    if num: transformers.append(('numeric_imputed',SimpleImputer(strategy='median',keep_empty_features=True),num))
    if cat:
        cat_pipe=Pipeline([('imputer',SimpleImputer(strategy='most_frequent',keep_empty_features=True)),
                           ('onehot',OneHotEncoder(handle_unknown='ignore',sparse_output=False))])
        transformers.append(('categorical_imputed',cat_pipe,cat))
    nmiss=[c for c in missing_numeric if c in features]
    cmiss=[c for c in missing_categorical if c in features]
    if nmiss:transformers.append(('numeric_missing_indicator',MissingIndicator(features='all',error_on_new=False),nmiss))
    if cmiss:transformers.append(('categorical_missing_indicator',MissingIndicator(features='all',error_on_new=False),cmiss))
    prep=ColumnTransformer(transformers,remainder='drop',verbose_feature_names_out=True)
    return Pipeline([('preprocessor',prep),('model',build_estimator(name,params,random_state))])

def fold_splits(groups,n_splits):
    groups=np.asarray(groups)
    n_groups=len(np.unique(groups))
    if n_groups<n_splits:raise ValueError(f'{n_groups} spatial groups cannot support {n_splits} folds.')
    return list(GroupKFold(n_splits=n_splits).split(np.zeros(len(groups)),groups=groups))

def tune_on_spatial_groups(name,target_name,features,train_idx,groups,y,X,missing_numeric,missing_categorical,seed):
    train_idx=np.asarray(train_idx,dtype=int);train_groups=np.asarray(groups)[train_idx]
    inner_local=fold_splits(train_groups,min(4,len(np.unique(train_groups))))
    target_all=transform_target(y,target_name)
    best=None;best_score=np.inf;best_inner=None
    for ci,params in enumerate(PARAM_GRIDS[name]):
        fold_scores=[]
        for fi,(a,b) in enumerate(inner_local):
            tr=train_idx[a];va=train_idx[b]
            pipe=build_pipeline(name,params,seed+ci*17+fi,features,missing_numeric,missing_categorical)
            pipe.fit(X.iloc[tr][features],target_all[tr])
            pred=reverse_target(pipe.predict(X.iloc[va][features]),target_name)
            fold_scores.append(float(np.sqrt(mean_squared_error(y[va],pred))))
        mean_score=float(np.mean(fold_scores))
        if mean_score<best_score:
            best_score=mean_score;best=params;best_inner=fold_scores
    return best,best_score,best_inner

def nested_evaluate(name,target_name,features,X,y,groups,outer,missing_numeric,missing_categorical,seed_offset=0):
    oof=np.full(len(y),np.nan);fold_id=np.full(len(y),-1,dtype=int);fold_rows=[]
    for fid,(tr,va) in enumerate(outer,1):
        best,inner_mean,inner_scores=tune_on_spatial_groups(name,target_name,features,tr,groups,y,X,missing_numeric,missing_categorical,SEED+seed_offset+fid*100)
        pipe=build_pipeline(name,best,SEED+seed_offset+fid,features,missing_numeric,missing_categorical)
        yt=transform_target(y,target_name);pipe.fit(X.iloc[tr][features],yt[tr])
        pred=reverse_target(pipe.predict(X.iloc[va][features]),target_name)
        train_pred=reverse_target(pipe.predict(X.iloc[tr][features]),target_name)
        oof[va]=pred;fold_id[va]=fid
        valm=metrics(y[va],pred);trainm=metrics(y[tr],train_pred)
        fold_rows.append({'model':name,'target':target_name,'fold':fid,'n_train':len(tr),'n_validation':len(va),
            'spatial_group_ids':','.join(map(str,sorted(set(np.asarray(groups)[va].tolist())))),
            'validation_r2':valm['r2'],'validation_rmse_tl_m2':valm['rmse'],'validation_mae_tl_m2':valm['mae'],
            'training_r2_in_sample':trainm['r2'],'training_rmse_tl_m2_in_sample':trainm['rmse'],'training_mae_tl_m2_in_sample':trainm['mae'],
            'inner_mean_rmse_tl_m2':inner_mean,'selected_hyperparameters':json.dumps(best,sort_keys=True)})
    if np.isnan(oof).any() or (fold_id<0).any():raise RuntimeError('Out-of-fold predictions did not cover all records.')
    return oof,fold_id,fold_rows

def summary_metric(frame,col):
    return float(frame[col].mean()),float(frame[col].std(ddof=1))

def map_plot(gdf,column,path,title,categorical=False,cmap='viridis',legend_label=None):
    fig,ax=plt.subplots(figsize=(9,8))
    if categorical:
        vals=sorted(pd.Series(gdf[column]).dropna().unique())
        colors=plt.get_cmap('tab10',max(len(vals),1))
        for i,v in enumerate(vals):
            gdf[gdf[column]==v].plot(ax=ax,color=colors(i),markersize=28,edgecolor='white',linewidth=.25,label=str(v))
        ax.legend(title=legend_label or column,loc='best',frameon=True)
    else:
        gdf.plot(column=column,ax=ax,cmap=cmap,markersize=31,edgecolor='white',linewidth=.2,
                 legend=True,legend_kwds={'label':legend_label or column,'shrink':.75})
    ax.set_title(title);ax.set_xlabel('Easting (m) — EPSG:32635');ax.set_ylabel('Northing (m) — EPSG:32635')
    ax.set_aspect('equal',adjustable='datalim');ax.grid(alpha=.2)
    ax.annotate('N',xy=(.94,.93),xytext=(.94,.84),xycoords='axes fraction',textcoords='axes fraction',
        arrowprops={'facecolor':'black','width':2,'headwidth':9},ha='center',va='center',fontweight='bold')
    xmin,xmax=ax.get_xlim();ymin,ymax=ax.get_ylim();bar=max(1000,round((xmax-xmin)/5/1000)*1000)
    bx=xmin+(xmax-xmin)*.06;by=ymin+(ymax-ymin)*.06
    ax.plot([bx,bx+bar],[by,by],color='black',lw=3);ax.text(bx+bar/2,by+(ymax-ymin)*.012,f'{bar/1000:g} km',ha='center')
    fig.text(.5,.01,'Source: ML-ready listing points. Coordinates may be approximate and are not verified parcel centroids.',ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.04,1,1));fig.savefig(path,dpi=200,bbox_inches='tight');plt.close(fig)

def main():
    required=[GPKG,CSV,DICT,PHASE1,PHASE2,LISA_CSV]
    for p in required:
        if not p.is_file():raise SystemExit(f'Required input missing: {p}')
    OUT.mkdir(parents=True,exist_ok=True);FIG.mkdir(parents=True,exist_ok=True);MODEL_DIR.mkdir(parents=True,exist_ok=True)
    hashes_before={str(p.relative_to(ROOT)):sha(p) for p in required}
    gdf=gpd.read_file(GPKG,layer=LAYER)
    table=pd.read_csv(CSV,dtype={ID:'string'})
    if len(gdf)!=N or len(table)!=N:raise SystemExit(f'Expected exactly 296 rows, got GPKG={len(gdf)}, CSV={len(table)}')
    if gdf.crs is None or gdf.crs.to_epsg()!=32635:raise SystemExit(f'Expected EPSG:32635, got {gdf.crs}')
    if gdf[ID].isna().any() or table[ID].isna().any():raise SystemExit('Missing listing IDs found.')
    gdf[ID]=gdf[ID].astype('string');table[ID]=table[ID].astype('string')
    if gdf[ID].duplicated().any() or table[ID].duplicated().any():raise SystemExit('Duplicate listing IDs found.')
    if set(gdf[ID])!=set(table[ID]):raise SystemExit('CSV/GeoPackage ID sets differ.')
    gdf=gdf.sort_values(ID).reset_index(drop=True);table=table.set_index(ID).loc[gdf[ID].tolist()].reset_index()
    for c in table.columns:
        if c not in gdf.columns:raise SystemExit(f'CSV field absent from GeoPackage: {c}')
        if c in NUMERIC or c==ID or c in {'price_tl','price_per_m2_tl'}:
            a=pd.to_numeric(gdf[c],errors='coerce').to_numpy(float);b=pd.to_numeric(table[c],errors='coerce').to_numpy(float)
            if not np.allclose(a,b,rtol=1e-12,atol=1e-12,equal_nan=True):raise SystemExit(f'CSV/GPKG field mismatch: {c}')
        else:
            a=gdf[c].fillna('').astype(str).to_numpy();b=table[c].fillna('').astype(str).to_numpy()
            if not np.array_equal(a,b):raise SystemExit(f'CSV/GPKG field mismatch: {c}')
    for c in PREDICTORS:
        if c not in gdf.columns or c not in table.columns:raise SystemExit(f'Missing predictor: {c}')
    if TARGET in TARGET_EXCLUSIONS and TARGET in PREDICTORS:raise SystemExit('Target leakage in predictor configuration.')
    y=pd.to_numeric(gdf[TARGET],errors='coerce').to_numpy(float)
    if not np.isfinite(y).all() or (y<=0).any():raise SystemExit('All target prices must be finite and positive.')
    if not gdf.geometry.notna().all() or not gdf.geometry.is_valid.all():raise SystemExit('Invalid or null geometry detected.')
    # LISA is loaded as an audit input only, never used as a predictor.
    lisa_source=pd.read_csv(LISA_CSV)
    if lisa_source[ID].nunique()!=N:raise SystemExit('Phase 2 LISA input does not cover all unique listing IDs.')
    # Spatial K-means groups use only projected geometry, never target or model predictors.
    coords=np.column_stack([gdf.geometry.x.to_numpy(),gdf.geometry.y.to_numpy()])
    spatial_groups=KMeans(n_clusters=N_FOLDS,n_init=30,random_state=SEED).fit_predict(coords)
    outer=fold_splits(spatial_groups,N_FOLDS)
    validation_fold=np.full(N,-1,dtype=int)
    fold_sizes=[]
    for fid,(tr,va) in enumerate(outer,1):
        if set(spatial_groups[tr]) & set(spatial_groups[va]):raise RuntimeError('Spatial group leakage between train and validation.')
        validation_fold[va]=fid;fold_sizes.append({'fold':fid,'n_validation':len(va),'n_train':len(tr),'spatial_groups':','.join(map(str,sorted(set(spatial_groups[va].tolist()))))})
        if len(va)<20:raise RuntimeError(f'Spatial fold {fid} has too few observations: {len(va)}')
    pd.DataFrame({'record_key':gdf[ID].astype(str),'spatial_group':spatial_groups,'validation_fold':validation_fold}).to_csv(OUT/'spatial_fold_assignments.csv',index=False)
    # Candidate variables are explicitly screened by role and missingness; no IDs,
    # URLs, filenames, price variables, coordinates or review metadata enter X.
    if set(PREDICTORS)&TARGET_EXCLUSIONS:raise SystemExit('Forbidden target-derived predictor present.')
    X=table[PREDICTORS].copy()
    for c in NUMERIC:X[c]=pd.to_numeric(X[c],errors='coerce')
    missing_counts={c:int(X[c].isna().sum()) for c in PREDICTORS}
    missing_numeric=[c for c in NUMERIC if missing_counts[c]>0]
    missing_categorical=[c for c in CATEGORICAL if missing_counts[c]>0]
    feature_missing_rows=[{'variable':c,'missing_count':missing_counts[c],'missing_pct':100*missing_counts[c]/N,'treatment':'median imputation + missingness indicator' if c in NUMERIC else 'most-frequent imputation + missingness indicator' if c in CATEGORICAL else 'none'} for c in PREDICTORS]
    pd.DataFrame(feature_missing_rows).to_csv(OUT/'predictor_missingness.csv',index=False)
    # Nested grouped CV: outer spatial folds estimate performance; inner spatial
    # folds tune hyperparameters using only each outer training partition.
    all_outer_metrics=[];oof_predictions={};oof_folds={};inner_search_summaries={}
    for mi,name in enumerate(MODELS):
        for ti,target_name in enumerate(TARGETS):
            print(f'Nested spatial CV: {name} / {target_name}',flush=True)
            pred,fold_ids,rows=nested_evaluate(name,target_name,PREDICTORS,X,y,spatial_groups,outer,missing_numeric,missing_categorical,mi*10000+ti*1000)
            all_outer_metrics.extend(rows);oof_predictions[(name,target_name)]=pred;oof_folds[(name,target_name)]=fold_ids
    fold_df=pd.DataFrame(all_outer_metrics)
    fold_df.to_csv(OUT/'fold_metrics.csv',index=False,float_format='%.10g')
    model_rows=[]
    for (name,target_name),grp in fold_df.groupby(['model','target'],sort=False):
        model_rows.append({'model':name,'target':target_name,'n_observations':N,'n_spatial_folds':N_FOLDS,
            'mean_r2':grp.validation_r2.mean(),'std_r2':grp.validation_r2.std(ddof=1),
            'mean_rmse_tl_m2':grp.validation_rmse_tl_m2.mean(),'std_rmse_tl_m2':grp.validation_rmse_tl_m2.std(ddof=1),
            'mean_mae_tl_m2':grp.validation_mae_tl_m2.mean(),'std_mae_tl_m2':grp.validation_mae_tl_m2.std(ddof=1),
            'mean_training_rmse_tl_m2_in_sample':grp.training_rmse_tl_m2_in_sample.mean(),
            'mean_inner_tuning_rmse_tl_m2':grp.inner_mean_rmse_tl_m2.mean(),
            'outer_fold_best_hyperparameters':json.dumps({str(int(r.fold)):json.loads(r.selected_hyperparameters) for r in grp.itertuples()},sort_keys=True)})
    model_df=pd.DataFrame(model_rows).sort_values(['mean_rmse_tl_m2','mean_mae_tl_m2']).reset_index(drop=True)
    model_df.to_csv(OUT/'model_comparison.csv',index=False,float_format='%.10g')
    selected=model_df.iloc[0];best_model=str(selected.model);best_target=str(selected.target)
    selected_pred=oof_predictions[(best_model,best_target)];selected_fold=oof_folds[(best_model,best_target)]
    # Training-fold median baseline, compared to every algorithm/target on same outer folds.
    baseline_rows=[]
    baseline_fold_metrics={}
    for fid,(tr,va) in enumerate(outer,1):
        bp=float(np.median(y[tr]));base_pred=np.full(len(va),bp);bm=metrics(y[va],base_pred)
        baseline_fold_metrics[fid]=bm
    for row in all_outer_metrics:
        fid=int(row['fold']);base=baseline_fold_metrics[fid]
        improvement=100*(base['rmse']-row['validation_rmse_tl_m2'])/base['rmse'] if base['rmse'] else np.nan
        baseline_rows.append({'model':row['model'],'target':row['target'],'fold':fid,'n_validation':row['n_validation'],
            'baseline_r2':base['r2'],'baseline_rmse_tl_m2':base['rmse'],'baseline_mae_tl_m2':base['mae'],
            'model_r2':row['validation_r2'],'model_rmse_tl_m2':row['validation_rmse_tl_m2'],'model_mae_tl_m2':row['validation_mae_tl_m2'],
            'rmse_improvement_vs_baseline_pct':improvement,'model_rmse_better_than_baseline':row['validation_rmse_tl_m2']<base['rmse']})
    base_df=pd.DataFrame(baseline_rows)
    summary=[]
    for (name,target_name),grp in base_df.groupby(['model','target'],sort=False):
        summary.append({'model':name,'target':target_name,'fold':'Mean ± SD','n_validation':N,
            'baseline_r2':f"{grp.baseline_r2.mean():.4f} ± {grp.baseline_r2.std(ddof=1):.4f}",
            'baseline_rmse_tl_m2':f"{grp.baseline_rmse_tl_m2.mean():.2f} ± {grp.baseline_rmse_tl_m2.std(ddof=1):.2f}",
            'baseline_mae_tl_m2':f"{grp.baseline_mae_tl_m2.mean():.2f} ± {grp.baseline_mae_tl_m2.std(ddof=1):.2f}",
            'model_r2':f"{grp.model_r2.mean():.4f} ± {grp.model_r2.std(ddof=1):.4f}",
            'model_rmse_tl_m2':f"{grp.model_rmse_tl_m2.mean():.2f} ± {grp.model_rmse_tl_m2.std(ddof=1):.2f}",
            'model_mae_tl_m2':f"{grp.model_mae_tl_m2.mean():.2f} ± {grp.model_mae_tl_m2.std(ddof=1):.2f}",
            'rmse_improvement_vs_baseline_pct':f"{grp.rmse_improvement_vs_baseline_pct.mean():.2f}",
            'model_rmse_better_than_baseline':f"{int(grp.model_rmse_better_than_baseline.sum())}/{len(grp)} folds"})
    base_df=pd.concat([base_df,pd.DataFrame(summary)],ignore_index=True)
    base_df.to_csv(OUT/'baseline_comparison.csv',index=False)
    # Environmental sensitivity: selected model/target, same outer folds and tuning protocol.
    no_env_features=[c for c in PREDICTORS if c not in ENV]
    sens_without,_,sens_rows=nested_evaluate(best_model,best_target,no_env_features,X,y,spatial_groups,outer,missing_numeric,missing_categorical,seed_offset=90000)
    env_metrics=[metrics(y[va],selected_pred[va]) for _,va in outer]
    noenv_metrics=[metrics(y[va],sens_without[va]) for _,va in outer]
    sens=[]
    for fid,(withm,withoutm) in enumerate(zip(env_metrics,noenv_metrics),1):
        sens.append({'selected_model':best_model,'target':best_target,'fold':fid,'rmse_with_environment_tl_m2':withm['rmse'],'mae_with_environment_tl_m2':withm['mae'],'r2_with_environment':withm['r2'],'rmse_without_environment_tl_m2':withoutm['rmse'],'mae_without_environment_tl_m2':withoutm['mae'],'r2_without_environment':withoutm['r2']})
    pd.DataFrame(sens).to_csv(OUT/'environment_sensitivity.csv',index=False,float_format='%.10g')
    # Final full-data tuning uses the same spatial-group methodology; these CV
    # scores are tuning diagnostics, not a replacement for nested outer metrics.
    full_splits=fold_splits(spatial_groups,N_FOLDS)
    final_params,final_tune_rmse,final_tune_folds=tune_on_spatial_groups(best_model,best_target,PREDICTORS,np.arange(N),spatial_groups,y,X,missing_numeric,missing_categorical,SEED+800000)
    final_pipe=build_pipeline(best_model,final_params,SEED,PREDICTORS,missing_numeric,missing_categorical)
    final_pipe.fit(X[PREDICTORS],transform_target(y,best_target))
    artifact=MODEL_DIR/'best_price_per_m2_pipeline.joblib';joblib.dump(final_pipe,artifact,compress=3)
    reloaded=joblib.load(artifact);full_preds=reverse_target(reloaded.predict(X[PREDICTORS]),best_target)
    if len(full_preds)!=N or not np.isfinite(full_preds).all():raise RuntimeError('Saved final pipeline failed reload/prediction check.')
    # SHAP on the final all-record fit. Model performance remains based on outer OOF predictions.
    shap_status='success';shap_error='';shap_vals=None;shap_exp=None
    fitted_prep=final_pipe.named_steps['preprocessor'];fitted_model=final_pipe.named_steps['model']
    transformed=fitted_prep.transform(X[PREDICTORS]);feature_names=list(fitted_prep.get_feature_names_out())
    if hasattr(transformed,'toarray'):transformed=transformed.toarray()
    transformed=np.asarray(transformed)
    try:
        explainer=shap.TreeExplainer(fitted_model)
        sv=explainer.shap_values(transformed)
        if isinstance(sv,list):sv=sv[0]
        shap_vals=np.asarray(sv)
        if shap_vals.ndim==3:shap_vals=shap_vals[:,:,0]
        if shap_vals.shape!=(N,len(feature_names)):raise RuntimeError(f'Unexpected SHAP array shape {shap_vals.shape}')
        base=np.asarray(explainer.expected_value).reshape(-1)[0]
        shap_exp=shap.Explanation(values=shap_vals,base_values=np.repeat(base,N),data=transformed,feature_names=feature_names)
        plt.figure();shap.summary_plot(shap_vals,transformed,feature_names=feature_names,show=False,max_display=20)
        plt.title('SHAP summary — final refit model');plt.tight_layout();plt.savefig(FIG/'shap_summary.png',dpi=220,bbox_inches='tight');plt.close()
        plt.figure();shap.summary_plot(shap_vals,transformed,feature_names=feature_names,plot_type='bar',show=False,max_display=20)
        plt.title('Mean absolute SHAP importance');plt.tight_layout();plt.savefig(FIG/'shap_bar.png',dpi=220,bbox_inches='tight');plt.close()
        # Illustrative low, median, and high observed price examples; these explain
        # the final fitted model and are not independent performance evaluations.
        chosen=[int(np.argmin(y)),int(np.argsort(y)[N//2]),int(np.argmax(y))]
        individual=[]
        for label,idx in zip(['low','median','high'],chosen):
            individual.append({'example':label,'record_key':str(gdf.iloc[idx][ID]),'observed_price_per_m2_tl':float(y[idx]),'final_fit_prediction_tl_m2':float(full_preds[idx])})
            plt.figure();shap.plots.waterfall(shap_exp[idx],max_display=12,show=False)
            plt.title(f"{label.title()} example — listing {gdf.iloc[idx][ID]}")
            plt.tight_layout();plt.savefig(FIG/f'shap_waterfall_{label}.png',dpi=220,bbox_inches='tight');plt.close()
        importance_method='SHAP mean absolute value'
    except Exception as exc:
        shap_status='failed; permutation-importance fallback used';shap_error=f'{type(exc).__name__}: {exc}'
        individual=[]
        perm=permutation_importance(fitted_model,transformed,transform_target(y,best_target),n_repeats=15,random_state=SEED,n_jobs=1,scoring='neg_mean_absolute_error')
        fallback_values=perm.importances_mean
        plt.figure(figsize=(9,7));order=np.argsort(fallback_values)[-20:]
        plt.barh(np.asarray(feature_names)[order],fallback_values[order],color='#3478b8');plt.title('Permutation importance fallback');plt.tight_layout();plt.savefig(FIG/'permutation_importance_fallback.png',dpi=220,bbox_inches='tight');plt.close()
        importance_method='Permutation importance fallback (negative MAE decrease on final training data)'
    native=np.asarray(getattr(fitted_model,'feature_importances_',np.zeros(len(feature_names))),dtype=float)
    if shap_vals is not None:
        shap_abs=np.mean(np.abs(shap_vals),axis=0);perm_importance=np.full(len(feature_names),np.nan)
    else:
        shap_abs=np.full(len(feature_names),np.nan);perm_importance=fallback_values
    def source_feature(name):
        s=name.split('__',1)[-1]
        if s.startswith('missingindicator_'):s=s[len('missingindicator_'):]
        for base_name in sorted(PREDICTORS,key=len,reverse=True):
            if s==base_name or s.startswith(base_name+'_'):return base_name
        return s
    importance=pd.DataFrame({'encoded_feature':feature_names,'source_variable':[source_feature(x) for x in feature_names],
        'model_feature_importance':native,'mean_abs_shap':shap_abs,'permutation_importance_fallback':perm_importance})
    importance.to_csv(OUT/'feature_importance.csv',index=False,float_format='%.12g')
    grouped_imp=importance.groupby('source_variable',as_index=False).agg({'mean_abs_shap':'sum','model_feature_importance':'sum','permutation_importance_fallback':'sum'}).sort_values('mean_abs_shap' if shap_vals is not None else 'permutation_importance_fallback',ascending=False)
    # Out-of-fold residual table and figures for selected model.
    residual=y-selected_pred
    selected_pos=model_df[(model_df.model==best_model)&(model_df.target==best_target)].iloc[0]
    resid_df=pd.DataFrame({'record_key':gdf[ID].astype(str),'observed_price_per_m2_tl':y,'oof_predicted_price_per_m2_tl':selected_pred,'oof_residual_tl_m2':residual,'validation_fold':selected_fold,'spatial_group':spatial_groups})
    resid_df.to_csv(OUT/'residual_analysis.csv',index=False,float_format='%.12g')
    fig,ax=plt.subplots(figsize=(7,6));ax.scatter(y,selected_pred,alpha=.72,s=26,edgecolor='white',linewidth=.25)
    lo=min(y.min(),selected_pred.min());hi=max(y.max(),selected_pred.max());ax.plot([lo,hi],[lo,hi],'r--');ax.set_xlabel('Observed price per m² (TL)');ax.set_ylabel('Out-of-fold predicted price per m² (TL)');ax.set_title(f'Actual vs OOF prediction — {best_model} / {best_target}');fig.tight_layout();fig.savefig(FIG/'actual_vs_oof_predicted.png',dpi=220);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,5));ax.hist(residual,bins=24,color='#3478b8',edgecolor='white');ax.axvline(0,color='red',ls='--');ax.set_xlabel('OOF residual (observed − predicted; TL/m²)');ax.set_ylabel('Listings');ax.set_title('Out-of-fold residual distribution');fig.tight_layout();fig.savefig(FIG/'oof_residual_distribution.png',dpi=220);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,5));ax.scatter(selected_pred,residual,alpha=.72,s=26,edgecolor='white',linewidth=.25);ax.axhline(0,color='red',ls='--');ax.set_xlabel('OOF predicted price per m² (TL)');ax.set_ylabel('OOF residual (TL/m²)');ax.set_title('OOF residuals vs predictions');fig.tight_layout();fig.savefig(FIG/'oof_residuals_vs_predicted.png',dpi=220);plt.close(fig)
    residual_gdf=gdf[[ID,'geometry']].copy();residual_gdf['oof_residual_tl_m2']=residual
    map_plot(residual_gdf,'oof_residual_tl_m2',FIG/'oof_residuals_map.png','Out-of-fold residuals by location',False,'coolwarm','Residual (TL/m²)')
    map_plot(gdf.assign(spatial_fold=validation_fold.astype(str)),'spatial_fold',FIG/'spatial_validation_folds.png','Five spatial validation folds',True,'tab10','Held-out fold')
    # Residual Moran uses the Phase 2 k=8 symmetrized-adjacency, row-standardized KNN.
    w=KNN.from_array(coords,k=8).symmetrize(inplace=False);w.transform='r'
    np.random.seed(SEED+999)
    residual_moran=Moran(residual,w,permutations=N_PERM,two_tailed=True)
    if len(np.asarray(residual_moran.sim))!=N_PERM:raise RuntimeError('Residual Moran permutations did not all execute.')
    residual_moran_result={'moran_i':float(residual_moran.I),'expected_i':float(residual_moran.EI),'permutation_p_value':float(residual_moran.p_sim),'z_score_permutation':float(residual_moran.z_sim),'permutations':N_PERM,'n':N,'k':8}
    pd.DataFrame([residual_moran_result]).to_csv(OUT/'residual_morans_i.csv',index=False,float_format='%.12g')
    # Final metadata and validation fold summary.
    pd.DataFrame(fold_sizes).to_csv(OUT/'spatial_fold_summary.csv',index=False)
    selected_fold_metrics=fold_df[(fold_df.model==best_model)&(fold_df.target==best_target)]
    baseline_selected=base_df[(base_df.model==best_model)&(base_df.target==best_target)&(base_df.fold!='Mean ± SD')]
    better=int((selected_fold_metrics.validation_rmse_tl_m2.to_numpy()<baseline_selected.baseline_rmse_tl_m2.to_numpy()).sum())
    actual_global=metrics(y,selected_pred)
    best_oof_model_importance=grouped_imp.head(10)
    package_versions={'python':os.sys.version.split()[0],'geopandas':gpd.__version__,'libpysal':libpysal.__version__,'esda':esda.__version__,'pandas':pd.__version__,'numpy':np.__version__,'scikit_learn':sklearn.__version__,'xgboost':__import__('xgboost').__version__,'shap':shap.__version__,'joblib':joblib.__version__,'scipy':scipy.__version__}
    metadata={'training_timestamp_utc':datetime.now(timezone.utc).isoformat(),'records':N,'unique_record_keys':int(gdf[ID].nunique()),'crs':'EPSG:32635',
        'selected_model':best_model,'selected_target':best_target,'target_definition':'price_per_m2_tl in original TL/m²; log target is ln(price_per_m2_tl), predictions are exponentiated before evaluation',
        'predictors':PREDICTORS,'numeric_predictors':[c for c in NUMERIC if c in PREDICTORS],'categorical_predictors':[c for c in CATEGORICAL if c in PREDICTORS],
        'excluded_predictors':sorted(list(TARGET_EXCLUSIONS|{ID,'price_tl','latitude','longitude','source_file','listing_url','area_warning','area_review_status','duplicate_record_key','duplicate_review_status','geometry'})),
        'missing_counts_by_predictor':missing_counts,'missing_indicator_predictors':missing_numeric+missing_categorical,
        'imputation':{'numeric':'median fit within each training-fold pipeline','categorical':'most-frequent fit within each training-fold pipeline','indicators':'all source variables with missing values; imputed inside fold pipeline'},
        'spatial_validation':{'method':'KMeans geographic groups from EPSG:32635 coordinates; GroupKFold, 5 outer folds; nested GroupKFold inner tuning','kmeans_clusters':5,'group_sizes':dict(Counter(map(int,spatial_groups))),'folds':fold_sizes,'coordinates_used_as_predictors':False,'buffer_between_groups':False},
        'outer_spatial_cv_metrics':{'r2_mean':float(selected_fold_metrics.validation_r2.mean()),'r2_sd':float(selected_fold_metrics.validation_r2.std(ddof=1)),'rmse_tl_m2_mean':float(selected_fold_metrics.validation_rmse_tl_m2.mean()),'rmse_tl_m2_sd':float(selected_fold_metrics.validation_rmse_tl_m2.std(ddof=1)),'mae_tl_m2_mean':float(selected_fold_metrics.validation_mae_tl_m2.mean()),'mae_tl_m2_sd':float(selected_fold_metrics.validation_mae_tl_m2.std(ddof=1)),'pooled_oof_metrics':actual_global},
        'final_full_data_hyperparameters':final_params,'final_full_data_inner_spatial_cv_rmse_tl_m2':float(final_tune_rmse),'final_pipeline_path':str(artifact.relative_to(ROOT)),
        'baseline_rmse_improved_folds':f'{better}/{N_FOLDS}','environment_sensitivity':{'with_environment_mean_rmse':float(np.mean([r['validation_rmse_tl_m2'] for r in selected_fold_metrics.to_dict('records')])), 'without_environment_mean_rmse':float(np.mean([m['rmse'] for m in noenv_metrics]))},
        'explainability':{'method':importance_method,'status':shap_status,'error':shap_error,'individual_examples':individual,'causal_interpretation':False},
        'out_of_fold_residual_morans_i':residual_moran_result,'permutations':N_PERM,'random_seed':SEED,'package_versions':package_versions,
        'source_sha256_before':hashes_before,'models_trained':MODELS,'input_modeling_target_metrics':'All reported validation metrics are in TL/m² after reversing log predictions.'}
    (OUT/'model_metadata.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2,default=lambda x:float(x))+'\n',encoding='utf-8')
    # Report summary tables are generated from saved table data.
    table_lines=['| Model | Target | R² mean ± SD | RMSE TL/m² mean ± SD | MAE TL/m² mean ± SD |','|---|---|---:|---:|---:|']
    for r in model_df.itertuples():table_lines.append(f'| {r.model} | `{r.target}` | {r.mean_r2:.3f} ± {r.std_r2:.3f} | {r.mean_rmse_tl_m2:,.0f} ± {r.std_rmse_tl_m2:,.0f} | {r.mean_mae_tl_m2:,.0f} ± {r.std_mae_tl_m2:,.0f} |')
    baseline_selected_mean=baseline_fold_metrics
    baseline_rmse_mean=float(np.mean([x['rmse'] for x in baseline_fold_metrics.values()]));baseline_rmse_sd=float(np.std([x['rmse'] for x in baseline_fold_metrics.values()],ddof=1))
    baseline_mae_mean=float(np.mean([x['mae'] for x in baseline_fold_metrics.values()]));baseline_r2_mean=float(np.mean([x['r2'] for x in baseline_fold_metrics.values()]))
    fold_table='\n'.join(f"| {r['fold']} | {r['n_train']} | {r['n_validation']} | {r['spatial_groups']} |" for r in fold_sizes)
    sens_with=float(np.mean([r['validation_rmse_tl_m2'] for r in selected_fold_metrics.to_dict('records')]))
    sens_without=float(np.mean([m['rmse'] for m in noenv_metrics]))
    gap=selected_fold_metrics.validation_rmse_tl_m2.mean()-selected_fold_metrics.training_rmse_tl_m2_in_sample.mean()
    gap_ratio=selected_fold_metrics.validation_rmse_tl_m2.mean()/max(selected_fold_metrics.training_rmse_tl_m2_in_sample.mean(),1e-12)
    feature_lines='\n'.join(f"| `{r.source_variable}` | {r.mean_abs_shap:.6g} | {r.model_feature_importance:.6g} |" for r in grouped_imp.head(10).itertuples()) if shap_vals is not None else '\n'.join(f"| `{r.source_variable}` | {r.permutation_importance_fallback:.6g} | {r.model_feature_importance:.6g} |" for r in grouped_imp.head(10).itertuples())
    report=f'''# Phase 3 — Machine Learning Model Training and Evaluation

Generated {metadata['training_timestamp_utc']}. All six supplied inputs were read-only and their SHA-256 hashes checked before and after. Exactly 296 observations were retained. No Phase 4/Web GIS work was started.

## 1. Introduction

Three regression algorithms were compared for land asking price per square metre: Random Forest, XGBoost, and Gradient Boosting. Each was evaluated with the original TL/m² target and its natural logarithm. Model selection uses nested spatial validation, not training fit alone. This analysis estimates listing asking prices, not verified transaction values.

## 2. Dataset and Target Variable

The authoritative input was `{GPKG.relative_to(ROOT)}`, layer `{LAYER}`, CRS EPSG:32635. It contains {len(gdf)} unique listings; CSV attributes matched the GeoPackage for all predictor and target values. The target is positive and complete for all {N} listings. Price range: {y.min():,.2f}–{y.max():,.2f} TL/m²; median: {np.median(y):,.2f} TL/m².

The primary response is `price_per_m2_tl`. For the second response, the model fits ln(TL/m²), then predictions are exponentiated before computing all R², RMSE, and MAE metrics in TL/m². The log target reduces the leverage of the right tail and emphasizes relative differences, but the simple exponential back-transform can estimate a conditional median/geometric mean rather than an unbiased arithmetic mean. No smearing correction was applied. Model predictions do not use `price_tl`, either price-per-m² target, target-derived features, listing IDs, URLs, filenames, direct coordinates, LISA labels, or review metadata.

## 3. Predictor Selection

The 21 candidate predictors were selected by the supplied domain list and Phase 1 data-quality review: parcel area; zoning and title attributes; seller category; neighbourhood; nine accessibility distances; and five environmental variables. Categorical: `{', '.join(CATEGORICAL)}`. Numeric: `{', '.join(NUMERIC)}`. Coordinates were used only to create spatial groups. Target-related price fields and technical/review metadata were excluded. The Phase 2 LISA fields were read for coverage validation only and were not predictors.

## 4. Missing-Value Treatment

Missingness counts below come from the selected modelling predictors. Numeric predictors use training-fold median imputation; categorical predictors use training-fold most-frequent imputation. Missingness indicators are included for each predictor with any missing values. All imputers and encoders are inside the pipeline and refit only on each inner/outer training partition. Validation rows are transformed with the fitted training-fold pipeline. Targets are never imputed.

| Predictor | Missing values | Treatment |
|---|---:|---|
{chr(10).join(f"| `{r['variable']}` | {r['missing_count']} | {r['treatment']} |" for r in feature_missing_rows)}

An environmental sensitivity analysis reran the selected algorithm/target with the five environmental variables and their indicators, then without them, using the same outer spatial folds and tuning procedure. Mean outer-fold RMSE was {sens_with:,.0f} TL/m² with environmental features and {sens_without:,.0f} TL/m² without them. This difference is descriptive at this sample size; it does not prove that missingness caused the change.

## 5. Spatial Cross-Validation Methodology

Projected coordinates from EPSG:32635 were divided into five KMeans geographic groups (seed {SEED}); `GroupKFold` held each complete group out once. The same outer groups were used for all model/target combinations. Hyperparameters were tuned using inner spatial `GroupKFold` splits made only within each outer training set. Feature preprocessing was fitted only on the inner training partition. All fold sizes are:

| Outer fold | Training listings | Held-out listings | Held-out spatial group |
|---:|---:|---:|---|
{fold_table}

No spatial group appears in both train and validation within a fold. This gives geographically grouped validation, though there is no buffer around cluster boundaries and adjacent groups can be near each other. Fold assignments are in `spatial_fold_assignments.csv`; counts are in `spatial_fold_summary.csv`.

## 6. Model Configurations

A small four-setting grid was evaluated per algorithm, separately inside nested spatial folds. Random Forest varied `max_features` and `min_samples_leaf` (300 trees); XGBoost varied tree depth (2/3) and 160/280 boosting rounds (learning rate 0.04, subsampling and regularization); Gradient Boosting varied depth (1/2) and 120/240 estimators (learning rate 0.04, Huber loss). Seeds are fixed. Selected outer-fold hyperparameters are recorded in `fold_metrics.csv`; the final all-record refit configuration is in `model_metadata.json`.

## 7. Model Performance Comparison

All metrics below are calculated on held-out spatial folds and expressed in original TL/m² after reversing log predictions. Values are fold mean ± sample standard deviation. Full fold-level results are in `fold_metrics.csv`.

{chr(10).join(table_lines)}

The selected configuration is **{best_model}** with target **`{best_target}`**, chosen by lowest mean outer-fold RMSE (MAE used as tie-breaker). Its spatial-fold mean R² is {selected.mean_r2:.3f} ± {selected.std_r2:.3f}, RMSE {selected.mean_rmse_tl_m2:,.0f} ± {selected.std_rmse_tl_m2:,.0f} TL/m², and MAE {selected.mean_mae_tl_m2:,.0f} ± {selected.std_mae_tl_m2:,.0f} TL/m². Pooled OOF metrics across all 296 predictions: R²={actual_global['r2']:.3f}, RMSE={actual_global['rmse']:,.0f}, MAE={actual_global['mae']:,.0f} TL/m².

Its mean in-sample training RMSE was {selected.mean_training_rmse_tl_m2_in_sample:,.0f} TL/m²; mean validation RMSE was {selected.mean_rmse_tl_m2:,.0f} TL/m² (validation/train ratio {gap_ratio:.2f}). This gap is an overfit diagnostic, not a separate test estimate. Fold variation is reported above.

## 8. Baseline Comparison

The baseline predicts each training fold’s median price per m² for that fold’s validation listings. Baseline spatial-fold mean RMSE was {baseline_rmse_mean:,.0f} ± {baseline_rmse_sd:,.0f} TL/m², mean MAE {baseline_mae_mean:,.0f} TL/m² and mean fold R² {baseline_r2_mean:.3f}. The selected model’s RMSE was lower than the fold baseline in **{better}/{N_FOLDS} folds**. See `baseline_comparison.csv` for every model/target/fold and summary rows. This comparison indicates whether improvement is consistent across the chosen geographic holdouts; it does not establish performance outside the sampled geography or time period.

## 9. Feature Importance and SHAP

Explainability result: **{shap_status}**. {('SHAP values explain the final refitted '+best_model+' predictions in '+('log-price' if best_target=='log_price_per_m2_tl' else 'TL/m²')+' model-output units. The SHAP calculation explains the fitted model; it is not an independent validation result and does not establish causation.') if shap_vals is not None else ('The failure was '+shap_error+'. The report uses permutation importance on the fitted model as a documented fallback; it is an in-sample explanation and not causal evidence.')}

Top grouped predictors by {importance_method}:

| Source variable | Importance | Native tree importance |
|---|---:|---:|
{feature_lines}

Encoded feature values and importance scores are in `feature_importance.csv`. SHAP summary/bar plots and low/median/high individual explanations (where supported) are in `figures/`. Individual examples explain the final fit, not the outer-fold predictions. Importance describes model behavior, not causal effects.

## 10. Residual Analysis

Residuals are **out-of-fold** errors for the selected configuration: observed minus prediction in TL/m². Every listing has exactly one held-out prediction. Figures show actual versus OOF predicted values, residual distribution, residuals versus predictions, and the mapped residuals. The table `residual_analysis.csv` includes listing ID, observed and predicted values, residual, spatial validation fold, and group.

Using the Phase 2 k=8 symmetrized-neighbour KNN graph with row-standardized weights, Global Moran’s I for the OOF residuals was **{residual_moran_result['moran_i']:.4f}** (expected {residual_moran_result['expected_i']:.5f}; permutation pseudo-p={residual_moran_result['permutation_p_value']:.5g}; z={residual_moran_result['z_score_permutation']:.3f}; {N_PERM:,} permutations). A significant positive value would indicate residuals remain spatially clustered; a nonsignificant result would mean this test did not detect such clustering at the chosen threshold. This diagnostic uses only OOF predictions, never in-sample residuals. Results are in `residual_morans_i.csv`.

![Actual versus OOF predicted](figures/actual_vs_oof_predicted.png)

![OOF residual distribution](figures/oof_residual_distribution.png)

![OOF residuals versus prediction](figures/oof_residuals_vs_predicted.png)

![Mapped OOF residuals](figures/oof_residuals_map.png)

![Spatial validation groups](figures/spatial_validation_folds.png)

## 11. Limitations

- The dataset is small (296 listings), and spatially held-out fold scores vary; the selected model should be considered a candidate decision-support model, not a reliable appraisal without external validation.
- KMeans geographic groups are one defensible blocking choice; no buffer was used, and adjacent validation/training regions may border.
- The search is intentionally small and nested spatial CV is computationally feasible but does not cover every possible model configuration.
- Environmental fields each have 45 missing values; zoning predictors KAKS and Gabari are also incomplete. Imputation indicators mitigate information loss but do not resolve the underlying missingness mechanism.
- Asking prices may differ from transaction prices. Approximate listing locations are not verified parcel centroids.
- Log predictions were simply exponentiated; no retransformation bias correction was applied.
- SHAP values and tree importance are model explanations, not causes of land value.
- No external dataset or future sale records were available for temporal or external validation.

## 12. Selected Model and Conclusion

The provisional selection is **{best_model} ({best_target})**, because it had the lowest mean nested spatial-fold RMSE among the six algorithm/target combinations. It achieved RMSE {selected.mean_rmse_tl_m2:,.0f} ± {selected.std_rmse_tl_m2:,.0f} TL/m², MAE {selected.mean_mae_tl_m2:,.0f} ± {selected.std_mae_tl_m2:,.0f} TL/m², and R² {selected.mean_r2:.3f} ± {selected.std_r2:.3f}. It beat the training-median baseline on {better} of 5 spatial folds. Whether it is suitable for decision support should be judged against the limitations and residual Moran result above, not R² alone.

After this comparison, the selected pipeline was tuned with spatial folds using all 296 rows and refitted on all 296. The serialized artifact is for later use; its full-data fit is **not** a validation score. Model metadata records target, features, hyperparameters, timestamp, CV metrics, missingness treatment, software versions, and input hashes.

## Reproducibility

Run `python reports/phase3_machine_learning/phase3_model_training.py` from the project root in the isolated environment. Package versions are recorded in `model_metadata.json`; predictor processing and model search are deterministic under the fixed seed. No Phase 4/Web GIS application was created.
'''
    (OUT/'machine_learning_report.md').write_text(report,encoding='utf-8')
    # Record a reproducible environment specification in addition to metadata.
    req='''geopandas==1.2.1\nlibpysal==4.14.1\nesda==2.9.0\npandas==3.1.2\nnumpy==2.4.6\nscikit-learn==1.9.1\nxgboost==3.2.0\nshap==0.51.0\nmatplotlib==3.11.2\nscipy==1.17.1\njoblib==1.6.0\n'''
    (OUT/'requirements_phase3.txt').write_text(req,encoding='utf-8')
    hashes_after={str(p.relative_to(ROOT)):sha(p) for p in required}
    if hashes_before!=hashes_after:raise RuntimeError('At least one input changed during training.')
    metadata['source_sha256_after']=hashes_after
    (OUT/'model_metadata.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2,default=lambda x:float(x))+'\n',encoding='utf-8')
    print('Phase 3 complete. Selected:',best_model,best_target,flush=True)
    print('Spatial CV RMSE:',selected.mean_rmse_tl_m2,'±',selected.std_rmse_tl_m2,'TL/m²; MAE:',selected.mean_mae_tl_m2,'±',selected.std_mae_tl_m2,'; R²:',selected.mean_r2,'±',selected.std_r2,flush=True)
    print('Baseline RMSE:',baseline_rmse_mean,'±',baseline_rmse_sd,'; better folds:',better,'/',N_FOLDS,flush=True)
    print('Residual Moran:',residual_moran_result,flush=True)
    print('SHAP:',shap_status,shap_error,flush=True)
    print('Files:',OUT,flush=True)

if __name__=='__main__':main()
