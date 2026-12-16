#!/usr/bin/env python3
"""Reproducible Phase 2 spatial autocorrelation analysis for Silivri land listings.

Reads the ML-ready GeoPackage and supporting CSV/docs without modifying them.
Writes results only under reports/phase2_spatial_analysis/.
"""
from __future__ import annotations
from pathlib import Path
import hashlib, json, math, platform, warnings
from collections import Counter
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from libpysal.weights import KNN
from esda import Moran, Moran_Local
from scipy.stats import skew

ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/'data'/'processed'
GPKG=DATA/'silivri_land_listings_public.gpkg'
CSV=DATA/'silivri_land_listings_public.csv'
DICT=DATA/'public_data_dictionary.md'
PHASE1=ROOT/'reports'/'phase1_dataset_profiling'/'data_profile_report.md'
OUT=Path(__file__).resolve().parent
FIG=OUT/'figures'
LAYER='value_points_accessibility_final'
N_EXPECTED=296
K_VALUES=(6,8,10)
PERMUTATIONS=9999
ALPHA=.05
SEED=20261215
ID='record_key'
PRICE='price_per_m2_tl'
DISTANCE_TO_KM={}
CLUSTER_COLORS={'High-High':'#d73027','Low-Low':'#4575b4','High-Low':'#fdae61','Low-High':'#abd9e9','Not significant':'#bdbdbd'}


def sha256(path:Path)->str:
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def fmt(x,d=4):
    if x is None or not np.isfinite(x):return '—'
    return f'{x:,.{d}f}'

def bh_adjust(pvalues):
    """Benjamini-Hochberg adjusted p-values, preserving original ordering."""
    p=np.asarray(pvalues,dtype=float); n=len(p); order=np.argsort(p); ranked=p[order]
    adj=np.minimum.accumulate((ranked*n/np.arange(1,n+1))[::-1])[::-1]
    out=np.empty(n);out[order]=np.clip(adj,0,1)
    return out

def graph_components(w):
    unseen=set(w.id_order); comps=[]
    while unseen:
        seed=unseen.pop(); stack=[seed]; comp={seed}
        while stack:
            i=stack.pop()
            for j in w.neighbors[i]:
                if j in unseen:unseen.remove(j);comp.add(j);stack.append(j)
        comps.append(comp)
    return len(comps),sorted([len(c) for c in comps],reverse=True)

def weights_for(coords,k):
    # Symmetrize the k-nearest-neighbour topology by taking the union of directed links.
    # Row-standardization then gives each row sum one; numeric edge weights can differ
    # in the two directions when node degrees differ, while adjacency remains symmetric.
    w=KNN.from_array(coords,k=k)
    w=w.symmetrize(inplace=False)
    adjacency={i:set(ns) for i,ns in w.neighbors.items()}
    asym=[(i,j) for i,ns in adjacency.items() for j in ns if i not in adjacency[j]]
    if asym:raise RuntimeError(f'Weights graph is not symmetric: {asym[:3]}')
    deg={i:len(ns) for i,ns in adjacency.items()}
    if any(d==0 for d in deg.values()):raise RuntimeError('At least one observation is an island.')
    w.transform='r'
    row_sums={i:sum(w.weights[i]) for i in w.id_order}
    if any(abs(v-1)>1e-12 for v in row_sums.values()):raise RuntimeError('Row standardization failed.')
    ncomp,component_sizes=graph_components(w)
    return w,{'k_requested':k,'observations':w.n,'symmetric_neighbor_links':True,'row_standardized':True,
      'row_sum_min':min(row_sums.values()),'row_sum_max':max(row_sums.values()),'directed_knn_edges':k*w.n,
      'symmetrized_undirected_edges':sum(deg.values())//2,'neighbor_count_min':min(deg.values()),
      'neighbor_count_mean':float(np.mean(list(deg.values()))),'neighbor_count_max':max(deg.values()),
      'islands':len(w.islands),'component_count':ncomp,'component_sizes':component_sizes,
      'numeric_weights_symmetric_after_row_standardization':False if len(set(deg.values()))>1 else True}

def save_map(gdf,values,path,title,categorical=False,legend_title='',note=''):
    fig,ax=plt.subplots(figsize=(10,9))
    if categorical:
        categories=set(np.asarray(values).tolist())
        if categories.issubset({'Significant','Not significant'}):
            cmap={'Significant':'#d73027','Not significant':'#bdbdbd'}
        else:
            cmap=CLUSTER_COLORS
        for cat in cmap:
            subset=gdf.loc[np.asarray(values)==cat]
            if len(subset):subset.plot(ax=ax,color=cmap[cat],markersize=34,edgecolor='white',linewidth=.25,label=cat,zorder=3)
        present=[cat for cat in cmap if cat in categories]
        handles=[Line2D([0],[0],marker='o',color='w',markerfacecolor=cmap[k],markeredgecolor='white',markersize=8,label=k) for k in present]
        ax.legend(handles=handles,title=legend_title or 'LISA category',loc='best',frameon=True)
    elif legend_title=='Listing points':
        gdf.plot(ax=ax,color='#3478b8',markersize=30,edgecolor='white',linewidth=.2,zorder=3)
        ax.legend(handles=[Line2D([0],[0],marker='o',color='w',markerfacecolor='#3478b8',markeredgecolor='white',markersize=8,label='Listing point')],loc='best')
    else:
        gdf.assign(_value=np.asarray(values)).plot(column='_value',ax=ax,cmap='viridis',markersize=35,legend=True,
            legend_kwds={'label':legend_title,'shrink':.72},edgecolor='white',linewidth=.2,zorder=3)
    ax.set_title(title,fontsize=15,pad=16)
    ax.set_xlabel('Easting (m) — EPSG:32635');ax.set_ylabel('Northing (m) — EPSG:32635');ax.set_aspect('equal',adjustable='datalim');ax.grid(alpha=.2)
    # North arrow.
    ax.annotate('N',xy=(.94,.93),xytext=(.94,.84),xycoords='axes fraction',textcoords='axes fraction',
                arrowprops={'facecolor':'black','width':2,'headwidth':9},ha='center',va='center',fontsize=11,fontweight='bold')
    # Scale bar based on projected map width.
    xmin,xmax=ax.get_xlim();ymin,ymax=ax.get_ylim();bar=max(1000,round((xmax-xmin)/5/1000)*1000)
    bx=xmin+(xmax-xmin)*.07;by=ymin+(ymax-ymin)*.07
    ax.plot([bx,bx+bar],[by,by],color='black',linewidth=3,solid_capstyle='butt')
    ax.text(bx+bar/2,by+(ymax-ymin)*.012,f'{bar/1000:g} km',ha='center',va='bottom',fontsize=9)
    fig.text(.5,.015,note or 'Source: ML-ready listing points. Listing coordinates may be approximate and are not verified parcel centroids.',ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.04,1,1));fig.savefig(path,dpi=220,bbox_inches='tight');plt.close(fig)

def main():
    for p in [GPKG,CSV,DICT,PHASE1]:
        if not p.is_file():raise SystemExit(f'Required input missing: {p}')
    OUT.mkdir(parents=True,exist_ok=True);FIG.mkdir(parents=True,exist_ok=True)
    inputs=[GPKG,CSV,DICT,PHASE1];before={str(p.relative_to(ROOT)):sha256(p) for p in inputs}
    gdf=gpd.read_file(GPKG,layer=LAYER)
    tab=pd.read_csv(CSV,dtype={ID:'string'})
    if len(gdf)!=N_EXPECTED or len(tab)!=N_EXPECTED:raise SystemExit(f'Expected 296 rows in both inputs; got GeoPackage={len(gdf)}, CSV={len(tab)}.')
    if gdf[ID].isna().any() or tab[ID].isna().any():raise SystemExit('Missing record_key values found.')
    gdf[ID]=gdf[ID].astype('string');tab[ID]=tab[ID].astype('string')
    if gdf[ID].duplicated().any() or tab[ID].duplicated().any():raise SystemExit('Duplicate listing IDs found.')
    if set(gdf[ID])!=set(tab[ID]):raise SystemExit('CSV and authoritative GeoPackage listing IDs do not match.')
    if gdf.crs is None or gdf.crs.to_epsg()!=32635:raise SystemExit(f'Expected EPSG:32635, got {gdf.crs}.')
    gdf=gdf.sort_values(ID).reset_index(drop=True);tab=tab.set_index(ID).loc[gdf[ID].tolist()].reset_index()
    for col in [PRICE,'area_m2','price_tl']:
        if col not in gdf.columns or col not in tab.columns:raise SystemExit(f'Missing required attribute {col}.')
        if not np.allclose(gdf[col].to_numpy(float),tab[col].to_numpy(float),rtol=1e-12,atol=1e-12,equal_nan=True):
            raise SystemExit(f'{col} in CSV does not match the GeoPackage.')
    y=gdf[PRICE].to_numpy(float)
    if not np.isfinite(y).all() or (y<=0).any():raise SystemExit('price_per_m2_tl must be complete, finite, and positive for all records.')
    logy=np.log(y)
    if not gdf.geometry.notna().all() or gdf.geometry.is_empty.any() or not gdf.geometry.is_valid.all():raise SystemExit('Null, empty, or invalid geometry found.')
    coords=np.column_stack([gdf.geometry.x.to_numpy(),gdf.geometry.y.to_numpy()])
    if not np.isfinite(coords).all():raise SystemExit('Non-finite projected coordinates found.')
    record_keys=gdf[ID].astype(str).tolist();n=len(gdf)
    results=[];weight_summaries={};primary_w=None
    for k in K_VALUES:
        w,ws=weights_for(coords,k);weight_summaries[k]=ws
        if k==8:primary_w=w
        for variable,arr,label,seedoffset in [('price_per_m2_tl',y,'Original price per m²',0),('log_price_per_m2_tl',logy,'Natural log of price per m²',100)]:
            np.random.seed(SEED+seedoffset+k)
            moran=Moran(arr,w,permutations=PERMUTATIONS,two_tailed=True)
            if len(np.asarray(moran.sim))!=PERMUTATIONS:raise RuntimeError('Global Moran permutations did not all execute.')
            results.append({'variable':variable,'description':label,'k':k,'moran_i':float(moran.I),
              'expected_i':float(moran.EI),'permutation_p_value':float(moran.p_sim),'permutations':PERMUTATIONS,
              'z_score_permutation':float(moran.z_sim),'permutation_mean':float(np.mean(moran.sim)),
              'permutation_sd':float(np.std(moran.sim,ddof=1)),'n':n,'symmetric_neighbor_links':True,
              'row_standardized':True,'islands':len(w.islands),'components':ws['component_count']})
    if primary_w is None:raise RuntimeError('Primary k=8 weights were not created.')
    lisa_frames=[];local_summary={}
    zarrays={'price_per_m2_tl':(y-y.mean())/y.std(ddof=0),'log_price_per_m2_tl':(logy-logy.mean())/logy.std(ddof=0)}
    for idx,(variable,arr) in enumerate([('price_per_m2_tl',y),('log_price_per_m2_tl',logy)]):
        lisa=Moran_Local(arr,primary_w,permutations=PERMUTATIONS,geoda_quads=False,n_jobs=1,keep_simulations=True,seed=SEED+idx)
        if lisa.sim is None or lisa.sim.shape[0]!=PERMUTATIONS:raise RuntimeError('Local Moran permutations did not all execute.')
        p=np.asarray(lisa.p_sim,dtype=float);adjusted=bh_adjust(p);z=zarrays[variable]
        lag=np.asarray(primary_w.sparse @ z).reshape(-1)
        cats=[];sig=[]
        for i in range(n):
            significant=adjusted[i]<=ALPHA
            sig.append('Significant (BH-FDR ≤ 0.05)' if significant else 'Not significant')
            if not significant:cats.append('Not significant')
            elif z[i]>=0 and lag[i]>=0:cats.append('High-High')
            elif z[i]<0 and lag[i]<0:cats.append('Low-Low')
            elif z[i]>=0 and lag[i]<0:cats.append('High-Low')
            else:cats.append('Low-High')
        frame=pd.DataFrame({'record_key':record_keys,'analysis_variable':variable,'price_per_m2_tl':y,
            'log_price_per_m2_tl':logy,'local_morans_i':np.asarray(lisa.Is,dtype=float),
            'permutation_p_value':p,'adjusted_p_value':adjusted,'cluster_category':cats,'significance_status':sig,
            'standardized_value':z,'spatial_lag_standardized':lag})
        lisa_frames.append(frame)
        counts=Counter(cats)
        local_summary[variable]={'significant_fdr_0_05':int(sum(adjusted<=ALPHA)),
            'cluster_counts':dict(counts),'permutations':PERMUTATIONS,'fdr_method':'Benjamini-Hochberg','alpha':ALPHA,
            'minimum_p_value':float(p.min()),'minimum_adjusted_p_value':float(adjusted.min())}
        geog=gdf.copy();geog['_cluster']=cats;geog['_significance']=np.where(adjusted<=ALPHA,'Significant','Not significant')
        short='raw' if variable=='price_per_m2_tl' else 'log'
        save_map(geog,geog['_cluster'],FIG/f'lisa_clusters_{short}.png',f'Local Moran LISA clusters — {variable}',True,'Cluster (BH-FDR ≤ 0.05)')
        save_map(geog,geog['_significance'],FIG/f'lisa_significance_{short}.png',f'LISA significance — {variable}',True,'BH-FDR status')
    lisa_all=pd.concat(lisa_frames,ignore_index=True)
    lisa_all.to_csv(OUT/'lisa_results_public.csv',index=False,float_format='%.12g')
    global_df=pd.DataFrame(results)
    global_df.to_csv(OUT/'global_morans_results.csv',index=False,float_format='%.12g')
    # Spatial visualizations, all 296 points retained.
    save_map(gdf,np.ones(n),FIG/'all_296_listing_points.png','All 296 Silivri land listings',False,'Listing points')
    save_map(gdf,y,FIG/'price_per_m2_spatial_distribution.png','Asking price per m² — spatial distribution',False,'Price per m² (TL)')
    # Moran scatterplots for the primary k=8 weights.
    for variable,arr in [('price_per_m2_tl',y),('log_price_per_m2_tl',logy)]:
        z=zarrays[variable];lag=np.asarray(primary_w.sparse@z).reshape(-1)
        fig,ax=plt.subplots(figsize=(7,6));ax.scatter(z,lag,s=24,alpha=.7,c='#3478b8',edgecolor='white',linewidth=.3)
        coef=np.polyfit(z,lag,1);xx=np.linspace(z.min(),z.max(),100);ax.plot(xx,np.polyval(coef,xx),color='#b23b3b',lw=1.5)
        ax.axhline(0,color='gray',lw=.7);ax.axvline(0,color='gray',lw=.7);ax.set_xlabel('Standardized value');ax.set_ylabel('Spatial lag (row-standardized)');ax.set_title(f'Moran scatterplot — {variable}, symmetric KNN k=8')
        fig.tight_layout();fig.savefig(FIG/f'moran_scatter_{"raw" if variable==PRICE else "log"}.png',dpi=220);plt.close(fig)
    # Global Moran results formatted for report.
    global_lines=['| Variable | k | Moran’s I | Expected I | Permutation pseudo p | Permutations | Permutation z |','|---|---:|---:|---:|---:|---:|---:|']
    for r in results:global_lines.append(f"| `{r['variable']}` | {r['k']} | {r['moran_i']:.5f} | {r['expected_i']:.5f} | {r['permutation_p_value']:.5g} | {r['permutations']:,} | {r['z_score_permutation']:.3f} |")
    weight_lines=['| k | Directed KNN edges | Symmetrized undirected edges | Neighbours min / mean / max | Islands | Components | Row sums | Symmetric links |','|---:|---:|---:|---|---:|---:|---|---|']
    for k in K_VALUES:
        s=weight_summaries[k];weight_lines.append(f"| {k} | {s['directed_knn_edges']} | {s['symmetrized_undirected_edges']} | {s['neighbor_count_min']} / {s['neighbor_count_mean']:.2f} / {s['neighbor_count_max']} | {s['islands']} | {s['component_count']} ({', '.join(map(str,s['component_sizes']))}) | {s['row_sum_min']:.6f}–{s['row_sum_max']:.6f} | Yes, adjacency |")
    (OUT/'spatial_weights_summary.md').write_text(f'''# Spatial weights summary

- Coordinates are read from GeoPackage geometry in EPSG:32635 (metres).
- KNN is built from Euclidean projected coordinates for k=6, 8, and 10.
- For each k, the directed KNN neighbor links are symmetrized using the union of links before weights are row-standardized.
- Every observation has at least k neighbors before symmetrization; after symmetrization, degrees can exceed k. No islands remain, and every graph component is reported below.
- Row standardization gives every row sum 1. Because symmetrized node degrees can vary, numeric row-standardized weights need not be equal in both directions even though neighbor adjacency is symmetric. This is the conventional “symmetrize, then row-standardize” KNN specification; both properties are documented rather than conflated.
- Distances are computed in the projected CRS; no arbitrary distance cutoff is used.

{chr(10).join(weight_lines)}
''',encoding='utf-8')
    lisa_lines=[]
    for variable,summary in local_summary.items():
        lisa_lines.append(f"### `{variable}`\n\nFDR-significant locations: **{summary['significant_fdr_0_05']} / 296**. Cluster counts: "+', '.join(f'{k}: {v}' for k,v in sorted(summary['cluster_counts'].items()))+'.')
    graw=global_df[global_df.variable=='price_per_m2_tl'];glog=global_df[global_df.variable=='log_price_per_m2_tl']
    def interpretation(r):
        if r['permutation_p_value']>ALPHA:return 'not statistically significant at α=0.05'
        return 'positive spatial autocorrelation' if r['moran_i']>0 else 'negative spatial autocorrelation' if r['moran_i']<0 else 'near-zero spatial autocorrelation'
    all_geom_duplicate=int(gdf.geometry.duplicated().sum())
    report=f'''# Phase 2 — Spatial Autocorrelation Analysis

Generated using the isolated analysis environment; source files were opened read-only. No machine-learning model was trained.

## 1. Introduction

This phase tests whether asking prices per square metre are spatially patterned among the 296 Silivri land listings. Global Moran’s I tests overall spatial association; Local Moran’s I (LISA) identifies local association patterns. These are spatial association measures, not causal tests.

## 2. Dataset and Spatial Variables

The authoritative layer is `data/processed/silivri_land_listings_public.gpkg`, layer `{LAYER}`; the corresponding CSV was checked against it by listing ID and `price_per_m2_tl`. Exactly {n} observations were analyzed, with {gdf[ID].nunique()} unique non-null listing IDs. All price-per-m² values were finite and positive. The GeoPackage CRS is EPSG:32635 and all {n} geometries are valid, non-empty points. Price per m² ranges from {fmt(y.min(),2)} to {fmt(y.max(),2)} TL/m² (median {fmt(np.median(y),2)}). Phase 1 found a right-skewed price-per-m² distribution; its calculated skewness in this run is {float(skew(y,bias=False)):.3f}. The natural logarithm reduces the influence of high-end values and can make a strongly right-skewed distribution more symmetric, although it does not guarantee normality.

## 3. Spatial Weights Methodology

Euclidean distance in the projected EPSG:32635 coordinates was used to form K-nearest-neighbours weights at k=6, 8, and 10. The directed neighbor lists were symmetrized by taking the union of links, then row-standardized. The primary specification is k=8. All weights constructions cover all observations; see `spatial_weights_summary.md` for neighbor counts, graph components, islands, row sums, and the important distinction between symmetric adjacency and potentially asymmetric row-standardized numeric weights. KNN is suitable here because listing density is uneven: each point receives a fixed minimum number of nearby links without imposing one distance threshold that could leave sparse-area points isolated.

Permutation inference used **{PERMUTATIONS:,} permutations** with fixed seeds for reproducibility. The global pseudo p-values are permutation based. Local pseudo p-values were adjusted across all 296 locations separately for each outcome using Benjamini–Hochberg false discovery rate (FDR), with q≤{ALPHA:.2f} as the significance threshold.

## 4. Global Moran’s I Results

{chr(10).join(global_lines)}

Expected I under spatial randomness is −1/(n−1), approximately **{-1/(n-1):.5f}**. A positive I indicates similar values tend to be neighbors; negative I indicates dissimilar neighbors. Results by outcome and k are interpreted as follows:

''' + "\n".join(f"- `{r['variable']}`, k={r['k']}: I={r['moran_i']:.4f}, p={r['permutation_p_value']:.5g}; {interpretation(r)}." for r in results)+f'''

## 5. Sensitivity Analysis

The k=6, 8, and 10 results are reported side by side above. Across specifications, raw-price I ranges from {graw.moran_i.min():.4f} to {graw.moran_i.max():.4f}; log-price I ranges from {glog.moran_i.min():.4f} to {glog.moran_i.max():.4f}. Permutation p-values may vary with the weights specification; significance is claimed only where the reported pseudo p-value is ≤0.05. No outlier deletion sensitivity was performed: all 296 listings, including all 195 Phase 1 IQR flags, remain in the analysis.

## 6. Local Moran’s I (LISA) Results

Local Moran’s I was calculated with the primary symmetric-adjacency, row-standardized k=8 weights. The local permutation p-values use conditional randomization and {PERMUTATIONS:,} permutations. Benjamini–Hochberg FDR correction is applied separately to the {n} tests for each outcome.

{chr(10).join(lisa_lines)}

A significant High-High (HH) observation has an above-average standardized value and above-average neighbors; Low-Low (LL) has below-average values and neighbors. High-Low (HL) and Low-High (LH) are local spatial outlier patterns. “Not significant” means the location did not pass the adjusted threshold, not that its local association is proven absent. Exact location-level statistics and classifications are in `lisa_results_public.csv`.

## 7. Spatial Cluster Maps

All maps use the projected GeoPackage points and include the source note that listing coordinates may be approximate, not verified parcel centroids. The price map shows observed asking price per m²; LISA maps show FDR-adjusted categories and significance status.

![All listings](figures/all_296_listing_points.png)

![Price per m²](figures/price_per_m2_spatial_distribution.png)

![Raw-price LISA clusters](figures/lisa_clusters_raw.png)

![Raw-price LISA significance](figures/lisa_significance_raw.png)

![Log-price LISA clusters](figures/lisa_clusters_log.png)

![Log-price LISA significance](figures/lisa_significance_log.png)

Moran scatterplots are available for both original and log price in `figures/`.

## 8. Interpretation and Discussion

Global statistics summarize the overall tendency for neighboring listings to have similar or dissimilar asking prices under the selected weights. Local categories identify specific high/low spatial patterns only where FDR-adjusted permutation evidence meets the chosen threshold. Differences between raw and logged results can indicate sensitivity to price skewness and large values. KNN sensitivity checks show whether the broad conclusion depends on the number of neighbors. These findings describe spatial association and do not show that proximity or any other factor caused asking prices.

## 9. Limitations

- Listing coordinates can be approximate and are not independently verified parcel centroids; point-based neighborhood relationships may therefore differ from parcel-level relationships.
- Symmetrizing KNN guarantees mutual adjacency, but row-standardized weights are not generally numerically symmetric when node degrees differ. The actual transformation is documented in the weights summary.
- KNN conclusions depend on k; k=6/8/10 are sensitivity specifications, not a search for the most significant result.
- Local p-values require multiple-testing correction; FDR controls the expected false discovery proportion under its assumptions, not the probability that every flagged location is correct.
- Spatial autocorrelation does not establish causation and is not a predictive model.
- All listings are used; no IQR flags are removed. No environmental-variable imputation is relevant or performed.
- No Moran’s I for model residuals, Moran’s I/LISA on environmental variables, or Phase 3 modelling was performed.

## 10. Conclusion

The estimated global and local spatial association results for both raw and log price are reported with permutation inference and k=6/8/10 sensitivity checks. See the result tables and maps above for which outcomes and specifications meet the α=0.05 threshold. Findings should be interpreted as spatial patterns among approximate listing locations, not parcel-precise or causal effects.

## Reproducibility and validation

Run `python reports/phase2_spatial_analysis/phase2_spatial_autocorrelation.py` from the project root in an environment containing GeoPandas, libpysal, esda, pandas, NumPy, Matplotlib, and SciPy. Number of permutations: {PERMUTATIONS:,}; fixed seed base: {SEED}. The script verifies 296 rows, unique IDs, complete positive price-per-m² values, CRS, valid geometry, and all weights coverage before analysis. Input SHA-256 hashes are checked before and after. No model was trained.
'''
    (OUT/'spatial_analysis_report.md').write_text(report,encoding='utf-8')
    # Weights summary JSON supports exact reproduction and verification.
    with (OUT/'weights_diagnostics.json').open('w',encoding='utf-8') as f:json.dump({'seed':SEED,'permutations':PERMUTATIONS,'weights':weight_summaries},f,indent=2)
    after={str(p.relative_to(ROOT)):sha256(p) for p in inputs}
    if before!=after:raise SystemExit('An input file changed during Phase 2.')
    print('Phase 2 complete:',n,'rows;',n,'unique IDs;',PERMUTATIONS,'permutations; LISA rows:',len(lisa_all))
    print('Inputs unchanged:',before==after)
    print('Global results:')
    print(global_df[['variable','k','moran_i','permutation_p_value','z_score_permutation']].to_string(index=False))
    print('LISA summary:',json.dumps(local_summary,ensure_ascii=False))
    print('Outputs:',OUT)

if __name__=='__main__':main()
