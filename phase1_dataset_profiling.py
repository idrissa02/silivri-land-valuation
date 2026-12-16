#!/usr/bin/env python3
"""Read-only Phase 1 profiling for the Silivri ML-ready dataset.

Uses Python's standard library so the analysis can run without installing
packages. Inputs are opened read-only; outputs go only to reports/phase1_dataset_profiling/.
"""
from __future__ import annotations
import csv, json, math, sqlite3, hashlib, html, statistics, sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data' / 'processed'
GPKG = DATA / 'silivri_land_listings_public.gpkg'
CSV = DATA / 'silivri_land_listings_public.csv'
DICT = DATA / 'public_data_dictionary.md'
QUALITY = DATA / 'public_data_quality_report.md'
OUT = ROOT / 'reports' / 'phase1_dataset_profiling'
FIG = OUT / 'figures'
LAYER = 'value_points_accessibility_final'
EXPECTED_N = 296
ID_FIELD = 'record_key'
NUMERIC = ['area_m2','price_tl','price_per_m2_tl','kaks_emsal','latitude','longitude','NDVI_1','NDBI_1','MNDWI_1','Slope_1','Elevation_1',
'distance_to_highway_km','distance_to_main_road_km','distance_to_bus_stop_km','distance_to_school_km','distance_to_hospital_km','distance_to_park_km','distance_to_coast_km','distance_to_settlement_km','distance_to_center_km']
ENV = ['NDVI_1','NDBI_1','MNDWI_1','Slope_1','Elevation_1']
DIST = ['distance_to_highway_km','distance_to_main_road_km','distance_to_bus_stop_km','distance_to_school_km','distance_to_hospital_km','distance_to_park_km','distance_to_coast_km','distance_to_settlement_km','distance_to_center_km']
CAT_FIELDS = ['imar_durumu','tapu_durumu','kimden','neighborhood']


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def val(v):
    if v is None or str(v).strip()=='': return None
    try:
        x=float(str(v).replace(',',''))
        return x if math.isfinite(x) else None
    except (TypeError,ValueError): return None

def qtile(xs,p):
    a=sorted(xs)
    if not a:return None
    pos=(len(a)-1)*p; lo=int(pos); hi=min(lo+1,len(a)-1); frac=pos-lo
    return a[lo]*(1-frac)+a[hi]*frac

def stats(xs):
    a=[float(x) for x in xs if x is not None and math.isfinite(float(x))]
    if not a:return {'count':0,'mean':None,'median':None,'std_dev':None,'min':None,'q1':None,'q3':None,'max':None,'skewness':None}
    mean=statistics.mean(a)
    sd=statistics.stdev(a) if len(a)>1 else 0.0
    skew=None
    if len(a)>2 and sd:
        skew=sum(((x-mean)/sd)**3 for x in a)*len(a)/((len(a)-1)*(len(a)-2))
    return {'count':len(a),'mean':mean,'median':statistics.median(a),'std_dev':sd,'min':min(a),'q1':qtile(a,.25),'q3':qtile(a,.75),'max':max(a),'skewness':skew}

def pearson(xs,ys):
    pairs=[(x,y) for x,y in zip(xs,ys) if x is not None and y is not None]
    if len(pairs)<2:return None
    a,b=zip(*pairs); ma=statistics.mean(a); mb=statistics.mean(b)
    da=[x-ma for x in a]; db=[y-mb for y in b]
    den=math.sqrt(sum(x*x for x in da)*sum(y*y for y in db))
    return sum(x*y for x,y in zip(da,db))/den if den else None

def ranks(vals):
    order=sorted(range(len(vals)),key=lambda i:vals[i]); out=[0.0]*len(vals); i=0
    while i<len(order):
        j=i+1
        while j<len(order) and vals[order[j]]==vals[order[i]]: j+=1
        rank=(i+1+j)/2
        for k in order[i:j]:out[k]=rank
        i=j
    return out

def corr(xs,ys,spearman=False):
    pairs=[(x,y) for x,y in zip(xs,ys) if x is not None and y is not None]
    if len(pairs)<2:return None
    a,b=map(list,zip(*pairs))
    return pearson(ranks(a),ranks(b)) if spearman else pearson(a,b)

def fmt(x,dec=2):
    if x is None:return '—'
    return f'{x:,.{dec}f}'

def pct(n,d): return 100*n/d if d else 0.0

def esc(x): return html.escape(str(x))

def write_svg(path,body,w=1100,h=700):
    path.write_text(f'''<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">
<rect width="100%" height="100%" fill="white"/>
<style>text{{font-family:Arial,sans-serif;fill:#22303c}} .axis{{stroke:#6b7280;stroke-width:1}} .grid{{stroke:#e5e7eb;stroke-width:1}} .small{{font-size:12px}} .title{{font-size:22px;font-weight:bold}}</style>
{body}</svg>''',encoding='utf-8')

def hist_svg(path,title,series,w=1050,h=500):
    vals=[x for arr,_ in series for x in arr if x is not None]
    if not vals:return
    lo,hi=min(vals),max(vals); bins=24; span=hi-lo or 1
    colors=['#3478b8','#e07a35']; pad=65; plotw=w-100; ploth=h-125; base=65
    chunks=[f'<text x="{w/2}" y="32" text-anchor="middle" class="title">{esc(title)}</text>']
    for si,(arr,label) in enumerate(series):
        counts=[0]*bins
        for x in arr:
            if x is not None: counts[min(bins-1,int((x-lo)/span*bins))]+=1
        maxc=max(counts) or 1; bw=plotw/bins*.78; offset=(si*plotw/bins*.12)
        for i,c in enumerate(counts):
            bh=c/maxc*ploth
            chunks.append(f'<rect x="{pad+i*plotw/bins+offset:.1f}" y="{base+ploth-bh:.1f}" width="{bw:.1f}" height="{bh:.1f}" fill="{colors[si]}" opacity=".78"/>')
        chunks.append(f'<text x="{pad+si*155}" y="{h-22}" fill="{colors[si]}">{esc(label)}</text>')
    chunks += [f'<line x1="{pad}" y1="{base+ploth}" x2="{w-25}" y2="{base+ploth}" class="axis"/>',f'<text x="{pad}" y="{base+ploth+20}" class="small">{fmt(lo,0)}</text>',f'<text x="{w-25}" y="{base+ploth+20}" text-anchor="end" class="small">{fmt(hi,0)}</text>']
    write_svg(path,'\n'.join(chunks),w,h)

def scatter_svg(path,title,xs,ys,xlabel,ylabel,w=900,h=650):
    pts=[(x,y) for x,y in zip(xs,ys) if x is not None and y is not None]
    if not pts:return
    xmin,xmax=min(x for x,y in pts),max(x for x,y in pts); ymin,ymax=min(y for x,y in pts),max(y for x,y in pts)
    dx=xmax-xmin or 1;dy=ymax-ymin or 1; left=85;top=65;pw=w-130;ph=h-140
    body=[f'<text x="{w/2}" y="30" text-anchor="middle" class="title">{esc(title)}</text>',f'<line x1="{left}" y1="{top+ph}" x2="{left+pw}" y2="{top+ph}" class="axis"/>',f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top+ph}" class="axis"/>']
    for x,y in pts:
        cx=left+(x-xmin)/dx*pw;cy=top+ph-(y-ymin)/dy*ph
        body.append(f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="3.2" fill="#3478b8" opacity=".55"/>')
    body += [f'<text x="{w/2}" y="{h-24}" text-anchor="middle">{esc(xlabel)}</text>',f'<text transform="translate(22 {h/2}) rotate(-90)" text-anchor="middle">{esc(ylabel)}</text>',f'<text x="{left}" y="{top+ph+20}" class="small">{fmt(xmin,0)}</text>',f'<text x="{left+pw}" y="{top+ph+20}" text-anchor="end" class="small">{fmt(xmax,0)}</text>']
    write_svg(path,'\n'.join(body),w,h)

def box_svg(path,title,groups,w=1100,h=650):
    groups=[(n,sorted(v)) for n,v in groups if v]
    if not groups:return
    maximum=max(v[-1] for _,v in groups); maximum=maximum or 1
    left=100;right=30;top=65;ph=h-150;pw=w-left-right;row=ph/len(groups)
    body=[f'<text x="{w/2}" y="30" text-anchor="middle" class="title">{esc(title)}</text>']
    for i,(name,v) in enumerate(groups):
        yy=top+(i+.5)*row; q1=qtile(v,.25); med=qtile(v,.5); q3=qtile(v,.75); lo=v[0];hi=v[-1]
        X=lambda z:left+(z/maximum)*pw
        body += [f'<text x="{left-10}" y="{yy+4}" text-anchor="end" class="small">{esc(name)}</text>',f'<line x1="{X(lo)}" y1="{yy}" x2="{X(hi)}" y2="{yy}" stroke="#475569"/>',f'<rect x="{X(q1)}" y="{yy-row*.22}" width="{max(1,X(q3)-X(q1))}" height="{row*.44}" fill="#a9c7e5" stroke="#3478b8"/>',f'<line x1="{X(med)}" y1="{yy-row*.22}" x2="{X(med)}" y2="{yy+row*.22}" stroke="#b23b3b" stroke-width="2"/>']
    body.append(f'<text x="{left+pw/2}" y="{h-25}" text-anchor="middle">Value (units as shown in field names)</text>')
    write_svg(path,'\n'.join(body),w,h)

def price_box_pair_svg(path, groups, w=1100, h=430):
    """Draw price boxplots in separate panels so TL and TL/m² never share a scale."""
    left=90; top=85; gap=70; panelw=(w-left-50-gap)/2; ph=220
    body=[f'<text x="{w/2}" y="30" text-anchor="middle" class="title">Price distributions (each panel has its own scale)</text>']
    for i,(name,unit,values) in enumerate(groups):
        v=sorted(x for x in values if x is not None)
        if not v: continue
        x0=left+i*(panelw+gap); maximum=max(v) or 1; yy=top+100
        q1=qtile(v,.25);med=qtile(v,.5);q3=qtile(v,.75);lo=v[0];hi=v[-1]
        X=lambda z:x0+(z/maximum)*panelw
        body += [f'<text x="{x0+panelw/2}" y="{top+20}" text-anchor="middle" font-weight="bold">{esc(name)}</text>',f'<line x1="{X(lo)}" y1="{yy}" x2="{X(hi)}" y2="{yy}" stroke="#475569"/>',f'<rect x="{X(q1)}" y="{yy-28}" width="{max(1,X(q3)-X(q1))}" height="56" fill="#a9c7e5" stroke="#3478b8"/>',f'<line x1="{X(med)}" y1="{yy-28}" x2="{X(med)}" y2="{yy+28}" stroke="#b23b3b" stroke-width="2"/>',f'<line x1="{x0}" y1="{yy+75}" x2="{x0+panelw}" y2="{yy+75}" class="axis"/>',f'<text x="{x0}" y="{yy+98}" class="small">0</text>',f'<text x="{x0+panelw}" y="{yy+98}" text-anchor="end" class="small">{fmt(maximum,0)}</text>',f'<text x="{x0+panelw/2}" y="{yy+130}" text-anchor="middle">{esc(unit)}</text>']
    write_svg(path,'\n'.join(body),w,h)

def heatmap_svg(path,fields,matrix,title):
    n=len(fields); cell=min(34,850/max(1,n)); left=270;top=80;w=int(left+n*cell+40);h=int(top+n*cell+60)
    body=[f'<text x="{w/2}" y="28" text-anchor="middle" class="title">{esc(title)}</text>']
    for i,name in enumerate(fields):
        body.append(f'<text x="{left-8}" y="{top+i*cell+cell*.68}" text-anchor="end" font-size="10">{esc(name)}</text>')
        body.append(f'<text transform="translate({left+i*cell+cell*.7} {top-5}) rotate(-65)" font-size="9">{esc(name)}</text>')
        for j in range(n):
            v=matrix[i][j]
            if v is None: color='#cccccc'
            else:
                a=min(1,abs(v)); r=int(245-150*a if v>=0 else 245); b=int(245-150*a if v<0 else 245); g=int(245-130*a)
                color=f'#{r:02x}{g:02x}{b:02x}'
            body.append(f'<rect x="{left+j*cell}" y="{top+i*cell}" width="{cell}" height="{cell}" fill="{color}" stroke="white"/>')
    write_svg(path,'\n'.join(body),w,h)

def bar_svg(path,title,items,w=1100,h=650,rotate=False):
    items=items[:35]
    if not items:return
    left=80;top=70;pw=w-130;ph=h-150;maxv=max(v for _,v in items) or 1
    bw=pw/len(items)*.75;body=[f'<text x="{w/2}" y="30" text-anchor="middle" class="title">{esc(title)}</text>']
    for i,(name,v) in enumerate(items):
        x=left+i*pw/len(items);bh=v/maxv*ph
        body.append(f'<rect x="{x:.1f}" y="{top+ph-bh:.1f}" width="{bw:.1f}" height="{bh:.1f}" fill="#3478b8"/>')
        if rotate:
            body.append(f'<text transform="translate({x+bw/2:.1f} {top+ph+10}) rotate(55)" font-size="10">{esc(name)}</text>')
        else: body.append(f'<text x="{x+bw/2:.1f}" y="{top+ph+16}" font-size="10" text-anchor="middle">{esc(name)}</text>')
    body.append(f'<line x1="{left}" y1="{top+ph}" x2="{w-40}" y2="{top+ph}" class="axis"/>')
    write_svg(path,'\n'.join(body),w,h)

def parse_gpkg_point(blob):
    if not blob or len(blob)<8 or blob[:2]!=b'GP': return None,'invalid GeoPackage geometry header'
    flags=blob[3]; srs=int.from_bytes(blob[4:8],'little',signed=True); env=(flags>>1)&7
    env_bytes={0:0,1:32,2:48,3:48,4:64}.get(env)
    if env_bytes is None:return None,'unsupported GeoPackage envelope encoding'
    pos=8+env_bytes
    if len(blob)<pos+21:return None,'truncated WKB point'
    endian=blob[pos]
    order='<' if endian==1 else '>' if endian==0 else None
    if order is None:return None,'invalid WKB endian flag'
    typ=int.from_bytes(blob[pos+1:pos+5], 'little' if endian else 'big')
    base=typ%1000
    if base!=1:return None,'geometry is not a point WKB'
    x,y=__import__('struct').unpack(order+'dd',blob[pos+5:pos+21])
    if not math.isfinite(x) or not math.isfinite(y):return None,'non-finite point coordinate'
    if flags&0x10:return None,'empty geometry'
    return (x,y,srs),None

def main():
    for p in [GPKG,CSV,DICT,QUALITY]:
        if not p.is_file():raise SystemExit(f'Missing required input: {p}')
    OUT.mkdir(parents=True,exist_ok=True); FIG.mkdir(parents=True,exist_ok=True)
    before={p:sha(p) for p in [GPKG,CSV,DICT,QUALITY]}
    with CSV.open(newline='',encoding='utf-8-sig') as f:
        reader=csv.DictReader(f); fields=reader.fieldnames or []; rows=list(reader)
    if len(rows)!=EXPECTED_N:raise SystemExit(f'CSV has {len(rows)} records; expected {EXPECTED_N}.')
    if ID_FIELD not in fields:raise SystemExit('CSV has no record_key field.')
    ids=[r[ID_FIELD].strip() for r in rows]
    id_counts=Counter(ids); duplicate_ids={k:v for k,v in id_counts.items() if k and v>1}
    null_ids=sum(not x for x in ids)
    if null_ids or duplicate_ids:raise SystemExit(f'CSV IDs failed uniqueness/non-null check: null={null_ids}, duplicates={duplicate_ids}')
    values={c:[val(r.get(c)) for r in rows] for c in NUMERIC}
    missing={c:sum(v is None for v in values.get(c,[None]*len(rows))) if c in values else sum(r.get(c,'').strip()=='' for r in rows) for c in fields}
    # Validate the spatial file and require the same ID set and row count.
    db=sqlite3.connect(f'file:{GPKG.resolve()}?mode=ro',uri=True);db.row_factory=sqlite3.Row
    contents=db.execute("SELECT * FROM gpkg_contents WHERE data_type='features'").fetchall()
    layer=next((x for x in contents if x['table_name']==LAYER),None)
    if not layer:raise SystemExit(f'Expected source layer {LAYER} not found in GeoPackage.')
    if layer['srs_id']!=32635:raise SystemExit(f'Expected EPSG:32635, got {layer["srs_id"]}')
    geom_meta=db.execute('SELECT * FROM gpkg_geometry_columns WHERE table_name=?',(LAYER,)).fetchone()
    if not geom_meta or geom_meta['srs_id']!=32635:raise SystemExit('GeoPackage geometry CRS metadata is invalid.')
    g_rows=db.execute(f'SELECT * FROM "{LAYER}"').fetchall()
    if len(g_rows)!=EXPECTED_N:raise SystemExit(f'GeoPackage has {len(g_rows)} records, expected 296.')
    gpkg_ids=[str(x['record_key']) if x['record_key'] is not None else '' for x in g_rows]
    if set(gpkg_ids)!=set(ids) or len(set(gpkg_ids))!=EXPECTED_N:raise SystemExit('CSV and GeoPackage record_key sets differ or are not unique.')
    # GeoPackage is authoritative: compare every CSV attribute with its matching feature row.
    gpkg_attrs={r['name'] for r in db.execute(f'PRAGMA table_info("{LAYER}")')} - {'fid','geom'}
    if set(fields)!=gpkg_attrs: raise SystemExit('CSV and GeoPackage attribute schemas differ.')
    csv_by_id={r[ID_FIELD]:r for r in rows}
    attr_mismatches=[]
    for gr in g_rows:
        key=str(gr[ID_FIELD]); cr=csv_by_id[key]
        for c in fields:
            gv=gr[c]; cv=cr.get(c,'')
            if cv.strip()=='' and gv is None: continue
            if c in NUMERIC or c==ID_FIELD:
                a=val(cv); b=val(gv)
                if a is None or b is None or not math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-12):
                    attr_mismatches.append((key,c,cv,gv))
            elif str(gv)!=cv:
                attr_mismatches.append((key,c,cv,gv))
    if attr_mismatches: raise SystemExit(f'CSV/GeoPackage attribute mismatches: {len(attr_mismatches)}; first={attr_mismatches[0]}')
    geom_errors=[]; coords={}; geom_counts=Counter(); srs_counts=Counter()
    for r in g_rows:
        parsed,error=parse_gpkg_point(r['geom'])
        key=str(r['record_key'])
        if error:geom_errors.append((key,error));continue
        x,y,srs=parsed;coords[key]=(x,y);geom_counts[(x,y)]+=1;srs_counts[srs]+=1
    if len(coords)!=EXPECTED_N: raise SystemExit(f'Could not parse all geometries: {len(coords)} valid, {len(geom_errors)} invalid.')
    if any(srs!=32635 for srs in srs_counts):raise SystemExit(f'Unexpected geometry header CRS IDs: {dict(srs_counts)}')
    null_geoms=sum(not r['geom'] for r in g_rows); duplicate_geoms=sum(n-1 for n in geom_counts.values() if n>1)
    xvals=[p[0] for p in coords.values()];yvals=[p[1] for p in coords.values()]
    coord_by_id={r[ID_FIELD]: (val(r.get('longitude')),val(r.get('latitude'))) for r in rows}
    # Compare WGS84 coordinates from CSV to approximate projected point positions only descriptively;
    # exact equivalence is not assumed because source coordinate precision can be approximate.
    neighborhoods=Counter(r.get('neighborhood','').strip() or '(Missing)' for r in rows)
    missing_rows={r[ID_FIELD]:sum(val(r.get(c)) is None for c in ENV) for r in rows}
    by_neigh=defaultdict(list)
    for r in rows:by_neigh[r.get('neighborhood','').strip() or '(Missing)'].append(r)
    env_neigh=[]
    for name,rs in sorted(by_neigh.items(),key=lambda x:(-len(x[1]),x[0])):
        miss=sum(any(val(r.get(c)) is None for c in ENV) for r in rs)
        env_neigh.append({'neighborhood':name,'n':len(rs),'any_environment_missing':miss,'missing_rate_pct':pct(miss,len(rs))})
    # Spatial 5x5 grid: show where one or more environmental values are missing.
    grid=defaultdict(lambda:[0,0])
    dx=max(xvals)-min(xvals) or 1;dy=max(yvals)-min(yvals) or 1
    for r in rows:
        x,y=coords[r[ID_FIELD]];ix=min(4,int((x-min(xvals))/dx*5));iy=min(4,int((y-min(yvals))/dy*5));cell=grid[(ix,iy)];cell[0]+=1
        if missing_rows[r[ID_FIELD]]:cell[1]+=1
    grid_rows=[{'grid_x':i,'grid_y':j,'n_listings':a,'n_with_environment_missing':b,'missing_pct':pct(b,a)} for (i,j),(a,b) in sorted(grid.items())]
    # Variable profiles and categorical distributions.
    numeric_stats={c:stats(values[c]) for c in NUMERIC if c in fields}
    categorical={c:Counter((r.get(c,'').strip() or '(Missing)') for r in rows) for c in CAT_FIELDS if c in fields}
    # Missing table: use blanks/NULL for every field.
    miss_rows=[]
    for c in fields:
        n=missing[c]; miss_rows.append({'field':c,'missing_count':n,'missing_pct':pct(n,len(rows)),'non_missing_count':len(rows)-n})
    # Correlation matrix uses pairwise complete observations.
    corr_fields=[c for c in NUMERIC if c in fields]
    pearson=[[corr(values[a],values[b]) for b in corr_fields] for a in corr_fields]
    spear=[[corr(values[a],values[b],True) for b in corr_fields] for a in corr_fields]
    # IQR flags: no observations are removed or changed.
    outliers=[]
    flag_fields=[c for c in NUMERIC if c not in {'latitude','longitude'}]
    for c in flag_fields:
        arr=[x for x in values[c] if x is not None]
        if len(arr)<4:continue
        q1=qtile(arr,.25);q3=qtile(arr,.75);iqr=q3-q1;lo=q1-1.5*iqr;hi=q3+1.5*iqr
        for r,x in zip(rows,values[c]):
            if x is not None and (x<lo or x>hi):
                outliers.append({'record_key':r[ID_FIELD],'variable':c,'value':x,'reason':f'IQR flag: value outside [{lo:.8g}, {hi:.8g}] (Q1={q1:.8g}, Q3={q3:.8g})'})
    # Neighborhood pricing: all observations retained; price stats are pairwise available.
    price_groups=defaultdict(list)
    for r in rows:price_groups[r.get('neighborhood','').strip() or '(Missing)'].append(r)
    price_neigh=[]
    for name,rs in sorted(price_groups.items(),key=lambda x:x[0]):
        a=[val(r.get('price_per_m2_tl')) for r in rs];a=[x for x in a if x is not None]
        price_neigh.append({'neighborhood':name,'listing_count':len(rs),'price_per_m2_count':len(a),'mean_price_per_m2_tl':statistics.mean(a) if a else None,'median_price_per_m2_tl':statistics.median(a) if a else None,'q1_price_per_m2_tl':qtile(a,.25),'q3_price_per_m2_tl':qtile(a,.75),'min_price_per_m2_tl':min(a) if a else None,'max_price_per_m2_tl':max(a) if a else None})
    # CSV outputs.
    with (OUT/'missing_values.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=['field','missing_count','missing_pct','non_missing_count']);w.writeheader();w.writerows(miss_rows)
    with (OUT/'descriptive_statistics.csv').open('w',newline='',encoding='utf-8') as f:
        fs=['variable','count','mean','median','std_dev','min','q1','q3','max','skewness'];w=csv.DictWriter(f,fieldnames=fs);w.writeheader()
        for c,s in numeric_stats.items():w.writerow({'variable':c,**s})
    with (OUT/'outlier_flags.csv').open('w',newline='',encoding='utf-8') as f:
        fs=['record_key','variable','value','reason'];w=csv.DictWriter(f,fieldnames=fs);w.writeheader();w.writerows(outliers)
    def write_matrix(name,matrix):
        with (OUT/name).open('w',newline='',encoding='utf-8') as f:
            w=csv.writer(f);w.writerow(['variable']+corr_fields)
            for c,row in zip(corr_fields,matrix):w.writerow([c]+['' if x is None else f'{x:.10g}' for x in row])
    write_matrix('correlation_matrix_pearson.csv',pearson);write_matrix('correlation_matrix_spearman.csv',spear)
    with (OUT/'price_by_neighborhood.csv').open('w',newline='',encoding='utf-8') as f:
        fs=['neighborhood','listing_count','price_per_m2_count','mean_price_per_m2_tl','median_price_per_m2_tl','q1_price_per_m2_tl','q3_price_per_m2_tl','min_price_per_m2_tl','max_price_per_m2_tl'];w=csv.DictWriter(f,fieldnames=fs);w.writeheader();w.writerows(price_neigh)
    # Figures; plots are SVGs generated locally with no optional packages.
    bar_svg(FIG/'missing_values_by_field.svg','Missing values by field',[(c,missing[c]) for c in fields if missing[c]],rotate=True)
    # Separate histograms avoid incompatible scales in a shared axis.
    hist_svg(FIG/'total_price_histogram.svg','Total land price (TL)',[([val(r.get('price_tl')) for r in rows if val(r.get('price_tl')) is not None],'price_tl')])
    hist_svg(FIG/'price_per_m2_histogram.svg','Land price per m² (TL/m²)',[([val(r.get('price_per_m2_tl')) for r in rows if val(r.get('price_per_m2_tl')) is not None],'price_per_m2_tl')])
    price_box_pair_svg(FIG/'price_boxplots.svg',[('Total price','TL',values['price_tl']),('Price per m²','TL/m²',values['price_per_m2_tl'])])
    box_svg(FIG/'total_price_boxplot.svg','Total price (TL)',[('Total price TL',[x for x in values['price_tl'] if x is not None])])
    box_svg(FIG/'price_per_m2_boxplot.svg','Price per square metre (TL/m²)',[('Price per m²',[x for x in values['price_per_m2_tl'] if x is not None])])
    box_svg(FIG/'price_per_m2_by_neighborhood_boxplot.svg','Price per m² by neighbourhood (TL/m²)',[(name,[val(r.get('price_per_m2_tl')) for r in rs if val(r.get('price_per_m2_tl')) is not None]) for name,rs in sorted(price_groups.items())],h=1000)
    scatter_svg(FIG/'area_vs_total_price.svg','Land area vs total asking price',values['area_m2'],values['price_tl'],'Area (m²)','Total price (TL)')
    scatter_svg(FIG/'area_vs_price_per_m2.svg','Land area vs price per m²',values['area_m2'],values['price_per_m2_tl'],'Area (m²)','Price per m² (TL/m²)')
    box_svg(FIG/'accessibility_distance_boxplots.svg','Accessibility distance distributions (km)',[(c.replace('distance_to_','').replace('_km',''),[x for x in values[c] if x is not None]) for c in DIST])
    bar_svg(FIG/'listings_by_neighborhood.svg','Listings by neighborhood',list(sorted(neighborhoods.items(),key=lambda x:-x[1])),rotate=True)
    heatmap_svg(FIG/'correlation_heatmap_pearson.svg',corr_fields,pearson,'Pearson correlations')
    heatmap_svg(FIG/'correlation_heatmap_spearman.svg',corr_fields,spear,'Spearman correlations')
    # Unbasemapped point map and environmental-missing map, preserving projected coordinates.
    def map_svg(path,title,missing_only=False):
        W,H=950,720;L,T=75,70;PW,PH=800,560; body=[f'<text x="{W/2}" y="30" text-anchor="middle" class="title">{esc(title)}</text>']
        body += [f'<rect x="{L}" y="{T}" width="{PW}" height="{PH}" fill="#f8fafc" stroke="#64748b"/>']
        for r in rows:
            x,y=coords[r[ID_FIELD]];cx=L+(x-min(xvals))/dx*PW;cy=T+PH-(y-min(yvals))/dy*PH
            hasmiss=missing_rows[r[ID_FIELD]]>0
            color='#d95f59' if hasmiss else '#3288bd'
            body.append(f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="4" fill="{color}" opacity=".78"/>')
        body += [f'<text x="{L+PW/2}" y="{H-24}" text-anchor="middle">Easting (m), EPSG:32635</text>',f'<text transform="translate(20 {T+PH/2}) rotate(-90)" text-anchor="middle">Northing (m), EPSG:32635</text>',f'<text x="{L}" y="{H-45}" font-size="12">Blue: all records / complete environment; red: at least one environmental field missing</text>']
        write_svg(path,'\n'.join(body),W,H)
    map_svg(FIG/'all_296_listings_map.svg','All 296 listing locations (source points)')
    map_svg(FIG/'environmental_missingness_map.svg','Environmental missingness by location')
    # Environmental miss rate by neighborhood in a second table (helps inspect spatial patterns).
    with (OUT/'environmental_missing_by_neighborhood.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=['neighborhood','n','any_environment_missing','missing_rate_pct']);w.writeheader();w.writerows(env_neigh)
    with (OUT/'environmental_missing_by_grid.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=['grid_x','grid_y','n_listings','n_with_environment_missing','missing_pct']);w.writeheader();w.writerows(grid_rows)
    # Overview JSON includes methods and software note.
    overview={'project':'A GIS and ML-Based Land Parcel Valuation System for Decision Support','study_area':'Silivri, Istanbul, Türkiye','observations':len(rows),'attributes':len(fields),'csv_gpkg_attribute_mismatches':len(attr_mismatches),'unique_record_keys':len(set(ids)),'null_record_keys':null_ids,'duplicate_record_keys':duplicate_ids,'crs':f'EPSG:{layer["srs_id"]}','geometry_type':geom_meta['geometry_type_name'],'valid_geometries':len(coords),'invalid_geometries':len(geom_errors),'null_geometries':null_geoms,'duplicate_geometries_extra_count':duplicate_geoms,'projected_extent_m':{'min_x':min(xvals),'min_y':min(yvals),'max_x':max(xvals),'max_y':max(yvals)},'csv_longitude_extent':{'min':min(v[0] for v in coord_by_id.values() if v[0] is not None),'max':max(v[0] for v in coord_by_id.values() if v[0] is not None)},'csv_latitude_extent':{'min':min(v[1] for v in coord_by_id.values() if v[1] is not None),'max':max(v[1] for v in coord_by_id.values() if v[1] is not None)},'numerical_variables':NUMERIC,'categorical_variables':CAT_FIELDS,'identifier_fields':[ID_FIELD],'missing_values':missing,'software':{'python':sys.version.split()[0],'analysis_dependencies':'Python standard library only; pandas, NumPy, SciPy, Matplotlib, seaborn, GeoPandas, Shapely and GDAL bindings were unavailable in the project and system Python environments. SVG figures and statistics were generated without installing packages.'},'models_trained':False,'source_sha256_before':before[GPKG]}
    (OUT/'dataset_overview.json').write_text(json.dumps(overview,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    # Report: calculated values only; interpretation marked separately.
    pr=values['price_per_m2_tl']; area=values['area_m2']; price=values['price_tl']
    price_stats=stats(pr);area_stats=stats(area);total_stats=stats(price)
    valid_env=sum(1 for r in rows if all(val(r.get(c)) is not None for c in ENV)); any_envmiss=len(rows)-valid_env
    cat_lines=[]
    for c,cnt in categorical.items():
        cat_lines.append(f'### `{c}`\n\n| Category | Listings |\n|---|---:|')
        for k,n in cnt.most_common():
            safe_k=str(k).replace("|", "&#124;")
            cat_lines.append(f'| {safe_k} | {n} |')
        rare=[k for k,n in cnt.items() if n<5]
        cat_lines.append('\nCategories with fewer than 5 listings: '+(', '.join(rare) if rare else 'none')+'.')
    lowmiss=sorted(env_neigh,key=lambda x:(-x['missing_rate_pct'],-x['n']))[:5]
    grid_top=sorted(grid_rows,key=lambda x:(-x['missing_pct'],-x['n_listings']))[:3]
    # correlation pairs for price/m2 focus, pairwise n included
    focus=['area_m2']+ENV+DIST
    corr_lines=['| Variable | Pairwise n | Pearson r | Spearman ρ |','|---|---:|---:|---:|']
    for c in focus:
        if c not in fields:continue
        i=corr_fields.index(c);j=corr_fields.index('price_per_m2_tl')
        n_pair=sum(1 for a,b in zip(values[c],values['price_per_m2_tl']) if a is not None and b is not None)
        corr_lines.append(f'| `{c}` | {n_pair} | {fmt(pearson[i][j],3)} | {fmt(spear[i][j],3)} |')
    qtop=sorted(price_neigh,key=lambda x:(x['median_price_per_m2_tl'] is not None,x['median_price_per_m2_tl'] or -1),reverse=True)
    missing_table='\n'.join(f'| `{r["field"]}` | {r["missing_count"]} | {r["missing_pct"]:.1f}% | {r["non_missing_count"]} |' for r in miss_rows)
    report=f'''# Phase 1 — Dataset Profiling and Quality Assessment

Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}
Inputs were opened read-only. No listings were deleted, imputed, or modified; no model was trained.

## 1. Executive Summary

The final dataset contains **{len(rows)} observations** and **{len(fields)} modelling attributes**, with **{len(set(ids))} unique, non-null listing IDs** and no duplicate IDs. The analysis preserves all 296 listings. Environmental variables have {any_envmiss} records with at least one missing environmental value ({pct(any_envmiss,len(rows)):.1f}%); the five environmental fields each have {missing[ENV[0]]} missing values. Distances and core price/area fields are complete. This is exploratory profiling only; it does not establish causal relationships or train a model.

## 2. Dataset Description

- Authoritative spatial input: `data/processed/silivri_land_listings_public.gpkg`, layer `{LAYER}`.
- Attribute table: `data/processed/silivri_land_listings_public.csv`; matched by listing ID to the GeoPackage.
- Study area: Silivri, Istanbul, Türkiye. The final dataset is documented as listings within the Silivri study boundary; no separate boundary intersection was recomputed in this phase.
- Observations: {len(rows)}; attributes: {len(fields)}; unique IDs: {len(set(ids))}; missing IDs: {null_ids}; duplicate-ID groups: {len(duplicate_ids)}.
- CRS: EPSG:{layer['srs_id']}; geometry type: {geom_meta['geometry_type_name']}.
- Projected coordinate extent (metres): easting {fmt(min(xvals),1)} to {fmt(max(xvals),1)}, northing {fmt(min(yvals),1)} to {fmt(max(yvals),1)}.
- Approximate coordinate-attribute extent: longitude {fmt(overview['csv_longitude_extent']['min'],5)} to {fmt(overview['csv_longitude_extent']['max'],5)}; latitude {fmt(overview['csv_latitude_extent']['min'],5)} to {fmt(overview['csv_latitude_extent']['max'],5)}. Source precision may be approximate.
- Numerical variables (identifier excluded): {', '.join('`'+c+'`' for c in NUMERIC if c in fields)}.
- Categorical study variables: {', '.join('`'+c+'`' for c in CAT_FIELDS if c in fields)}. Text metadata fields (URL, file names, review notes) are retained but are not treated as analytical categories.

## 3. Data Quality Assessment

The CSV and GeoPackage have matching listing-ID sets and 296 rows; all {len(fields)} CSV attributes match their GeoPackage rows by listing ID. GeoPackage metadata reports EPSG:32635. All {len(coords)} point geometries parsed as finite, non-empty point geometries with CRS ID 32635. Null geometries: {null_geoms}; invalid/unreadable geometries: {len(geom_errors)}; repeated exact point coordinates beyond the first copy: {duplicate_geoms}. No rows were removed. Prices, land areas, and coordinates were not modified. The five environmental fields share the same missingness count; missing values remain missing.

## 4. Missing-Value Analysis

Missing counts and percentages use all {len(rows)} rows. Blank strings are counted as missing; no imputation was performed.

| Attribute | Missing | Missing % | Non-missing |
|---|---:|---:|---:|
{missing_table}

NDVI, NDBI, MNDWI, slope, and elevation each have {missing[ENV[0]]} missing values. KAKS/Emsal has {missing['kaks_emsal']} missing; Gabari has {missing['gabari']} missing. Across neighbourhoods, the highest observed rates of at least one missing environmental field were: {', '.join(f"{r['neighborhood']} ({r['any_environment_missing']}/{r['n']}, {r['missing_rate_pct']:.1f}%)" for r in lowmiss)}. This is a descriptive neighbourhood comparison, not evidence of a mechanism. A coarse 5×5 projected grid summary is available in `environmental_missing_by_grid.csv`; its highest missing rates are {', '.join(f"cell ({r['grid_x']},{r['grid_y']}) {r['n_with_environment_missing']}/{r['n_listings']} ({r['missing_pct']:.1f}%)" for r in grid_top)}. The point map distinguishes records with any environmental missingness. These are descriptive summaries only; no imputation or interpolation was applied.

## 5. Descriptive Statistics

Statistics are computed from non-missing values. Standard deviation is sample standard deviation; quartiles use linear interpolation. Price values are in Turkish lira (TL), area in square metres, distances in kilometres, and environmental/index units follow the source. Coordinate statistics are omitted from the short table below but included in `descriptive_statistics.csv`.

| Variable | n | Mean | Median | SD | Min | Q1 | Q3 | Max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Area (m²) | {area_stats['count']} | {fmt(area_stats['mean'])} | {fmt(area_stats['median'])} | {fmt(area_stats['std_dev'])} | {fmt(area_stats['min'])} | {fmt(area_stats['q1'])} | {fmt(area_stats['q3'])} | {fmt(area_stats['max'])} |
| Price (TL) | {total_stats['count']} | {fmt(total_stats['mean'],0)} | {fmt(total_stats['median'],0)} | {fmt(total_stats['std_dev'],0)} | {fmt(total_stats['min'],0)} | {fmt(total_stats['q1'],0)} | {fmt(total_stats['q3'],0)} | {fmt(total_stats['max'],0)} |
| Price per m² (TL/m²) | {price_stats['count']} | {fmt(price_stats['mean'])} | {fmt(price_stats['median'])} | {fmt(price_stats['std_dev'])} | {fmt(price_stats['min'])} | {fmt(price_stats['q1'])} | {fmt(price_stats['q3'])} | {fmt(price_stats['max'])} |

## 6. Land Price Analysis

Total asking price has mean **{fmt(total_stats['mean'],0)} TL**, median **{fmt(total_stats['median'],0)} TL**, and range **{fmt(total_stats['min'],0)}–{fmt(total_stats['max'],0)} TL**. Price per square metre has mean **{fmt(price_stats['mean'])} TL/m²**, median **{fmt(price_stats['median'])} TL/m²**, and range **{fmt(price_stats['min'])}–{fmt(price_stats['max'])} TL/m²**. Price-per-m² skewness is {fmt(price_stats['skewness'],3)} and total-price skewness is {fmt(total_stats['skewness'],3)}; positive values indicate right-skew in these observed distributions.

The neighborhood summary is provided in `price_by_neighborhood.csv`. Highest median price-per-m² neighborhoods (where available): {', '.join(f"{r['neighborhood']} ({fmt(r['median_price_per_m2_tl'])} TL/m²; n={r['price_per_m2_count']})" for r in qtop[:5])}. Area versus total price has Pearson r={fmt(pearson[corr_fields.index('area_m2')][corr_fields.index('price_tl')],3)} and Spearman ρ={fmt(spear[corr_fields.index('area_m2')][corr_fields.index('price_tl')],3)} (n={sum(1 for a,b in zip(values['area_m2'],values['price_tl']) if a is not None and b is not None)}); area versus price per m² is summarized in the correlation section. Scatterplots are descriptive and do not control for zoning, location, or other attributes.

![Total land price histogram](figures/total_price_histogram.svg)

![Price per square metre histogram](figures/price_per_m2_histogram.svg)

![Area versus total price](figures/area_vs_total_price.svg)

![Area versus price per square metre](figures/area_vs_price_per_m2.svg)

## 7. Outlier Investigation

Potential outliers were flagged using the conventional 1.5×IQR rule for area, price, price per m², environmental variables, and accessibility distances. Flags are candidates for review, not errors. **No outliers were removed or changed.** The listing ID, variable, observed value, and rule bounds are in `outlier_flags.csv`; {len(outliers)} potential flags were identified. Long-tailed price variables are also displayed on raw scales, so extreme values can compress the central distribution in the plots.

![Total price boxplot](figures/total_price_boxplot.svg)

![Price per m² boxplot](figures/price_per_m2_boxplot.svg)

![Price per m² by neighbourhood](figures/price_per_m2_by_neighborhood_boxplot.svg)

![Accessibility distance boxplots](figures/accessibility_distance_boxplots.svg)

## 8. Categorical Variable Analysis

Category counts are calculated without merging or recoding categories. `(Missing)` is shown as a category only for descriptive counts. Counts below five are identified as low-frequency categories.

{chr(10).join(cat_lines)}

![Listings by neighbourhood](figures/listings_by_neighborhood.svg)

## 9. Correlation Analysis

Matrices use pairwise complete observations. Spearman uses average ranks for tied values; Pearson measures linear association. Correlation does **not** establish causation. Pairwise correlations with price per m²:

{chr(10).join(corr_lines)}

Full matrices are in `correlation_matrix_pearson.csv` and `correlation_matrix_spearman.csv`.

![Pearson correlation heatmap](figures/correlation_heatmap_pearson.svg)

![Spearman correlation heatmap](figures/correlation_heatmap_spearman.svg)

## 10. Spatial Data Inspection

All 296 geometries are non-null, parse as finite points, and carry EPSG:32635 geometry metadata. Exact duplicate point coordinate count beyond first occurrences is {duplicate_geoms}. Projected extent is reported above. Neighborhood listing counts appear in `price_by_neighborhood.csv` and the neighborhood chart. The unbasemapped listing map shows the full study point pattern; the environmental map colors points with at least one missing environmental value red and points with all five values present blue. Coordinates and geometries are not asserted to be exact parcel centroids.

![All 296 listing points](figures/all_296_listings_map.svg)

![Environmental missingness by location](figures/environmental_missingness_map.svg)

Missing environmental values by neighbourhood and 5×5 projected grid are available in `environmental_missing_by_neighborhood.csv` and `environmental_missing_by_grid.csv`. Moran's I and LISA were not calculated; those are reserved for Phase 2.

## 11. Limitations

- This phase is descriptive. It does not train a model, infer causality, calculate spatial autocorrelation, or impute values.
- Data may include approximate listing locations; displayed points are not independently confirmed parcel centroids.
- Missing environmental and zoning variables may affect later comparisons and modelling; no missingness mechanism is established here.
- IQR flags are exploratory. They do not establish that a record is invalid.
- Price and price-per-m² are related outcomes; using one as a predictor for the other would introduce target leakage.
- Slope/elevation units and upstream raster extraction details were not independently verified in this profiling run.
- The final source reports no duplicate IDs; two inherited duplicate-review annotations are retained in attributes for traceability. Their HTML listings were previously inspected and are different listings.
- Optional scientific/GIS packages were unavailable in the active Python environments. This script uses the Python standard library; plots are SVGs, correlations/ranks and statistics are computed directly, and geometry checks parse GeoPackage point WKB. No dependencies were installed.

## 12. Recommendations for Phase 2

1. Review missingness patterns in environmental and zoning attributes before selecting an imputation or exclusion strategy; document any later choice without silently changing this baseline.
2. Review the flagged IQR observations against their source records and GIS context; retain them unless a documented error is established.
3. Choose one valuation target (`price_tl` or `price_per_m2_tl`) and prevent target leakage from the other price field.
4. Use spatially aware validation and assess residual spatial autocorrelation in Phase 2; do not treat ordinary random train/test splits as automatically adequate.
5. Confirm location precision and terrain units with source metadata before drawing parcel-level conclusions.

## Reproducibility

Run from the project folder with `python3 phase1_dataset_profiling.py`. It reads the four listed input files read-only and writes generated outputs only under `reports/phase1_dataset_profiling/`. Standard-library-only implementation; no external packages or network access required.
'''
    (OUT/'data_profile_report.md').write_text(report,encoding='utf-8')
    # Ensure every input is byte-identical after analysis.
    after={p:sha(p) for p in before}
    if before!=after:raise SystemExit('An input file changed during profiling!')
    overview['source_sha256_after']=after[GPKG]
    (OUT/'dataset_overview.json').write_text(json.dumps(overview,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('Phase 1 profiling complete')
    print('Rows:',len(rows),'IDs:',len(set(ids)),'attributes:',len(fields))
    print('Missing environment in at least one field:',any_envmiss)
    print('Outlier flags:',len(outliers),'valid geometries:',len(coords),'duplicate coordinate extras:',duplicate_geoms)
    print('Output folder:',OUT)

if __name__=='__main__':main()
